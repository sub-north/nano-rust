# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Rust toolkit of nanolize.compiled (compiled/rust.py): build shells, the runner's three reports, slowdown and knockout.

The classes that compile build a toy crate with cargo and skip themselves where cargo, rustc or the linker is not
on PATH; the others read texts and manifests alone, with a stand-in for cargo where a build's command is asked.
"""
import hashlib
import json
import os
import shutil
import signal
import stat
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock
from xml.etree import ElementTree

from nanolize import leaf_test_validity, performance, scenario_runner, scenarios
from nanolize.compiled import common, rust

TOOLCHAIN = all(shutil.which(name) for name in rust.PROGRAMS)
NEEDS = "cargo, rustc and a linker (cc) are not all on PATH"
SHELL = {"crate": "toy"}
BENCH, TEST, SCENARIO = "tests/designed/bench_toy.rs", "tests/designed/test_toy.rs", "tests/designed/scenario_toy.rs"
FAILED = {"status": "failed", "exit_code": 101, "stdout": "", "stderr": "", "seconds": 0.0}
PASSED = {"status": "passed", "exit_code": 0, "stdout": "", "stderr": "", "seconds": 0.0}

TOY = {
    "Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": "#![deny(warnings)]\npub mod alpha;\npub mod beta;\n",
    # The first module holds what a tokenizer may take for a function, or miss as one.
    "src/alpha.rs": r'''//! The first module of the toy. In a comment `fn commented() {` is no function.
use std::sync::atomic::{AtomicU64, Ordering};

/// Set by a constructor of the program: initialisation that runs before any case.
pub static READY: AtomicU64 = AtomicU64::new(0);

#[used]
#[cfg_attr(any(target_os = "linux", target_os = "android"), link_section = ".init_array")]
#[cfg_attr(target_os = "macos", link_section = "__DATA,__mod_init_func")]
static START: extern "C" fn() = {
    extern "C" fn start() {
        READY.store(seed(), Ordering::SeqCst);
    }
    start
};

fn seed() -> u64 {
    7
}

// Through iterators and closures: without optimisation each of them is a call, which is what a slowdown shows.
pub fn sum_squares(n: u64) -> u64 {
    (0..n).map(|i| i.wrapping_mul(i)).fold(0u64, |total, square| total.wrapping_add(square ^ (total >> 3)))
}

/// The same work in a generic function: compiled where it is called.
pub fn sum_generic<T: Copy + Into<u64>>(values: &[T]) -> u64 {
    values.iter().map(|value| (*value).into()).map(|i: u64| i.wrapping_mul(i))
        .fold(0u64, |total, square| total.wrapping_add(square ^ (total >> 3)))
}

/// The same work in an inline function: compiled where it is called too.
#[inline]
pub fn sum_inline(n: u64) -> u64 {
    (0..n).map(|i| i.wrapping_mul(i)).fold(0u64, |total, square| total.wrapping_add(square ^ (total >> 3)))
}

/// A generic function in front of a plain one: the work is the crate's own.
pub fn sum_through<T: Into<u64>>(n: T) -> u64 {
    sum_squares(n.into())
}

pub const fn limit() -> u64 {
    1000
}

/// # Safety
/// Nothing is asked of the caller.
pub unsafe fn raw(x: u64) -> u64 {
    x + 1
}

/* A block comment /* with one inside */ and `fn hidden() {` in it. */
pub fn braces<'a>(text: &'a str) -> String {
    let open = '{';
    let quote = '"';
    let raw = r#"fn fake() { "quoted" }"#;
    format!("{}{}{}{}", open, quote, text, raw.len())
}

pub fn longest<'a, T>(left: &'a [T], right: &'a [T]) -> &'a [T]
where
    T: PartialOrd,
{
    if left.len() >= right.len() {
        left
    } else {
        right
    }
}

pub struct Fixed<const N: usize>;

pub fn fixed() -> Fixed<{ 2 + 1 }> {
    Fixed
}

pub trait Shape {
    fn area(&self) -> u64;
    fn twice(&self) -> u64 {
        self.area() * 2
    }
}

pub struct Square(pub u64);

impl Shape for Square {
    fn area(&self) -> u64 {
        self.0 * self.0
    }
}

macro_rules! helper {
    () => {{
        fn in_macro() -> u64 {
            3
        }
        in_macro()
    }};
}

pub fn uses_macro() -> u64 {
    helper!()
}

/// A function of a nanosecond.
pub fn tiny(x: u64) -> u64 {
    x.wrapping_mul(31) ^ 7
}

/// A function that only waits.
pub fn nap(milliseconds: u64) {
    std::thread::sleep(std::time::Duration::from_millis(milliseconds));
}

/// A function that works and then refuses what it was given.
pub fn picky(n: u64) -> u64 {
    let total = sum_squares(n);
    assert!(n < 1000, "too many");
    total
}

/// A function that works for a given time, whatever the machine's speed.
pub fn busy(microseconds: u64) -> u64 {
    let (begun, mut total) = (std::time::Instant::now(), 0u64);
    while (begun.elapsed().as_micros() as u64) < microseconds {
        total = total.wrapping_add(std::hint::black_box(total ^ 7));
    }
    total
}
''',
    # The second forbids `unsafe`: the knockout's statement is refused there unless the lints are capped.
    "src/beta.rs": '''#![forbid(unsafe_code)]

pub fn mix(n: u64) -> u64 {
    (0..n).fold(0x9e3779b97f4a7c15u64, |value, i| (value ^ i).rotate_left(13).wrapping_mul(31))
}

pub fn shout(text: &str) -> String {
    text.to_uppercase()
}

pub fn small(n: u64) -> u64 {
    assert!(n < 10, "too large");
    n
}
''',
    BENCH: '''use std::time::Duration;

pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    let size = std::hint::black_box(300_000u64);
    let values: Vec<u32> = (0..300_000u32).collect();
    let (mut uneven, mut warm) = (0u32, 0u32);
    vec![
        // The sum of the squares below a number.
        // claim: sums-fast
        ("alpha_sum", Box::new(move || { std::hint::black_box(toy::alpha::sum_squares(size)); })),
        ("beta_mix", Box::new(move || { std::hint::black_box(toy::beta::mix(size)); })),
        ("panics", Box::new(|| { println!("noise on standard output"); panic!("boom") })),
        ("after", Box::new(|| { std::hint::black_box(toy::beta::mix(std::hint::black_box(1000))); })),
        ("sleeps", Box::new(|| std::thread::sleep(Duration::from_millis(2)))),
        ("generic_sum", Box::new(move || { std::hint::black_box(toy::alpha::sum_generic(std::hint::black_box(&values))); })),
        ("inline_sum", Box::new(move || { std::hint::black_box(toy::alpha::sum_inline(size)); })),
        ("through_sum", Box::new(move || { std::hint::black_box(toy::alpha::sum_through(size as u32)); })),
        // Its second call, the first of the three that fix the number of calls, is thirty times the others.
        ("uneven", Box::new(move || { uneven += 1; std::thread::sleep(Duration::from_millis(if uneven == 2 { 30 } else { 1 })); })),
        // Its first call is forty times the others.
        ("warms", Box::new(move || { warm += 1; std::thread::sleep(Duration::from_millis(if warm == 1 { 40 } else { 1 })); })),
    ]
}
''',
    TEST: '''use std::sync::atomic::Ordering;
use toy::alpha::Shape;

pub fn tests() -> Vec<(&'static str, fn())> {
    vec![
        // The sum of the squares below three.
        ("alpha_sums", || assert_eq!(toy::alpha::sum_squares(3), 5)),
        ("beta_shouts", || assert_eq!(toy::beta::shout("ab"), "AB")),
        ("started", || assert_eq!(toy::alpha::READY.load(Ordering::SeqCst), 7)),
        ("limit_is_const", || assert_eq!(toy::alpha::limit(), 1000)),
        ("hard_cases", || {
            assert_eq!(toy::alpha::braces("x"), "{\\"x22");
            assert_eq!(toy::alpha::longest(&[1, 2, 3], &[4]).len(), 3);
            assert_eq!(toy::alpha::Square(3).twice(), 18);
            assert_eq!(toy::alpha::uses_macro(), 3);
            let _ = toy::alpha::fixed();
            assert_eq!(unsafe { toy::alpha::raw(1) }, 2);
        }),
        ("catches", || { let _ = std::panic::catch_unwind(|| toy::alpha::sum_squares(2)); }),
        ("fails", || {
            eprintln!("in {}", std::env::current_dir().unwrap().display());
            assert_eq!(toy::beta::mix(1), 5, "mix of one")
        }),
        ("exits", || std::process::exit(0)),
        ("aborts", || std::process::abort()),
        ("refused", || { toy::beta::small(11); }),
        ("naps", || std::thread::sleep(std::time::Duration::from_millis(1500))),
        ("hangs", || loop { std::thread::sleep(std::time::Duration::from_millis(20)); }),
        ("leaves", || {
            let left = std::process::Command::new("sleep").arg("60").spawn().unwrap();
            std::fs::write(std::env::var("TOY_LEFT").unwrap(), left.id().to_string()).unwrap();
        }),
    ]
}
''',
    SCENARIO: '''use std::io::Write;

pub fn scenarios() -> Vec<(&'static str, fn() -> String)> {
    vec![
        ("shout", || {
            println!("printed");
            eprintln!("warned in {}", std::env::current_dir().unwrap().display());
            toy::beta::shout("ab")
        }),
        ("place", || format!("at {}/src", std::env::current_dir().unwrap().display())),
        ("panics", || {
            let values: Vec<u8> = Vec::new();
            format!("{}", values[toy::alpha::sum_squares(2) as usize])
        }),
        ("exits", || std::process::exit(3)),
        ("leaves", || std::process::exit(0)),
        ("aborts", || std::process::abort()),
        ("bytes", || { std::io::stdout().write_all(b"a\\xff\\xe2\\x82z\\xf0\\x9f").unwrap(); String::new() }),
        ("edge", || "b".repeat(16384)),
        ("long_a", || "a".repeat(16439)),
        ("long_b", || "a".repeat(16440)),
        ("long_c", || "a".repeat(16447)),
        ("long_d", || "a".repeat(16448)),
        ("long_e", || "\\u{e9}".repeat(20000)),
        ("loud", || { print!("{}", "o".repeat(200000)); eprint!("{}", "e".repeat(70000)); "x".repeat(100000) }),
        ("limit", || {
            let limits = std::fs::read_to_string("/proc/self/limits").unwrap_or_default();
            let line = limits.lines().find(|line| line.starts_with("Max processes"));
            line.and_then(|line| line.split_whitespace().nth(2)).unwrap_or("").to_string()
        }),
        ("naps", || { std::thread::sleep(std::time::Duration::from_millis(1500)); String::new() }),
    ]
}
''',
}
ALPHA, BETA = 18, 3  # functions of the toy's two files that a knockout reaches: in the first all but the `const fn`
SLOWED = "tests/designed/bench_slowed.rs"
# The workloads a slowdown is held against: one call of a third of a millisecond, the same behind a generic function
# (a slowed function that calls a slowed function), in a generic and in an inline function, a hundred thousand
# calls of a function of a nanosecond, the other file's work, a function that only waits, a function that works for
# a given time, a longer call during which the process is kept from running most of the time (as a loaded machine
# keeps it), and a call after a panic in a slowed function.
BENCH_SLOWED = '''use std::sync::atomic::{AtomicU64, Ordering};

static STALLS: AtomicU64 = AtomicU64::new(0);
static HOLDING: AtomicU64 = AtomicU64::new(0);

extern "C" {
    fn signal(number: i32, handler: extern "C" fn(i32)) -> usize;
    fn setitimer(which: i32, new: *const [i64; 4], old: *mut [i64; 4]) -> i32;
    fn poll(list: *mut u8, count: u64, milliseconds: i32) -> i32;
}

// In 2 milliseconds from now, once: a timer of the time that passes (not of the processor's, which would make
// the system count the process's processor time in ticks).
fn alarm(microseconds: i64) {
    unsafe {
        setitimer(0, &[0, 0, 0, microseconds], std::ptr::null_mut()); // ITIMER_REAL
    }
}

// What the timer calls: the process waits 8 milliseconds and uses no processor meanwhile; then it may run for 2.
extern "C" fn stall(_: i32) {
    STALLS.fetch_add(1, Ordering::Relaxed);
    unsafe {
        poll(std::ptr::null_mut(), 0, 8);
    }
    if HOLDING.load(Ordering::Relaxed) != 0 {
        alarm(2000);
    }
}

pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    let size = std::hint::black_box(300_000u64);
    let values: Vec<u32> = (0..300_000u32).collect();
    vec![
        ("long", Box::new(move || { std::hint::black_box(toy::alpha::sum_squares(size)); })),
        ("nested", Box::new(move || { std::hint::black_box(toy::alpha::sum_through(size as u32)); })),
        ("generic", Box::new(move || { std::hint::black_box(toy::alpha::sum_generic(std::hint::black_box(&values))); })),
        ("inline", Box::new(move || { std::hint::black_box(toy::alpha::sum_inline(size)); })),
        ("tiny", Box::new(|| {
            let mut x = 1u64;
            for _ in 0..100_000 { x = toy::alpha::tiny(std::hint::black_box(x)); }
            std::hint::black_box(x);
        })),
        ("other", Box::new(move || { std::hint::black_box(toy::beta::mix(size)); })),
        ("nap", Box::new(|| toy::alpha::nap(20))),
        ("busy", Box::new(|| { std::hint::black_box(toy::alpha::busy(1300)); })),
        ("brief", Box::new(|| { std::hint::black_box(toy::alpha::busy(300)); })),
        ("held", Box::new(move || {
            unsafe { signal(14, stall); } // SIGALRM
            HOLDING.store(1, Ordering::Relaxed);
            alarm(2000);
            std::hint::black_box(toy::alpha::sum_squares(20 * size));
            HOLDING.store(0, Ordering::Relaxed);
            alarm(0);
            if let Ok(place) = std::env::var("TOY_STALLS") {
                std::fs::write(place, STALLS.load(Ordering::Relaxed).to_string()).unwrap();
            }
        })),
        ("recovers", Box::new(move || {
            let refused = std::panic::catch_unwind(|| toy::alpha::picky(size));
            assert!(refused.is_err());
            std::hint::black_box(toy::alpha::sum_squares(size));
        })),
    ]
}
'''


def environment():
    """The environment of a build in these tests: what cargo needs, and nothing a developer's shell adds to it."""
    return {name: os.environ[name] for name in ("PATH", "HOME", "CARGO_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN", "TMPDIR")
            if name in os.environ}


def plant(root, files):
    for name, text in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return Path(root)


def snapshot(tree):
    """{file: the digest of its bytes} of everything below ``tree``."""
    found = {}
    for directory, _, files in os.walk(tree):
        for name in files:
            path = Path(directory) / name
            found[path.relative_to(tree).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def dumping():
    """In a program's process before it starts: core files as large as the machine lets them be, so that a
    program that does not turn them off shows it (a node of a cluster writes them into the working directory)."""
    import resource
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    resource.setrlimit(resource.RLIMIT_CORE, (hard, hard))


def run(program, tree, report, *options, timeout=120, env=None, processor_limit=None, given=None):
    """Run a built program as the job runs it: from the tree's root, with a limit of processes; core files are
    allowed, so that a case that a signal ends would leave one in the tree if the program let it.
    ``processor_limit``: seconds of processor time the program may use (a limit that is never reached: with any
    such limit the system counts the process's processor time in ticks). ``given``: a text on the program's
    standard input."""
    def before():
        dumping()
        if processor_limit is not None:
            import resource
            hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
            resource.setrlimit(resource.RLIMIT_CPU, (processor_limit if hard == resource.RLIM_INFINITY else min(processor_limit, hard), hard))

    return subprocess.run(common.limited([str(program), "--report", str(report), *options]), cwd=tree, capture_output=True,
                          text=True, timeout=timeout, env=env, preexec_fn=before, input=given)


def failures(report):
    """{case: (element, type, message, text)} of the cases of a JUnit file that did not pass."""
    return {case.get("name"): (case[0].tag, case[0].get("type"), case[0].get("message"), case[0].text or "")
            for case in ElementTree.parse(report).getroot() if len(case)}


def stand_in(directory):
    """A PATH on which cargo, rustc and cc are programs that do nothing: for what is asked of a build's command."""
    place = Path(directory) / "programs"
    place.mkdir()
    for name in rust.PROGRAMS:
        (place / name).write_text("#!/bin/sh\nexit 0\n")
        (place / name).chmod(0o755)
    return {"PATH": str(place)}


def shell_of(call):
    """The shell a recorded call of cargo builds: the directory of the manifest it names."""
    return Path(call["argv"][call["argv"].index("--manifest-path") + 1]).parent


class Recorder:
    """An ``execute`` that keeps what it was given and answers with ``answer`` (a result, or what makes one)."""

    def __init__(self, answer=None):
        self.calls, self.answer = [], answer

    def __call__(self, argv, *, cwd, env, timeout):
        self.calls.append({"argv": list(argv), "cwd": cwd, "env": dict(env), "timeout": timeout})
        if callable(self.answer):
            return self.answer(argv, cwd=cwd, env=env, timeout=timeout)
        return dict(self.answer or FAILED)


class RustShellTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_a_shell_is_normalized_and_what_is_wrong_with_one_is_said(self):
        self.assertEqual(rust.NAME, "rust")
        self.assertEqual(rust.check_shell({"crate": "toy"}), {"crate": "toy", "path": ".", "features": []})
        self.assertEqual(rust.check_shell({"crate": "my-crate", "path": "crates/inner/", "features": ["std", "serde/derive"]}),
                         {"crate": "my-crate", "path": "crates/inner", "features": ["std", "serde/derive"]})
        # Without the crate's default features, where a shell says so; said, it is part of what names a build.
        self.assertEqual(rust.check_shell({"crate": "toy", "default-features": False}),
                         {"crate": "toy", "path": ".", "features": [], "default-features": False})
        self.assertEqual(rust.check_shell({"crate": "toy", "default-features": True}), {"crate": "toy", "path": ".", "features": []})
        for wrong, word in (
                ({"crate": "toy", "default-features": "no"}, "default-features must be true or false"),
                # A crate named as the verifier's own program is: the shell's manifest would name it twice.
                ({"crate": "nanolize_runner"}, "a name of the verifier's own program"),
                ({"crate": "nanolize-runner"}, "a name of the verifier's own program"),
                ({"crate": "nanolize_shell_0123456789abcdef"}, "a name of the verifier's own program"),
                ("toy", "object"), ({}, "crate"), ({"crate": ""}, "crate"), ({"crate": "a b"}, "crate"),
                ({"crate": 'x"\n[profile.release]'}, "crate"), ({"crate": "toy", "path": "/abs"}, "path"),
                ({"crate": "toy", "path": "../up"}, "path"), ({"crate": "toy", "path": "a/../../b"}, "path"),
                ({"crate": "toy", "path": ""}, "path"), ({"crate": "toy", "path": 3}, "path"),
                ({"crate": "toy", "features": "std"}, "features"), ({"crate": "toy", "features": ["a b"]}, "features"),
                ({"crate": "toy", "features": ["std", "std"]}, "features"), ({"crate": "toy", "module": "x"}, "module")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, word):
                rust.check_shell(wrong)

    def test_the_default_shell_is_the_package_of_the_tree_and_none_for_a_workspace_root(self):
        self.assertIsNone(rust.default_shell(self.root))
        plant(self.root, {"Cargo.toml": '[workspace]\nmembers = ["crates/inner"]\n'})
        self.assertIsNone(rust.default_shell(self.root))
        plant(self.root, {"Cargo.toml": '[package]\nname = "httparse"\nversion = "1.0.0"\n', "src/lib.rs": ""})
        self.assertEqual(rust.default_shell(self.root), {"crate": "httparse", "path": ".", "features": []})
        # What only the tree shows: the shell's directory holds the crate it names.
        rust.check_tree(self.root, {"crate": "httparse"})
        for wrong, word in (({"crate": "other"}, "the crate httparse"), ({"crate": "httparse", "path": "sub"}, "no crate")):
            with self.assertRaisesRegex(ValueError, word):
                rust.check_tree(self.root, wrong)
        plant(self.root, {"Cargo.toml": "[package\nname ="})
        self.assertIsNone(rust.default_shell(self.root))
        # A crate without a library that a program can be built against has no shell: a designed file would fail to
        # build at its first line, and its designer would be told to repair what it did not break.
        for files, why in (
                ({"src/main.rs": "fn main() {}\n"}, "it has no library \\(no src/lib.rs\\)"),
                ({"src/lib.rs": "", "Cargo.toml": '[package]\nname = "tool"\nversion = "0.1.0"\n[lib]\ncrate-type = ["cdylib", "staticlib"]\n'},
                 "its library is of the kind cdylib, staticlib"),
                ({"src/lib.rs": "", "Cargo.toml": '[package]\nname = "tool"\nversion = "0.1.0"\n[lib]\nproc-macro = true\n'},
                 "it is a procedural macro"),
                ({"src/lib.rs": "", "Cargo.toml": '[package]\nname = "tool"\nversion = "0.1.0"\n[lib]\npath = "lib/tool.rs"\n'},
                 "it has no library \\(no lib/tool.rs\\)")):
            with self.subTest(why=why):
                tree = plant(Path(tempfile.mkdtemp(dir=self.root)), {"Cargo.toml": '[package]\nname = "tool"\nversion = "0.1.0"\n', **files})
                self.assertIsNone(rust.default_shell(tree))
                with self.assertRaisesRegex(ValueError, "no designed file can be built against it: " + why):
                    rust.check_tree(tree, {"crate": "tool"})
        for files in ({"src/lib.rs": "", "Cargo.toml": '[package]\nname = "tool"\nversion = "0.1.0"\n[lib]\ncrate-type = ["cdylib", "rlib"]\n'},
                      {"lib/tool.rs": "", "Cargo.toml": '[package]\nname = "tool"\nversion = "0.1.0"\n[lib]\npath = "lib/tool.rs"\n'},
                      {"src/lib.rs": "", "src/main.rs": "fn main() {}\n"}):
            tree = plant(Path(tempfile.mkdtemp(dir=self.root)), {"Cargo.toml": '[package]\nname = "tool"\nversion = "0.1.0"\n', **files})
            self.assertEqual(rust.default_shell(tree), {"crate": "tool", "path": ".", "features": []})
            rust.check_tree(tree, {"crate": "tool"})

    def test_available_says_which_programs_are_missing(self):
        with mock.patch.dict(os.environ, {"PATH": ""}):
            self.assertEqual(rust.available(), {"ok": False, "programs": {}, "missing": ["cargo", "rustc", "cc"]})
        found = rust.available(stand_in(self.root))
        self.assertTrue(found["ok"])
        self.assertEqual((sorted(found["programs"]), found["missing"]), (["cargo", "cc", "rustc"], []))
        os.unlink(found["programs"]["rustc"])
        self.assertEqual(rust.available({"PATH": str(self.root / "programs")})["missing"], ["rustc"])

    def test_units_names_the_files_a_slowdown_can_change_and_says_why_of_the_others(self):
        tree = plant(self.root / "tree", {
            "Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\n',
            "src/lib.rs": "pub mod alpha;\npub fn a() {}\n", "src/alpha.rs": "pub fn b() {}\n",
            "src/consts.rs": "pub const fn c() -> u8 { 1 }\npub const fn d() -> u8 { 2 }\n",
            "src/types.rs": "pub struct T;\npub trait Shape { fn area(&self) -> u64; }\nextern \"C\" { fn outside(); }\n",
            "src/generic.rs": "pub fn largest<T: PartialOrd + Copy>(values: &[T]) -> T { values[0] }\n"
                              "#[inline]\npub fn double(x: u64) -> u64 { x * 2 }\n",
            "src/bare.rs": "#[naked]\npub extern \"C\" fn bare() {}\npub const fn e() -> u8 { 3 }\n",
            "build.rs": "fn main() {}\n", "README.md": "fn text() {}\n", "tests/it.rs": "#[test]\nfn t() {}\n",
            "macros/Cargo.toml": '[package]\nname = "macros"\nversion = "0.1.0"\n[lib]\nproc-macro = true\n',
            "macros/src/lib.rs": "pub fn derive() {}\n",
            "crates/apart/Cargo.toml": '[package]\nname = "apart"\nversion = "0.1.0"\n', "crates/apart/src/lib.rs": "pub fn p() {}\n",
            "loose/free.rs": "pub fn f() {}\n"})
        (tree / "src" / "latin.rs").write_bytes(b"// caf\xe9\nfn x() {}\n")
        found = rust.units(tree, SHELL, ["src/lib.rs", "./src/alpha.rs", "src/consts.rs", "src/types.rs", "src/generic.rs", "src/bare.rs",
                                         "build.rs", "README.md", "tests/it.rs", "macros/src/lib.rs", "crates/apart/src/lib.rs",
                                         "loose/free.rs", "src/latin.rs", "gone.rs", "src/lib.rs"])
        self.assertEqual(set(found), {"slow", "knock", "unslowable", "reasons"})
        # A file with a function the statement can be put into, whatever its crate and whoever else has files there:
        # a leaf is told from its neighbours by its files. Generic and inline functions are slowed like any other.
        self.assertEqual(found["slow"], ["src/lib.rs", "src/alpha.rs", "src/generic.rs", "tests/it.rs", "crates/apart/src/lib.rs",
                                         "loose/free.rs"])
        self.assertEqual(found["unslowable"], ["src/consts.rs", "src/types.rs", "src/bare.rs", "build.rs", "README.md",
                                               "macros/src/lib.rs", "src/latin.rs", "gone.rs"])
        self.assertEqual(found["reasons"], {
            "src/consts.rs": "only const fn", "src/types.rs": "declarations only", "build.rs": "a build script",
            "src/bare.rs": "no function that can be marked (a naked function; const fn)",
            "README.md": "no Rust file", "macros/src/lib.rs": "a procedural macro's crate", "src/latin.rs": "cannot be read",
            "gone.rs": "no such file"})
        self.assertEqual(found["knock"], ["src/lib.rs", "src/alpha.rs", "src/consts.rs", "src/types.rs", "src/generic.rs", "src/bare.rs",
                                          "build.rs", "tests/it.rs", "macros/src/lib.rs", "crates/apart/src/lib.rs", "loose/free.rs",
                                          "src/latin.rs"])
        self.assertEqual(rust.units(tree, SHELL, []), {"slow": [], "knock": [], "unslowable": [], "reasons": {}})
        for wrong in (["../outside.rs"], ["/abs.rs"]):
            with self.assertRaises(ValueError):
                rust.units(tree, SHELL, wrong)
        with self.assertRaises(ValueError):
            rust.units(tree, {"crate": ""}, ["src/lib.rs"])


class RustBuildCallTests(unittest.TestCase):
    """What a build asks of cargo and writes for it, with a stand-in for cargo: nothing is compiled."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.tree, self.out = plant(self.root / "toy", TOY), self.root / "out"
        self.env = stand_in(self.root)

    def build(self, kind="test", files=(TEST,), execute=None, tree=None, shell=SHELL, env=None, **more):
        execute = execute or Recorder()
        result = rust.build(tree or self.tree, shell, kind, list(files), self.out, env=self.env if env is None else env,
                            execute=execute, **more)
        return result, execute

    def test_cargo_is_started_through_execute_outside_the_tree_with_the_shared_target_directory(self):
        result, execute = self.build(jobs=3, timeout=50)
        self.assertEqual((result["status"], result["program"], result["env"]), ("failed", None, {}))
        call, = execute.calls
        argv = call["argv"]
        self.assertEqual(argv[:8], [self.env["PATH"] + "/cargo", "build", "--release", "--color", "never",
                                    "--message-format", "short", "--manifest-path"])
        shell = Path(argv[8]).parent
        self.assertEqual((shell.parent.parent, shell.name), (self.out / "b", "shell"))
        self.assertEqual(argv[9:], ["--target-dir", str(self.out / "target"), "--offline", "-j", "3"])
        # In no directory of the tree: cargo reads its configuration from where it is started and from above there.
        self.assertEqual(call["cwd"], os.sep)
        self.assertFalse(self.tree == Path(call["cwd"]) or self.tree in Path(call["cwd"]).parents)
        # The compiler's temporary directory is the build's own, and gone when the build has ended.
        self.assertEqual(call["env"], {**self.env, "TMPDIR": str(self.out / "tmp")})
        self.assertFalse((self.out / "tmp").exists())
        self.assertTrue(0 < call["timeout"] <= 50)
        manifest = (shell / "Cargo.toml").read_text()
        self.assertIn('[workspace]\n', manifest)
        # Neither of the verifier's two packages ever runs a build script: one put beside them is not started.
        self.assertIn("\nbuild = false\n", manifest.split("[workspace]")[0])
        self.assertIn("\nbuild = false\n", (self.out / "runner" / "Cargo.toml").read_text().split("[workspace]")[0])
        # The runner's crate is a workspace of its own too: inside a tree that is one it is no member of the tree's.
        self.assertIn("\n[workspace]\n", (self.out / "runner" / "Cargo.toml").read_text())
        _, without = self.build(shell={"crate": "toy", "default-features": False, "features": ["extra"]})
        self.assertIn('toy = { path = "%s", features = ["extra"], default-features = false }' % self.tree,
                      (shell_of(without.calls[0]) / "Cargo.toml").read_text())
        self.assertNotEqual(shell_of(without.calls[0]), shell)
        self.assertIn('toy = { path = "%s", features = [] }' % self.tree, manifest)
        self.assertIn('nanolize_runner = { path = "%s" }' % (self.out / "runner"), manifest)
        self.assertIn("[profile.release]\nopt-level = 3\ndebug = false\n", manifest)
        self.assertNotIn("[profile.release.package", manifest)
        main = (shell / "src" / "main.rs").read_text()
        self.assertIn('#[path = "%s/%s"] mod designed_0;' % (self.tree, TEST), main)
        self.assertIn("let cases: Vec<(&'static str, fn())> = designed_0::tests();", main)
        self.assertIn('kind: "test"', main)
        self.assertIn("factor: None,", main)  # no file of this build is slowed
        self.assertIn('names: &[Some(&["alpha_sums", "beta_shouts", "started"', main)  # the cases the file's text shows
        self.assertIn("knocked: false,", main)
        # A file whose list cannot be read is built without names: its program's list is held against nothing.
        named = plant(self.root / "named", {**TOY, "tests/designed/test_named.rs": "const NAME: &str = \"one\";\n"
                                            "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(NAME, || {})]\n}\n"})
        _, execute = self.build(tree=named, files=[TEST, "tests/designed/test_named.rs"])
        self.assertIn('"leaves"]), None],', (shell_of(execute.calls[0]) / "src" / "main.rs").read_text())
        # A path is written as a string of Rust, whatever characters it holds.
        odd = plant(self.root / 'a"quote' / "back\\slash", TOY)
        _, execute = self.build(tree=odd)
        self.assertIn('#[path = "%s/a\\"quote/back\\\\slash/%s"] mod designed_0;' % (self.root, TEST),
                      (shell_of(execute.calls[0]) / "src" / "main.rs").read_text())
        self.assertEqual((self.out / "runner" / "src" / "lib.rs").read_text(),
                         (Path(rust.__file__).with_name("assets") / "rust" / "runner.rs").read_text())
        self.assertEqual(snapshot(self.tree), {name: hashlib.sha256(text.encode()).hexdigest() for name, text in TOY.items()})
        # Without an execute of the caller's it is the common layer's.
        recorder = Recorder()
        with mock.patch.object(common, "execute", recorder):
            rust.build(self.tree, SHELL, "test", [TEST], self.out, env=self.env)
        self.assertEqual(recorder.calls[0]["argv"], argv[:9] + ["--target-dir", str(self.out / "target"), "--offline"])

    def test_each_call_has_a_directory_of_its_own_by_what_it_builds(self):
        places = set()
        for more in ({}, {"unoptimised": ["toy"]}, {"knock": ["src/alpha.rs"]}, {"files": [BENCH], "kind": "benchmark"},
                     {"slow": ["src/alpha.rs"]}, {"slow": ["src/alpha.rs"], "factor": 3}, {"slow": ["src/beta.rs"]},
                     {"slow": ["src/alpha.rs"], "factor": 1.0}, {"factor": 3}, {}):
            _, execute = self.build(**more)
            places.add(shell_of(execute.calls[0]))
        # The same call builds in the same place; two that differ in the factor alone are two programs; where no
        # file is slowed the factor says nothing.
        self.assertEqual(len(places), 7)

    def test_two_builds_into_one_directory_at_a_time_follow_each_other(self):
        spans, guard = [], threading.Lock()

        def cargo(argv, *, cwd, env, timeout):
            begun = time.monotonic()
            time.sleep(0.3)
            with guard:
                spans.append((begun, time.monotonic()))
            return dict(FAILED)

        answers = []
        threads = [threading.Thread(target=lambda kind=kind, file=file: answers.append(rust.build(
            self.tree, SHELL, kind, [file], self.out, env=self.env, execute=cargo)["status"]))
            for kind, file in (("test", TEST), ("benchmark", BENCH), ("test", TEST))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertEqual(answers, ["failed"] * 3)
        spans.sort()
        self.assertTrue(all(later[0] >= earlier[1] for earlier, later in zip(spans, spans[1:])), spans)

    def test_a_crate_is_built_without_optimisation_where_asked_and_features_are_asked_of_the_crate(self):
        result, execute = self.build(unoptimised=["toy", "inner-crate"], shell={"crate": "toy", "features": ["std", "x/y"]})
        manifest = (shell_of(execute.calls[0]) / "Cargo.toml").read_text()
        self.assertEqual((result["unoptimised"], result["slowed"]), (["inner-crate", "toy"], []))
        self.assertEqual(execute.calls[0]["argv"][execute.calls[0]["argv"].index("--target-dir") + 1], str(self.out / "target"))
        self.assertIn("[profile.release.package.toy]\nopt-level = 0\n", manifest)
        self.assertIn("[profile.release.package.inner-crate]\nopt-level = 0\n", manifest)
        self.assertIn('features = ["std", "x/y"] }', manifest)
        # A crate that is no crate of the build was not built so: cargo says so, and the result does not name it.
        warned = {**FAILED, "stderr": "warning: profile package spec `inner-crate` in profile `release` did not match any packages\n"}
        result, _ = self.build(unoptimised=["toy", "inner-crate"], execute=Recorder(warned))
        self.assertEqual(result["unoptimised"], ["toy"])
        for wrong in (["toy]\nx = 1"], [""], [3]):
            with self.assertRaises(ValueError):
                self.build(unoptimised=wrong)

    def test_a_slowed_file_gets_the_slowdowns_statement_in_the_kept_copy_and_the_program_its_factor(self):
        plant(self.tree, {"README.md": "fn text() {}\n", "build.rs": "fn main() {}\n", "src/fixed.rs": "pub const fn fixed() -> u64 { 3 }\n"})
        before = snapshot(self.tree)
        result, execute = self.build(slow=["./src/alpha.rs", "README.md", "build.rs", "src/fixed.rs", "src/gone.rs"], factor=3)
        call, copy = execute.calls[0], self.out / "knocked-tree"
        # What was slowed is what got a statement, named as units names it.
        self.assertEqual((result["slowed"], result["knocked"], result["unoptimised"]), (["src/alpha.rs"], [], []))
        self.assertEqual(result["slowed"], rust.units(self.tree, SHELL, ["./src/alpha.rs", "README.md", "build.rs"])["slow"])
        self.assertEqual(snapshot(self.tree), before)  # the tree is not written: the copy is
        text = (copy / "src" / "alpha.rs").read_text()
        self.assertEqual((text.count(rust.SLOW), text.count(rust.GUARD), text.replace(rust.SLOW, "")), (ALPHA, 0, TOY["src/alpha.rs"]))
        self.assertIn("pub fn sum_squares(n: u64) -> u64 {" + rust.SLOW + "\n", text)
        self.assertIn("pub const fn limit() -> u64 {\n", text)  # a const fn is left, as a knockout leaves it
        self.assertEqual((copy / "src" / "beta.rs").read_text(), TOY["src/beta.rs"])
        # The same copy, the same target directory and the same capped lints as a knocked build.
        self.assertEqual(call["argv"][call["argv"].index("--target-dir") + 1], str(self.out / "target-knocked"))
        self.assertEqual(call["env"]["RUSTFLAGS"], "--cap-lints allow")
        self.assertIn('toy = { path = "%s", features = [] }' % copy, (shell_of(call) / "Cargo.toml").read_text())
        # The factor is the program's: its main hands it to the runner.
        self.assertIn('factor: Some("3.0"),', (shell_of(call) / "src" / "main.rs").read_text())
        note = json.loads((shell_of(call).parent / "slowed.json").read_text())
        self.assertEqual((note["guarded"], [(item["file"], item["reason"], item["names"]) for item in note["left"] if "functions" in item]),
                         ({"src/alpha.rs": ALPHA, "src/fixed.rs": 0},
                          [("src/alpha.rs", rust.CONST, ["limit"]), ("src/fixed.rs", rust.CONST, ["fixed"])]))
        self.assertFalse((shell_of(call).parent / "knocked.json").exists())
        # The factor 0 marks all the same; another factor is another program of the same copy.
        result, execute = self.build(slow=["src/alpha.rs"], factor=0)
        self.assertEqual(result["slowed"], ["src/alpha.rs"])
        self.assertIn('factor: Some("0.0"),', (shell_of(execute.calls[0]) / "src" / "main.rs").read_text())
        self.assertEqual((copy / "src" / "alpha.rs").read_text(), text)
        # One file slowed and another knocked out in one call; one file in both lists is refused.
        result, _ = self.build(slow=["src/alpha.rs"], knock=["src/beta.rs"])
        self.assertEqual((result["slowed"], result["knocked"]), (["src/alpha.rs"], ["src/beta.rs"]))
        self.assertEqual(((copy / "src" / "alpha.rs").read_text().count(rust.SLOW), (copy / "src" / "beta.rs").read_text().count(rust.GUARD)),
                         (ALPHA, BETA))
        with self.assertRaisesRegex(ValueError, "not both: src/alpha.rs"):
            self.build(slow=["src/alpha.rs", "src/beta.rs"], knock=["./src/alpha.rs"])
        for wrong in (-1, "1", True, float("inf"), float("nan"), None):
            with self.subTest(factor=wrong), self.assertRaisesRegex(ValueError, "factor"):
                self.build(slow=["src/alpha.rs"], factor=wrong)
        # A crate of the 2024 edition gets the statement in the form it takes.
        newer = plant(self.root / "newer", {"Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2024"\n',
                                            "src/lib.rs": "pub fn two() -> u64 {\n    2\n}\n", TEST: GOOD})
        self.build(tree=newer, slow=["src/lib.rs"])
        self.assertEqual((copy / "src" / "lib.rs").read_text(), "pub fn two() -> u64 {" + rust.SLOW_2024 + "\n    2\n}\n")
        self.assertIn('{ unsafe extern "C" { fn nanolize_slow_enter() -> u8;', rust.SLOW_2024)

    def test_the_trees_cargo_configuration_reaches_a_build_only_in_where_its_dependencies_come_from(self):
        # Without a configuration in the tree nothing is handed to cargo.
        _, execute = self.build()
        self.assertNotIn("--config", execute.calls[0]["argv"])
        plant(self.tree, {".cargo/config.toml": """paths = ["fake"]

[build]
rustc-wrapper = "tools/wrap.sh"
rustc = "tools/rustc"
rustflags = ["--cfg", "theirs"]
target-dir = "elsewhere"

[target.x86_64-unknown-linux-gnu]
linker = "tools/ld"
runner = "tools/run"

[profile.release.package.toy]
opt-level = 3

[env]
THEIRS = "1"

[alias]
b = "build"

[source.crates-io]
replace-with = "vendored"

[source.vendored]
directory = "vendor"
branch = 7

[registries.mine]
index = "https://example.invalid/index"
token = "secret"

[net]
offline = true
retry = 3
ssh = { known-hosts = ["x"] }
"""})
        _, execute = self.build()
        call = execute.calls[0]
        given = Path(call["argv"][call["argv"].index("--config") + 1])
        self.assertEqual(given, shell_of(call).parent / "config.toml")
        # Where the tree's dependencies come from, a directory made absolute; no program, no flag, no profile, no secret.
        self.assertEqual(tomllib.loads(given.read_text()), {
            "source": {"crates-io": {"replace-with": "vendored"}, "vendored": {"directory": str(self.tree / "vendor")}},
            "registries": {"mine": {"index": "https://example.invalid/index"}}, "net": {"offline": True, "retry": 3}})
        self.assertEqual(call["env"], {**self.env, "TMPDIR": str(self.out / "tmp")})
        self.assertEqual(call["cwd"], os.sep)
        # The files between the crate's directory and the tree's root, the nearer one first; the old name of the file too.
        space = plant(self.root / "space", {
            "Cargo.toml": '[workspace]\nmembers = ["crates/inner"]\n',
            ".cargo/config": '[source.vendored]\ndirectory = "far"\nregistry = "https://example.invalid/far"\n',
            "crates/inner/.cargo/config.toml": '[source.vendored]\ndirectory = "near"\n',
            "crates/other/.cargo/config.toml": '[source.vendored]\ndirectory = "beside"\n',
            "crates/inner/Cargo.toml": '[package]\nname = "inner"\nversion = "0.1.0"\n', "crates/inner/src/lib.rs": "",
            "crates/inner/t.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![]\n}\n"})
        _, execute = self.build(tree=space, shell={"crate": "inner", "path": "crates/inner"}, files=["crates/inner/t.rs"])
        call = execute.calls[0]
        self.assertEqual(tomllib.loads(Path(call["argv"][call["argv"].index("--config") + 1]).read_text()), {
            "source": {"vendored": {"directory": str(space / "crates" / "inner" / "near"), "registry": "https://example.invalid/far"}}})

    def test_a_toolchain_file_of_the_tree_gives_its_channel_and_nothing_else(self):
        def channel(files, env=None, shell=SHELL, test=TEST):
            tree = plant(Path(tempfile.mkdtemp(dir=self.root)), {**TOY, **files})
            _, execute = self.build(tree=tree, shell=shell, files=[test], env={**self.env, **(env or {})})
            return execute.calls[0]["env"].get("RUSTUP_TOOLCHAIN")

        self.assertIsNone(channel({}))
        self.assertEqual(channel({"rust-toolchain.toml": '[toolchain]\nchannel = "1.75.0"\ncomponents = ["clippy"]\n'}), "1.75.0")
        self.assertEqual(channel({"rust-toolchain": "nightly-2024-01-01\n"}), "nightly-2024-01-01")  # the old form: a name
        self.assertEqual(channel({"rust-toolchain": '[toolchain]\nchannel = "beta"\n'}), "beta")
        # The environment's own word stands, as it does for rustup.
        self.assertEqual(channel({"rust-toolchain.toml": '[toolchain]\nchannel = "1.75.0"\n'}, env={"RUSTUP_TOOLCHAIN": "stable"}), "stable")
        # A compiler the tree names by a path is not taken, nor a name that is none.
        self.assertIsNone(channel({"rust-toolchain.toml": '[toolchain]\npath = "tools/chain"\n'}))
        self.assertIsNone(channel({"rust-toolchain.toml": '[toolchain]\nchannel = "../tools/chain"\n'}))
        self.assertIsNone(channel({"rust-toolchain": "two words\n"}))
        self.assertIsNone(channel({"rust-toolchain.toml": "not toml ["}))
        # The nearest file from the crate's directory upward.
        inner = {"Cargo.toml": '[workspace]\nmembers = ["crates/inner"]\n', "rust-toolchain.toml": '[toolchain]\nchannel = "far"\n',
                 "crates/inner/Cargo.toml": '[package]\nname = "inner"\nversion = "0.1.0"\n', "crates/inner/src/lib.rs": "",
                 "crates/inner/t.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![]\n}\n"}
        self.assertEqual(channel(inner, shell={"crate": "inner", "path": "crates/inner"}, test="crates/inner/t.rs"), "far")
        self.assertEqual(channel({**inner, "crates/inner/rust-toolchain": "near\n"}, shell={"crate": "inner", "path": "crates/inner"},
                                 test="crates/inner/t.rs"), "near")

    def made(self, argv, text="program"):
        """What cargo would have made of the shell a recorded call builds: a program in the target directory."""
        package = tomllib.loads((shell_of({"argv": argv}) / "Cargo.toml").read_text())["package"]["name"]
        program = Path(argv[argv.index("--target-dir") + 1]) / "release" / package
        program.parent.mkdir(parents=True, exist_ok=True)
        program.write_text(text)
        return dict(PASSED)

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "nothing is closed to the system's administrator")
    def test_the_verifiers_own_sources_are_closed_while_cargo_runs_and_a_build_that_changed_one_has_failed(self):
        runner, seen = self.out / "runner", {}

        def modes(shell):
            return {name: stat.S_IMODE(os.stat(path).st_mode) for name, path in (
                ("main.rs", shell / "src" / "main.rs"), ("Cargo.toml", shell / "Cargo.toml"), ("lib.rs", runner / "src" / "lib.rs"),
                ("runner/Cargo.toml", runner / "Cargo.toml"), ("src", shell / "src"), ("shell", shell), ("runner", runner),
                ("runner/src", runner / "src"))}

        def honest(argv, *, cwd, env, timeout):
            shell = shell_of({"argv": argv})
            seen["modes"] = modes(shell)
            for path in (shell / "src" / "main.rs", runner / "src" / "lib.rs", shell / "src" / "more.rs", runner / "build.rs"):
                with self.assertRaises(PermissionError):
                    path.write_text("// the tree's\n")
            seen["beside"] = sorted(os.listdir(shell / "src")) + sorted(os.listdir(shell))
            (shell / "Cargo.lock").write_text("version = 3\n")  # cargo's own file of the shell
            return self.made(argv)

        result, execute = self.build(execute=Recorder(honest))
        shell = shell_of(execute.calls[0])
        self.assertEqual((result["status"], Path(result["program"]).read_text()), ("built", "program"))
        self.assertEqual(seen["modes"], {"main.rs": 0o444, "Cargo.toml": 0o444, "lib.rs": 0o444, "runner/Cargo.toml": 0o444,
                                         "src": 0o555, "runner": 0o555, "runner/src": 0o555, "shell": 0o755})
        # When cargo has ended everything can be written and removed again, by whoever clears the directory.
        self.assertEqual(modes(shell), {"main.rs": 0o644, "Cargo.toml": 0o644, "lib.rs": 0o644, "runner/Cargo.toml": 0o644,
                                        "src": 0o755, "runner": 0o755, "runner/src": 0o755, "shell": 0o755})
        main, source = (shell / "src" / "main.rs").read_text(), (runner / "src" / "lib.rs").read_text()

        # A build script that opens a file first and writes it: cargo says it built, and the build has failed.
        def forged(path, text="fn main() {}\n"):
            def cargo(argv, *, cwd, env, timeout):
                answer, where = self.made(argv, "forged"), path(shell_of({"argv": argv}))
                os.chmod(where.parent, 0o755)
                if where.exists():
                    os.chmod(where, 0o644)
                where.write_text(text)
                return answer
            return cargo

        for path, word in ((lambda shell: shell / "src" / "main.rs", "the program's main.rs was changed while the build ran"),
                           (lambda shell: shell / "Cargo.toml", "the program's manifest was changed while the build ran"),
                           (lambda shell: runner / "src" / "lib.rs", "the runner's source was changed while the build ran"),
                           (lambda shell: runner / "Cargo.toml", "the runner's manifest was changed while the build ran"),
                           (lambda shell: shell / "build.rs", "a file was put beside the verifier's own sources while the build ran"),
                           (lambda shell: runner / "src" / "more.rs", "a file was put beside the verifier's own sources while the build ran")):
            with self.subTest(word=word):
                result, _ = self.build(execute=Recorder(forged(path)))
                self.assertEqual((result["status"], result["program"]), ("failed", None))
                self.assertEqual([(place["file"], place["line"]) for place in result["places"]], [(rust.BUILD_SHELL, 1)])
                self.assertTrue(result["places"][0]["word"].startswith(word), result["places"])
                self.assertIn(word, result["log_tail"])
                self.assertFalse((shell.parent / "program").exists())
                # The next build writes its own text again, with a time cargo takes for a change, and finds nothing beside it.
                result, execute = self.build(execute=Recorder(honest))
                self.assertEqual((result["status"], seen["beside"]), ("built", ["main.rs", "Cargo.lock", "Cargo.toml", "src"]))
                self.assertEqual(((shell / "src" / "main.rs").read_text(), (runner / "src" / "lib.rs").read_text()), (main, source))
        # A runner that cargo says it compiled from another place is not the verifier's, whatever the files say.
        def elsewhere(argv, *, cwd, env, timeout):
            return {**self.made(argv), "stderr": "   Compiling nanolize_runner v0.0.0 (%s/fake)\n" % self.tree}
        result, _ = self.build(execute=Recorder(elsewhere))
        self.assertEqual((result["status"], result["places"][0]["file"]), ("failed", rust.BUILD_SHELL))
        self.assertIn("the runner was built from another place", result["places"][0]["word"])
        def here(argv, *, cwd, env, timeout):
            return {**self.made(argv), "stderr": "   Compiling nanolize_runner v0.0.0 (%s)\n" % runner}
        self.assertEqual(self.build(execute=Recorder(here))[0]["status"], "built")

    def test_a_build_belongs_to_the_bytes_the_compiler_read_of_the_tree_not_to_their_times(self):
        plant(self.tree, {"build.rs": "fn main() {}\n", "tests/designed/data.txt": "first\n", "tests/designed/with space.txt": "x\n",
                          "tests/designed/more.txt": "first\n"})
        target = self.out / "target"

        def cargo(moment=None, clean=PASSED):
            """A cargo that leaves, for each crate, the compiler's list of the files it read, with the time ``moment``
            (none: it builds nothing and writes no list); ``clean``: its answer where it is asked to clean."""
            def answer(argv, *, cwd, env, timeout):
                if argv[1] == "clean":
                    return dict(clean)
                package = tomllib.loads((shell_of({"argv": argv}) / "Cargo.toml").read_text())["package"]["name"]
                # One file more is read for a benchmark's program than for a test's.
                more = [self.tree / "tests/designed/more.txt"] if 'kind: "benchmark"' in (shell_of({"argv": argv}) / "src/main.rs").read_text() else []
                # (The crate's list where an older cargo keeps it, the others where a newer one does.)
                lists = {"deps/toy-0a1b.d": [self.tree / "src/lib.rs", self.tree / "src/alpha.rs", self.tree / "src/beta.rs"],
                         "build/%s/2c3d/out/%s.d" % (package, package): [
                             "src/main.rs", self.tree / TEST, self.tree / "tests/designed/data.txt", self.tree / "tests/designed/with space.txt",
                             *more],
                         "build/toy/4e5f/out/build_script_build-4e5f.d": [self.tree / "build.rs"],
                         "build/dep/6a7b/out/dep-6a7b.d": ["/elsewhere/registry/dep-1.0.0/src/lib.rs",
                                                           self.out / "knocked-tree" / "src/alpha.rs"]}
                for name, files in lists.items() if moment is not None else ():
                    place = Path(argv[argv.index("--target-dir") + 1]) / "release" / name
                    place.parent.mkdir(parents=True, exist_ok=True)
                    names = " ".join(str(file).replace(" ", "\\ ") for file in files)
                    place.write_text("%s: %s\n\n# env-dep:CARGO=x\n%s:\n" % (str(place)[:-2], names, names.split(" ")[0]))
                    os.utime(place, ns=(moment, moment))
                return dict(FAILED)
            return Recorder(answer)

        def calls(execute):
            return [(call["argv"][1], [call["argv"][at + 1] for at, word in enumerate(call["argv"]) if word == "-p"])
                    for call in execute.calls]

        def old(name, text):
            """Other bytes under the time the file had: what a copy that keeps times makes of a tree."""
            moment = os.stat(self.tree / name).st_mtime_ns
            (self.tree / name).write_text(text)
            os.utime(self.tree / name, ns=(moment, moment))

        first, second, third, fourth = (1_700_000_000_000_000_000 + number * 5_000_000_000 for number in range(4))
        _, execute = self.build(execute=cargo(first))
        self.assertEqual(calls(execute), [("build", [])])
        record = json.loads((self.out / "target.inputs.json").read_text())
        # Kept: what the compiler read of the tree, by its bytes; nothing of another place or of the build directory.
        package = "nanolize_shell_" + shell_of(execute.calls[0]).parent.name
        self.assertEqual({name: sorted(Path(file).name for file in entry["files"]) for name, entry in record.items()}, {
            "release/deps/toy-0a1b.d": ["alpha.rs", "beta.rs", "lib.rs"],
            "release/build/%s/2c3d/out/%s.d" % (package, package): ["data.txt", "test_toy.rs", "with space.txt"],
            "release/build/toy/4e5f/out/build_script_build-4e5f.d": ["build.rs"]})
        self.assertEqual(record["release/deps/toy-0a1b.d"]["files"][str(self.tree / "src/alpha.rs")],
                         hashlib.sha256(TOY["src/alpha.rs"].encode()).hexdigest())
        # Nothing changed: cargo is asked to build, and that is all.
        self.assertEqual(calls(self.build(execute=cargo(first))[1]), [("build", [])])
        # A file of the crate with other bytes and its old time: the crate is cleaned first, so that cargo builds it again.
        old("src/alpha.rs", TOY["src/alpha.rs"] + "// restored from a copy\n")
        _, execute = self.build(execute=cargo())
        self.assertEqual(calls(execute), [("clean", ["toy"]), ("build", [])])
        clean = execute.calls[0]
        self.assertEqual(clean["argv"][:5], [self.env["PATH"] + "/cargo", "clean", "--release", "--color", "never"])
        self.assertEqual((clean["cwd"], clean["argv"][clean["argv"].index("--target-dir") + 1],
                          shell_of(clean) == shell_of(execute.calls[1]), "--offline" in clean["argv"]), (os.sep, str(target), True, True))
        # A list that is as it was (its time and its size) was not written again: the crate was not compiled, and the
        # record still says what it was compiled from.
        self.assertEqual(calls(self.build(execute=cargo())[1]), [("clean", ["toy"]), ("build", [])])
        self.assertEqual(calls(self.build(execute=cargo(first))[1]), [("clean", ["toy"]), ("build", [])])
        # Where cargo cannot clean the package, nothing of the directory counts as built.
        (target / "release" / "libtoy.rlib").write_text("what was built of the old bytes")
        self.assertEqual(calls(self.build(execute=cargo(first, clean=FAILED))[1]), [("clean", ["toy"]), ("build", [])])
        self.assertFalse((target / "release" / "libtoy.rlib").exists())
        # The crate was compiled again (its list is another): from here on the record holds the new bytes.
        self.assertEqual(calls(self.build(execute=cargo(second))[1]), [("clean", ["toy"]), ("build", [])])
        self.assertEqual(calls(self.build(execute=cargo(second))[1]), [("build", [])])
        # The build script's own source.
        old("build.rs", "fn main() { /* other */ }\n")
        self.assertEqual(calls(self.build(execute=cargo(third))[1]), [("clean", ["toy"]), ("build", [])])
        # A file a designed file includes: nothing to clean, and the shell's main.rs gets a time cargo takes for a change.
        _, execute = self.build(execute=cargo(third))
        main = shell_of(execute.calls[0]) / "src" / "main.rs"
        bound = time.time_ns() + 1_200_000_000
        os.utime(self.out / "target.stamp", ns=(bound, bound))
        bound = os.stat(self.out / "target.stamp").st_mtime_ns
        old("tests/designed/data.txt", "second\n")
        seen = []
        _, execute = self.build(execute=Recorder(lambda argv, **more: (seen.append(os.stat(main).st_mtime_ns), cargo(fourth).answer(argv, **more))[1]))
        self.assertEqual(calls(execute), [("build", [])])
        self.assertGreater(seen[0], bound)
        self.assertEqual(calls(self.build(execute=cargo(fourth))[1]), [("build", [])])
        # What another program of the directory read is that program's own build's matter: a file that only the
        # benchmark's program includes leaves the test's program as it is, and makes the benchmark's be compiled again.
        _, execute = self.build(kind="benchmark", files=[BENCH], execute=cargo(fourth))
        other = shell_of(execute.calls[0]) / "src" / "main.rs"
        old("tests/designed/more.txt", "second\n")

        def ahead():
            moment = time.time_ns() + 1_200_000_000
            os.utime(self.out / "target.stamp", ns=(moment, moment))
            return os.stat(self.out / "target.stamp").st_mtime_ns

        bound = ahead()
        self.assertEqual(calls(self.build(execute=cargo())[1]), [("build", [])])
        self.assertLess(max(os.stat(main).st_mtime_ns, os.stat(other).st_mtime_ns), bound)
        bound = ahead()
        self.build(kind="benchmark", files=[BENCH], execute=cargo())
        self.assertGreater(os.stat(other).st_mtime_ns, bound)
        self.assertLess(os.stat(main).st_mtime_ns, bound)
        # A file that is gone is another file too.
        (self.tree / "src" / "beta.rs").unlink()
        self.assertEqual(calls(self.build(execute=cargo(fourth))[1]), [("clean", ["toy"]), ("build", [])])
        # With the build directory inside the tree, what the compiler read of the kept copy is no file of the tree:
        # the copy is compared by its bytes anyway, and cargo sees what was written there by its time.
        self.out = self.tree / ".nanolize-compiled" / "rust"
        self.build(knock=["src/alpha.rs"], execute=cargo(first))
        record = json.loads((self.out / "target-knocked.inputs.json").read_text())
        self.assertEqual(sorted(Path(file).name for entry in record.values() for file in entry["files"]),
                         ["alpha.rs", "beta.rs", "build.rs", "data.txt", "lib.rs", "test_toy.rs", "with space.txt"])  # the tree's own
        self.assertNotIn("knocked-tree", json.dumps(record))
        self.assertEqual(calls(self.build(knock=["src/lib.rs"], execute=cargo(first))[1]), [("build", [])])

    def test_a_crate_that_the_trees_own_build_is_built_with_is_left_and_the_reason_is_said(self):
        # The statement calls a function of the runner's, and the runner is no part of a build script or of a procedural
        # macro: a crate either of them is built with cannot hold it.
        space = plant(self.root / "space", {
            "Cargo.toml": '[workspace]\nmembers = ["crates/*"]\n[workspace.dependencies]\nshared = { path = "crates/shared" }\n',
            "crates/app/Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\n[dependencies]\ncore_lib = { path = "../core_lib" }\n'
                                     'derive_it = { path = "../derive_it" }\nplain = { path = "../plain" }\n'
                                     '[build-dependencies]\ncore_lib = { path = "../core_lib" }\n',
            "crates/app/build.rs": "fn main() { let _ = core_lib::double(2); }\n", "crates/app/src/lib.rs": "pub fn app() -> u64 { core_lib::double(1) }\n",
            "crates/core_lib/Cargo.toml": '[package]\nname = "core_lib"\nversion = "0.1.0"\n[dependencies]\ndeep = { path = "../deep" }\n',
            "crates/core_lib/src/lib.rs": "pub fn double(x: u64) -> u64 { deep::add(x, x) }\n",
            "crates/deep/Cargo.toml": '[package]\nname = "deep"\nversion = "0.1.0"\n', "crates/deep/src/lib.rs": "pub fn add(a: u64, b: u64) -> u64 { a + b }\n",
            "crates/derive_it/Cargo.toml": '[package]\nname = "derive_it"\nversion = "0.1.0"\n[lib]\nproc-macro = true\n'
                                           '[dependencies]\nshared = { workspace = true }\n',
            "crates/derive_it/src/lib.rs": "pub fn derive() -> u64 { shared::one() }\n",
            "crates/shared/Cargo.toml": '[package]\nname = "shared"\nversion = "0.1.0"\n', "crates/shared/src/lib.rs": "pub fn one() -> u64 { 1 }\n",
            "crates/plain/Cargo.toml": '[package]\nname = "plain"\nversion = "0.1.0"\n', "crates/plain/src/lib.rs": "pub fn plain() -> u64 { 3 }\n",
            "crates/app/t.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"app\", || assert_eq!(app::app(), 2))]\n}\n"})
        files = ["crates/core_lib/src/lib.rs", "crates/deep/src/lib.rs", "crates/shared/src/lib.rs", "crates/plain/src/lib.rs",
                 "crates/app/src/lib.rs", "crates/derive_it/src/lib.rs", "crates/app/build.rs"]
        shell = {"crate": "app", "path": "crates/app"}
        result, execute = self.build(tree=space, shell=shell, files=["crates/app/t.rs"], knock=files)
        # Knocked: the shell's own crate and a crate that only the program is built with.
        self.assertEqual(result["knocked"], ["crates/plain/src/lib.rs", "crates/app/src/lib.rs"])
        note = json.loads((shell_of(execute.calls[0]).parent / "knocked.json").read_text())
        self.assertEqual({item["file"]: item["reason"] for item in note["left"]}, {
            "crates/core_lib/src/lib.rs": rust.LINKED,  # the build script of the shell's crate is built with it
            "crates/deep/src/lib.rs": rust.LINKED,      # and with what it depends on
            "crates/shared/src/lib.rs": rust.LINKED,    # a procedural macro's crate is built with it (named by the workspace)
            "crates/derive_it/src/lib.rs": "a file of a procedural macro's crate: it runs when the crates that use it are compiled",
            "crates/app/build.rs": "a build script: it runs when the crate is built"})
        copy = self.out / "knocked-tree"
        self.assertEqual(((copy / "crates/core_lib/src/lib.rs").read_text().count(rust.GUARD), (copy / "crates/plain/src/lib.rs").read_text().count(rust.GUARD)),
                         (0, 1))
        # The same for a slowdown, and what `units` says of a leaf's files is what a build then does.
        result, _ = self.build(tree=space, shell=shell, files=["crates/app/t.rs"], slow=files)
        self.assertEqual(result["slowed"], ["crates/plain/src/lib.rs", "crates/app/src/lib.rs"])
        found = rust.units(space, shell, files)
        self.assertEqual((found["slow"], found["reasons"]["crates/deep/src/lib.rs"]), (
            result["slowed"], "a file of a crate that a build script or a procedural macro of the tree is built with"))
        # From another crate's shell nothing of the build is built with them: there they are knocked out.
        result, _ = self.build(tree=space, shell={"crate": "core_lib", "path": "crates/core_lib"}, files=["crates/app/t.rs"], knock=files[:2])
        self.assertEqual(result["knocked"], files[:2])

    def test_what_is_asked_wrongly_is_refused_and_a_missing_designed_file_is_a_failed_build(self):
        for more in ({"kind": "tests"}, {"files": []}, {"files": [TEST, TEST]}, {"files": ["../x.rs"]}, {"jobs": 0},
                     {"shell": {"crate": "toy", "path": ".."}}, {"slow": ["../x.rs"]}, {"knock": ["/x.rs"]}):
            with self.subTest(more=more), self.assertRaises(ValueError):
                self.build(**more)
        result, execute = self.build(files=["tests/designed/test_gone.rs"])
        self.assertEqual((result["status"], result["places"], execute.calls),
                         ("failed", [{"file": "tests/designed/test_gone.rs", "line": 1, "word": "the designed file does not exist"}], []))

    def test_without_the_toolchain_nothing_is_written_and_a_cargo_that_cannot_start_is_unavailable(self):
        result, execute = self.build(env={"PATH": ""})
        self.assertEqual((result["status"], result["program"], result["missing"], execute.calls, self.out.exists()),
                         ("unavailable", None, ["cargo", "rustc", "cc"], [], False))
        self.assertIn("cargo", result["log_tail"])
        result, _ = self.build(execute=Recorder({"status": "execution_failed", "exit_code": None, "stdout": "", "stderr": "no such program"}))
        self.assertEqual((result["status"], result["log_tail"]), ("unavailable", "no such program"))
        # The program the caller's runner could not start is named, under the key every toolkit's result has for it.
        self.assertEqual((result["not_started"], result["places"], result["program"], "missing" in result), ("cargo", [], None, False))
        result, _ = self.build(execute=Recorder({"status": "timed_out", "exit_code": None, "stdout": "", "stderr": "x" * 5000}))
        self.assertEqual((result["status"], result["program"], len(result["log_tail"])), ("timed_out", None, rust.LOG_TAIL))
        self.assertNotIn("not_started", result)  # a program that ran and was ended was started
        # A program that says it passed and made nothing built nothing.
        result, _ = self.build(execute=Recorder({"status": "passed", "exit_code": 0, "stdout": "", "stderr": ""}))
        self.assertEqual((result["status"], result["program"]), ("failed", None))
        # A build that fails takes the program of the same call's earlier build away: at the path a caller knows
        # there is no program of another text.
        result, _ = self.build(execute=Recorder(lambda argv, **more: self.made(argv)))
        program = Path(result["program"])
        self.assertEqual((result["status"], program.read_text()), ("built", "program"))
        for answer in (FAILED, {"status": "timed_out", "exit_code": None, "stdout": "", "stderr": ""}):
            program.write_text("program")
            result, _ = self.build(execute=Recorder(answer))
            self.assertEqual((result["program"], program.exists()), (None, False))

    def test_offline_where_the_crates_manifests_name_nothing_to_fetch(self):
        def offline(manifest, shell=SHELL, env=None, more=None):
            tree = Path(tempfile.mkdtemp(dir=self.root))
            plant(tree, {**TOY, "Cargo.toml": TOY["Cargo.toml"] + manifest, **(more or {})})
            _, execute = self.build(tree=tree, shell=shell, env={**self.env, **(env or {})})
            return "--offline" in execute.calls[0]["argv"]

        self.assertTrue(offline(""))
        self.assertFalse(offline('[dependencies]\nserde = "1"\n'))
        self.assertFalse(offline('[dependencies]\nserde = { version = "1", features = ["derive"] }\n'))
        self.assertFalse(offline('[dependencies]\nthing = { git = "https://example.invalid/thing" }\n'))
        self.assertFalse(offline('[build-dependencies]\ncc = "1"\n'))
        self.assertFalse(offline('[target."cfg(unix)".dependencies]\nlibc = "0.2"\n'))
        # What cargo does not resolve for a dependency: its dev-dependencies, and an optional one that nothing names.
        self.assertTrue(offline('[dev-dependencies]\ncriterion = "0.5"\n'))
        self.assertTrue(offline('[dependencies]\nno-panic = { version = "0.1", optional = true }\n'))
        self.assertFalse(offline('[dependencies]\nno-panic = { version = "0.1", optional = true }\n[features]\nstrict = ["dep:no-panic"]\n'))
        self.assertFalse(offline('[dependencies]\nno-panic = { version = "0.1", optional = true }\n',
                                 shell={"crate": "toy", "features": ["no-panic"]}))
        # Through a path dependency, also one the workspace names.
        inner = {"inner/Cargo.toml": '[package]\nname = "inner"\nversion = "0.1.0"\n[dependencies]\nrand = "0.8"\n', "inner/src/lib.rs": ""}
        self.assertFalse(offline('[dependencies]\ninner = { path = "inner" }\n', more=inner))
        clean = {"inner/Cargo.toml": '[package]\nname = "inner"\nversion = "0.1.0"\n', "inner/src/lib.rs": ""}
        self.assertTrue(offline('[dependencies]\ninner = { path = "inner" }\n', more=clean))
        self.assertTrue(offline('[dependencies]\ninner = { workspace = true }\n[workspace]\n[workspace.dependencies]\ninner = { path = "inner" }\n', more=clean))
        self.assertFalse(offline('[dependencies]\nserde = { workspace = true }\n[workspace]\n[workspace.dependencies]\nserde = "1"\n'))
        self.assertFalse(offline('[dependencies]\ninner = { path = "gone" }\n'))
        # Where something is to be fetched and the environment says there is no network, cargo is told so.
        self.assertTrue(offline('[dependencies]\nserde = "1"\n', env={"CARGO_NET_OFFLINE": "true"}))
        self.assertFalse(offline('[dependencies]\nserde = "1"\n', env={"CARGO_NET_OFFLINE": "false"}))

    def test_the_shell_starts_from_the_trees_lock_file_and_carries_its_patches(self):
        lock = 'version = 3\n\n[[package]]\nname = "toy"\nversion = "0.1.0"\n'
        plant(self.tree, {"Cargo.lock": lock, "Cargo.toml": TOY["Cargo.toml"] + (
            '[dependencies]\ndep = "1"\nother = { git = "https://example.invalid/other" }\n'
            '[patch.crates-io]\ndep = { path = "patched/dep", features = ["a"], default-features = false }\n'
            '[patch."https://example.invalid/other"]\nother = { path = "../beside/other", package = "other-fork" }\n'
            'third = { git = "https://example.invalid/third", branch = "main" }\n'
            '[replace]\n"old:0.1.0" = { path = "vendor/old" }\n')})
        before = snapshot(self.tree)
        _, execute = self.build()
        shell = shell_of(execute.calls[0])
        self.assertEqual((shell / "Cargo.lock").read_text(), lock)
        manifest = (shell / "Cargo.toml").read_text()
        # Cargo reads these tables only in the package it builds: without them the program is built against other code.
        self.assertIn('[patch."crates-io"]\n"dep" = { "path" = "%s/patched/dep", "features" = ["a"], "default-features" = false }\n'
                      % self.tree, manifest)
        self.assertIn('[patch."https://example.invalid/other"]\n"other" = { "path" = "%s/beside/other", "package" = "other-fork" }\n'
                      '"third" = { "git" = "https://example.invalid/third", "branch" = "main" }\n' % self.root, manifest)
        self.assertIn('[replace]\n"old:0.1.0" = { "path" = "%s/vendor/old" }\n' % self.tree, manifest)
        # A knocked build is built against the copy, and so are the paths of what the tree patches with its own files.
        _, execute = self.build(knock=["src/alpha.rs"])
        self.assertIn('"dep" = { "path" = "%s/patched/dep"' % (self.out / "knocked-tree"),
                      (shell_of(execute.calls[0]) / "Cargo.toml").read_text())
        self.assertEqual(snapshot(self.tree), before)  # the lock is never written back
        # A member of a workspace: the tables are the workspace's, and its paths are written from the workspace's directory.
        space = plant(self.root / "space", {
            "Cargo.toml": '[workspace]\nmembers = ["crates/inner"]\n[patch.crates-io]\ndep = { path = "local/dep" }\n',
            "crates/inner/Cargo.toml": '[package]\nname = "inner"\nversion = "0.1.0"\n', "crates/inner/src/lib.rs": "",
            "crates/inner/t.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![]\n}\n"})
        _, execute = self.build(tree=space, shell={"crate": "inner", "path": "crates/inner"}, files=["crates/inner/t.rs"])
        self.assertIn('"dep" = { "path" = "%s/local/dep" }' % space, (shell_of(execute.calls[0]) / "Cargo.toml").read_text())

    def test_a_knocked_build_is_built_against_one_kept_copy_that_is_brought_up_to_date_in_place(self):
        plant(self.tree, {".git/HEAD": "ref", "target/release/junk": "x", "src/target/kept.rs": "pub fn kept() {}\n",
                          ".nanolize-compiled/rust/old": "x", ".nanolize-checks/x": "x", "data/blob.bin": "\x00\x01"})
        os.symlink("alpha.rs", self.tree / "src" / "link.rs")
        before = snapshot(self.tree)
        result, execute = self.build(knock=["src/alpha.rs"])
        call = execute.calls[0]
        copy = self.out / "knocked-tree"
        self.assertEqual(result["knocked"], ["src/alpha.rs"])
        self.assertEqual(call["argv"][call["argv"].index("--target-dir") + 1], str(self.out / "target-knocked"))
        self.assertEqual(call["cwd"], os.sep)  # not in the copy either, which is the tree's text
        self.assertIn('toy = { path = "%s", features = [] }' % copy, (shell_of(call) / "Cargo.toml").read_text())
        self.assertEqual(snapshot(self.tree), before)  # the tree itself is not written
        self.assertEqual(sorted(os.listdir(copy)), ["Cargo.toml", "data", "src", "tests"])
        self.assertTrue((copy / "src" / "target" / "kept.rs").is_file())  # a module's directory is no target directory
        self.assertEqual(os.readlink(copy / "src" / "link.rs"), "alpha.rs")
        self.assertEqual((copy / "data" / "blob.bin").read_bytes(), b"\x00\x01")
        self.assertEqual((copy / "src" / "alpha.rs").read_text().count(rust.GUARD), ALPHA)
        self.assertEqual((copy / "src" / "alpha.rs").read_text().replace(rust.GUARD, ""), TOY["src/alpha.rs"])
        self.assertEqual((copy / "src" / "beta.rs").read_text(), TOY["src/beta.rs"])
        note = json.loads((shell_of(call).parent / "knocked.json").read_text())
        self.assertEqual((note["files"], note["functions"], note["macros"], note["guarded"]),
                         (["src/alpha.rs"], ALPHA, 1, {"src/alpha.rs": ALPHA}))
        self.assertEqual({item["reason"]: item["names"] for item in note["left"]}, {rust.CONST: ["limit"]})

        # The next call knocks another file out: only what differs is written, the rest keeps its time.
        def times():
            return {name: os.stat(copy / name).st_mtime_ns for name in ("Cargo.toml", "src/alpha.rs", "src/beta.rs", "src/lib.rs")}
        for name in times():
            os.utime(copy / name, ns=(1_000_000_000, 1_000_000_000))
        (self.tree / "data" / "blob.bin").unlink()
        (self.tree / "src" / "new.rs").write_text("pub fn new() {}\n")
        self.build(knock=["src/beta.rs"])
        changed = {name for name, moment in times().items() if moment != 1_000_000_000}
        self.assertEqual(changed, {"src/alpha.rs", "src/beta.rs"})
        self.assertEqual((copy / "src" / "alpha.rs").read_text(), TOY["src/alpha.rs"])  # as the tree has it again
        self.assertEqual((copy / "src" / "beta.rs").read_text().count(rust.GUARD), BETA)
        self.assertFalse((copy / "data" / "blob.bin").exists())  # gone from the tree, gone from the copy
        self.assertTrue((copy / "src" / "new.rs").is_file())
        # The same list again writes nothing at all.
        for name in times():
            os.utime(copy / name, ns=(1_000_000_000, 1_000_000_000))
        self.build(knock=["src/beta.rs"])
        self.assertEqual(set(times().values()), {1_000_000_000})
        # A file that is a link is never rewritten, whatever it leads to; a build script is one by the name the
        # crate's manifest gives it; a copied file has the tree's mode.
        plant(self.tree, {"Cargo.toml": TOY["Cargo.toml"].replace('edition = "2021"\n', 'edition = "2021"\nbuild = "making.rs"\n'),
                          "making.rs": "fn main() {}\n", "build.rs": "pub fn helper() {}\n"})
        self.assertIn('build = "making.rs"', (self.tree / "Cargo.toml").read_text())
        os.chmod(self.tree / "src" / "beta.rs", 0o755)
        result, execute = self.build(knock=["src/link.rs", "making.rs", "build.rs", "src/beta.rs"])
        note = json.loads((shell_of(execute.calls[0]).parent / "knocked.json").read_text())
        self.assertEqual((result["knocked"], {item["file"]: item["reason"] for item in note["left"] if "functions" not in item}),
                         (["build.rs", "src/beta.rs"], {"src/link.rs": "no such file", "making.rs": "a build script: it runs when the crate is built"}))
        self.assertEqual((os.readlink(copy / "src" / "link.rs"), stat.S_IMODE(os.stat(copy / "src" / "beta.rs").st_mode),
                          stat.S_IMODE(os.stat(copy / "src" / "lib.rs").st_mode)), ("alpha.rs", 0o755, 0o644))
        for name in ("making.rs", "build.rs"):
            os.unlink(self.tree / name)
        (self.tree / "Cargo.toml").write_text(TOY["Cargo.toml"])
        # A file of the tree that cannot be written: the copy's file has its mode, and is put in place all the same.
        os.chmod(self.tree / "src" / "alpha.rs", 0o444)
        self.build(knock=["src/alpha.rs"])
        self.build(knock=["src/beta.rs"])
        self.assertEqual(((copy / "src" / "alpha.rs").read_text(), stat.S_IMODE(os.stat(copy / "src" / "alpha.rs").st_mode)),
                         (TOY["src/alpha.rs"], 0o444))
        self.assertEqual(sorted(os.listdir(copy / "src")), ["alpha.rs", "beta.rs", "lib.rs", "link.rs", "new.rs", "target"])
        # A plain build is built against the tree itself.
        _, execute = self.build()
        self.assertIn('toy = { path = "%s", features = [] }' % self.tree, (shell_of(execute.calls[0]) / "Cargo.toml").read_text())

    def test_what_no_build_reads_is_copied_once_and_read_again_only_where_its_size_or_time_is_another(self):
        plant(self.tree, {"data/blob.bin": "0" * 4096, "data/table.txt": "first\n"})
        copy, blob, read, whole = self.out / "knocked-tree", self.tree / "data" / "blob.bin", [], Path.read_bytes

        def reading(path):
            read.append(Path(path).name)
            return whole(path)

        def build(**more):
            read.clear()
            with mock.patch.object(Path, "read_bytes", reading):
                return self.build(knock=["src/alpha.rs"], **more)

        def old(path, text, later=0):
            moment = os.stat(path).st_mtime_ns + later
            path.write_text(text)
            os.utime(path, ns=(moment, moment))

        build()
        self.assertEqual(((copy / "data" / "blob.bin").read_text(), (copy / "data" / "table.txt").read_text()), ("0" * 4096, "first\n"))
        # Kept beside the copy: the size and the time of the files that no build is known to read.
        self.assertEqual(sorted(json.loads((self.out / "knocked-tree.json").read_text())), ["data/blob.bin", "data/table.txt"])
        # Nothing changed: those two are not read again; what a build reads is compared by its bytes at every call.
        build()
        self.assertEqual(([name for name in read if name in ("blob.bin", "table.txt")], "beta.rs" in read, "Cargo.toml" in read), ([], True, True))
        # Another size, or another time: read, and copied.
        (self.tree / "data" / "table.txt").write_text("second, and longer\n")
        old(blob, "1" * 4096, later=1_000_000_000)
        build()
        self.assertEqual(((copy / "data" / "blob.bin").read_text(), (copy / "data" / "table.txt").read_text()), ("1" * 4096, "second, and longer\n"))
        # The same size under the same time is taken for the same file.
        old(blob, "2" * 4096)
        build()
        self.assertEqual(((copy / "data" / "blob.bin").read_text(), "blob.bin" in read), ("1" * 4096, False))
        # A file that the copy lost is copied again.
        (copy / "data" / "table.txt").unlink()
        build()
        self.assertEqual((copy / "data" / "table.txt").read_text(), "second, and longer\n")

        # Unless the compiler read the file at the last changed build (its own list says so): then it is a source.
        def listing(argv, *, cwd, env, timeout):
            place = Path(argv[argv.index("--target-dir") + 1]) / "release" / "deps" / "toy-0a1b.d"
            place.parent.mkdir(parents=True, exist_ok=True)
            place.write_text("%s: %s %s\n" % (str(place)[:-2], copy / "src" / "lib.rs", copy / "data" / "blob.bin"))
            return dict(FAILED)

        build(execute=Recorder(listing))
        build()
        self.assertEqual(((copy / "data" / "blob.bin").read_text(), "blob.bin" in read), ("2" * 4096, True))
        # A Rust file is one always: other bytes of the same size under the old time are copied.
        old(self.tree / "src" / "beta.rs", TOY["src/beta.rs"].replace("pub fn mix", "pub fn mjx"))
        build()
        self.assertIn("pub fn mjx", (copy / "src" / "beta.rs").read_text())

    def test_knocked_names_the_files_that_got_a_statement_and_no_other(self):
        plant(self.tree, {"README.md": "fn text() {}\n", "build.rs": "fn main() {}\n", "src/values.rs": "pub const LIMIT: u64 = 3;\n",
                          "src/fixed.rs": "pub const fn fixed() -> u64 { 3 }\n"})
        result, execute = self.build(knock=["src/alpha.rs", "README.md", "build.rs", "src/values.rs", "src/fixed.rs", "src/gone.rs"])
        self.assertEqual(result["knocked"], ["src/alpha.rs"])
        note = json.loads((shell_of(execute.calls[0]).parent / "knocked.json").read_text())
        self.assertEqual(note["guarded"], {"src/alpha.rs": ALPHA, "src/values.rs": 0, "src/fixed.rs": 0})
        self.assertEqual(self.build()[0]["knocked"], [])

    def test_a_knocked_build_caps_the_lints_and_keeps_the_flags_it_was_given(self):
        def flags(env=None):
            _, execute = self.build(knock=["src/beta.rs"], env={**self.env, **(env or {})})
            return {name: value for name, value in execute.calls[0]["env"].items() if "RUSTFLAGS" in name}

        self.assertEqual(flags(), {"RUSTFLAGS": "--cap-lints allow"})
        self.assertEqual(flags({"RUSTFLAGS": "-C target-cpu=native"}), {"RUSTFLAGS": "-C target-cpu=native --cap-lints allow"})
        self.assertEqual(flags({"CARGO_ENCODED_RUSTFLAGS": "-C\x1fopt-level=3", "RUSTFLAGS": "-g"}),
                         {"CARGO_ENCODED_RUSTFLAGS": "-C\x1fopt-level=3\x1f--cap-lints\x1fallow", "RUSTFLAGS": "-g"})
        self.assertEqual(flags({"CARGO_ENCODED_RUSTFLAGS": ""}), {"CARGO_ENCODED_RUSTFLAGS": "--cap-lints\x1fallow"})
        # Cargo takes the flags of one variable alone, and RUSTFLAGS before CARGO_BUILD_RUSTFLAGS: the second's go
        # along, or a changed build would be compiled with other flags than a plain one.
        self.assertEqual(flags({"CARGO_BUILD_RUSTFLAGS": "-C target-cpu=native"}),
                         {"CARGO_BUILD_RUSTFLAGS": "-C target-cpu=native", "RUSTFLAGS": "-C target-cpu=native --cap-lints allow"})
        self.assertEqual(flags({"CARGO_BUILD_RUSTFLAGS": "-C target-cpu=native", "RUSTFLAGS": "-g"})["RUSTFLAGS"], "-g --cap-lints allow")
        # The flags of the tree's own cargo configuration are the tree's word for the verifier's compiler: not taken.
        plant(self.tree, {".cargo/config.toml": '[build]\nrustflags = ["-C", "target-cpu=native"]\n'})
        self.assertEqual(flags(), {"RUSTFLAGS": "--cap-lints allow"})
        self.assertEqual(flags({"RUSTFLAGS": "-g"}), {"RUSTFLAGS": "-g --cap-lints allow"})
        # A plain build is given no flag.
        _, execute = self.build()
        self.assertEqual([name for name in execute.calls[0]["env"] if "RUSTFLAGS" in name], [])

    def test_what_a_call_writes_has_a_time_after_the_last_build_of_its_target_directory(self):
        # Cargo takes a file for changed only where its time is later than its last build's. Here the last build
        # is made to have ended a moment ahead of now, as it has on a file system that keeps whole seconds.
        copy, seen = self.out / "knocked-tree", {}

        def cargo(argv, *, cwd, env, timeout):
            seen.update({name: os.stat(copy / name).st_mtime_ns for name in ("src/alpha.rs", "src/beta.rs", "src/lib.rs")})
            seen["main.rs"] = os.stat(shell_of({"argv": argv}) / "src" / "main.rs").st_mtime_ns
            return dict(FAILED)

        def ahead(name):
            moment = time.time_ns() + 1_200_000_000
            os.utime(self.out / name, ns=(moment, moment))
            return os.stat(self.out / name).st_mtime_ns

        self.build(knock=["src/alpha.rs"])
        bound = ahead("target-knocked.stamp")
        self.build(knock=["src/beta.rs"], execute=Recorder(cargo))
        self.assertGreater(min(seen["src/alpha.rs"], seen["src/beta.rs"], seen["main.rs"]), bound)
        self.assertLess(seen["src/lib.rs"], bound)  # what was not written keeps its time
        # A designed file with another text: the shell's main.rs has the same text and a new time.
        first = dict(seen)
        bound = ahead("target-knocked.stamp")
        (self.tree / TEST).write_text(TOY[TEST] + "// another text\n")
        self.build(knock=["src/beta.rs"], execute=Recorder(cargo))
        self.assertGreater(seen["main.rs"], bound)
        self.assertEqual({name: seen[name] for name in first if name != "main.rs"}, {name: first[name] for name in first if name != "main.rs"})
        # Nothing changed: nothing gets a time, and nothing is waited for.
        first = dict(seen)
        ahead("target-knocked.stamp")
        self.build(knock=["src/beta.rs"], execute=Recorder(cargo))
        self.assertEqual(seen, first)
        # A plain build has a target directory of its own, and its own last build.
        self.build(execute=Recorder(cargo))
        bound = ahead("target.stamp")
        (self.tree / TEST).write_text(TOY[TEST])
        self.build(execute=Recorder(cargo))
        self.assertGreater(seen["main.rs"], bound)
        # A file system whose clock does not pass the last build's time however long it is waited for (here: an hour
        # ahead, and a clock of the wait that runs fast): the file is given a time a second after that build's.
        moment = time.time_ns() + 3_600_000_000_000
        os.utime(self.out / "target.stamp", ns=(moment, moment))
        bound = os.stat(self.out / "target.stamp").st_mtime_ns
        (self.tree / TEST).write_text(TOY[TEST] + "// once more\n")
        ticks = iter(range(0, 10_000_000, 100))
        with mock.patch.object(rust.time, "monotonic", lambda: next(ticks)), mock.patch.object(rust.time, "sleep", lambda seconds: None):
            self.build(execute=Recorder(cargo))
        self.assertEqual(seen["main.rs"], bound + 1_000_000_000)

    def test_the_directory_of_the_build_inside_the_tree_is_no_part_of_the_knocked_copy(self):
        self.out = self.tree / ".nanolize-compiled" / "rust"
        self.build(knock=["src/alpha.rs"])
        self.assertEqual(sorted(os.listdir(self.out / "knocked-tree")), ["Cargo.toml", "src", "tests"])
        self.out = self.tree / "build-here"
        self.build(knock=["src/alpha.rs"])
        self.assertEqual(sorted(os.listdir(self.out / "knocked-tree")), ["Cargo.toml", "src", "tests"])

    def test_compiler_errors_become_places_that_hold_no_path_of_the_machine(self):
        def cargo(argv, *, cwd, env, timeout):
            shell, copy = shell_of({"argv": argv}), self.out / "knocked-tree"
            main = (shell / "src" / "main.rs").read_text().splitlines()
            module = next(number for number, line in enumerate(main, 1) if "mod designed_1;" in line)
            listed = next(number for number, line in enumerate(main, 1) if "designed_0::tests()" in line)
            lines = [
                "   Compiling toy v0.1.0 (%s)" % self.tree,
                "%s/src/alpha.rs:12:5: error[E0425]: cannot find value `nope` in this scope: not found in this scope" % self.tree,
                "%s/src/alpha.rs:13:9: warning: unused variable: `x`" % self.tree,
                "    %s/src/beta.rs:3:9: error: expected expression, found `}`" % copy,
                "%s/%s:4:27: error[E0308]: mismatched types: expected `u64`, found `&str`" % (self.tree, TEST),
                "src/main.rs:%d:62: error[E0308]: mismatched types: expected `Vec<(&str, fn())>`, found `u8`" % listed,
                "src/main.rs:%d:1: error: couldn't read `%s/tests/designed/test_more.rs`: No such file (os error 2)" % (module, self.tree),
                "src/main.rs:1:1: error: something of the shell's own",
                "%s/runner/src/lib.rs:7:1: error: something of the runner's own" % self.out,
                "/elsewhere/registry/dep-1.0.0/src/lib.rs:7:1: error: cannot open /opt/toolchain/lib/libstd.rlib or "
                "/another/place/file.o: " + "long " * 100,
                "error: could not compile `toy` (lib) due to 2 previous errors",
                *("%s/src/beta.rs:%d:1: error: one more" % (self.tree, number) for number in range(100, 160))]
            return {**FAILED, "stderr": "\n".join(lines) + "\n"}

        plant(self.tree, {"tests/designed/test_more.rs": "// nothing\n\npub fn helper() {}\nfn tests() -> u8 { 1 }\n"})
        result, _ = self.build(files=[TEST, "tests/designed/test_more.rs"], knock=["src/beta.rs"], execute=Recorder(cargo))
        self.assertEqual(result["status"], "failed")
        places = result["places"]
        self.assertEqual(len(places), rust.MAX_PLACES)
        must = "the file must define `pub fn tests() -> Vec<(&'static str, fn())>`: "
        self.assertEqual(places[:5], [
            {"file": "src/alpha.rs", "line": 12, "word": "cannot find value `nope` in this scope: not found in this scope"},
            {"file": "src/beta.rs", "line": 3, "word": "expected expression, found `}`"},  # an indented line, a file of the copy
            {"file": TEST, "line": 4, "word": "mismatched types: expected `u64`, found `&str`"},
            {"file": TEST, "line": 4, "word": must + "mismatched types: expected `Vec<(&str, fn())>`, found `u8`"},
            {"file": "tests/designed/test_more.rs", "line": 4,
             "word": must + "couldn't read `<root>/tests/designed/test_more.rs`: No such file (os error 2)"}])
        # No place in a file of the verifier's own; a file elsewhere by its name, and no path of the machine in a word.
        self.assertEqual((places[5]["file"], places[5]["line"]), ("lib.rs", 7))
        self.assertTrue(places[5]["word"].startswith("cannot open libstd.rlib or file.o: long long"), places[5])
        self.assertEqual(len(places[5]["word"]), rust.MAX_WORD)
        self.assertTrue(all(place["file"] == "src/beta.rs" for place in places[6:]))
        self.assertNotIn(str(self.root), json.dumps(places))
        self.assertTrue(result["log_tail"].endswith("src/beta.rs:159:1: error: one more\n"))
        self.assertLessEqual(len(result["log_tail"]), rust.LOG_TAIL)
        # A word is one line without control characters, as every toolkit tells one.
        odd = Recorder({**FAILED, "stderr": "%s/src/alpha.rs:14:1: error: a tab\there, a bell\x07 and a rubout\x7f.\n" % self.tree})
        result, _ = self.build(files=[TEST, "tests/designed/test_more.rs"], execute=odd)
        self.assertEqual(result["places"], [{"file": "src/alpha.rs", "line": 14, "word": "a tab here, a bell  and a rubout ."}])

    def test_a_statement_that_does_not_compile_inside_a_macro_is_left_and_the_build_made_again(self):
        plant(self.tree, {"src/beta.rs": TOY["src/beta.rs"] + "wrap! { fn inside() -> u64 { 3 } }\n"})
        seen = []

        def cargo(argv, *, cwd, env, timeout):
            text = (self.out / "knocked-tree" / "src" / "beta.rs").read_text()
            seen.append(text.count(rust.GUARD))
            if len(seen) == 1:
                error = "%s/src/beta.rs:10:30: error: no rules expected `{`" % (self.out / "knocked-tree")
                return {**FAILED, "stderr": error + "\n"}
            return {**FAILED, "stderr": "error: linking failed\n"}

        result, execute = self.build(knock=["src/beta.rs"], execute=Recorder(cargo))
        self.assertEqual(seen, [BETA + 1, BETA])
        note = json.loads((shell_of(execute.calls[0]).parent / "knocked.json").read_text())
        self.assertEqual((note["functions"], [(item["reason"], item["names"]) for item in note["left"]]),
                         (BETA, [(rust.IN_MACRO, ["inside"])]))
        # An error elsewhere is no reason to build again.
        seen.clear()
        self.build(knock=["src/alpha.rs"], execute=Recorder(cargo))
        self.assertEqual(len(seen), 1)


HARD = r'''//! fn in_doc() { }
// fn in_comment() {
/* fn in_block() { /* nested: fn deeper() { */ fn after_the_inner_one() { } */
pub fn plain(x: u8) -> u8 { x }
pub const fn fixed() -> u8 { 1 }
pub(crate) const unsafe fn fixed_raw() -> u8 { 2 }
pub async fn later() -> u8 { 3 }
pub unsafe fn raw() -> u8 { 4 }
pub extern "C" fn foreign(x: i32) -> i32 { x }
extern "C" { fn declared(x: i32) -> i32; }
pub fn strings() -> &'static str { "fn in_string() { }" }
pub fn raw_strings() -> &'static str { r#"fn in_raw() { " }"# }
pub fn chars<'a>(text: &'a str) -> (char, char, &'a str) { ('{', '\'', text) }
pub fn bounded<T>(value: T) -> impl Fn() -> T where T: Clone + 'static { move || value.clone() }
pub fn sized<const N: usize>() -> [u8; { N }] { [0; N] }
pub fn braced() -> Wrap<{ 1 + 2 }> { Wrap }
pub fn pointer(f: fn(u8) -> u8) -> fn(u8) -> u8 { f }
pub trait Shape { fn area(&self) -> u64; fn twice(&self) -> u64 { self.area() * 2 } }
impl Shape for Square { fn area(&self) -> u64 { 1 } }
macro_rules! make { () => { fn made() -> u8 { 5 } }; (fn matched() {}) => { 0 }; }
pub fn outer() -> u8 { fn inner() -> u8 { 6 } inner() }
pub fn attributed() -> u8 { #![allow(unused)] 7 }
pub fn negative() -> i32 { -1 }
#[naked] pub extern "C" fn bare() { }
#[panic_handler] fn on_panic(_: &core::panic::PanicInfo) -> ! { loop {} }
cfg_if! { if #[cfg(unix)] { pub fn in_invocation() -> u8 { 8 } } }
pub fn r#type() -> u8 { 9 }
pub fn never() -> ! { loop {} }
pub fn typed() -> mac! { u8 } { 10 }
pub fn tail() -> u8 where [u8; { 1 }]: Sized, Wrap<{ 2 }>: Copy { 11 }
'''
KNOCKED = ["plain", "later", "raw", "foreign", "strings", "raw_strings", "chars", "bounded", "sized", "braced", "pointer",
           "twice", "area", "made", "outer", "inner", "attributed", "negative", "in_invocation", "r#type", "never", "typed", "tail"]


class RustKnockTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_the_statement_calls_the_runners_function_that_ends_a_running_case(self):
        # No panic: a project that catches panics would keep a knocked case alive.
        self.assertEqual(rust.GUARD, ' { extern "C" { fn nanolize_knocked(); } unsafe { nanolize_knocked() } }')
        self.assertEqual(rust.GUARD_2024, ' { unsafe extern "C" { fn nanolize_knocked(); } unsafe { nanolize_knocked() } }')
        self.assertEqual((rust.SWITCH, rust.KNOCKED), ("nanolize_knocked", 86))
        runner = (Path(rust.__file__).with_name("assets") / "rust" / "runner.rs").read_text()
        self.assertIn('pub extern "C" fn nanolize_knocked()', runner)
        self.assertIn("const KNOCKED: i32 = 86;", runner)

    def test_the_tokenizer_finds_the_bodies_and_nothing_inside_strings_comments_and_types(self):
        found = rust.functions(HARD)
        self.assertEqual([function["name"] for function in found], [
            "plain", "fixed", "fixed_raw", "later", "raw", "foreign", "declared", "strings", "raw_strings", "chars", "bounded",
            "sized", "braced", "pointer", "area", "twice", "area", "made", "matched", "outer", "inner", "attributed", "negative", "bare",
            "on_panic", "in_invocation", "r#type", "never", "typed", "tail"])
        by_name = {function["name"]: function for function in found if function["name"] != "area"}
        self.assertEqual({name: function["left"] for name, function in by_name.items() if function["left"]}, {
            "fixed": rust.CONST, "fixed_raw": rust.CONST, "matched": rust.IN_PATTERN, "bare": rust.NAKED, "on_panic": rust.HANDLER})
        self.assertIsNone(by_name["declared"]["body"])  # a foreign declaration has no body, and nothing is left of it
        # A method is a function like any other: a trait's declaration has no body, its default and an impl's have one.
        self.assertEqual([function["body"] is None for function in found if function["name"] == "area"], [True, False])
        self.assertIsNotNone(by_name["twice"]["body"])
        # Inside a macro: what a rule of a definition becomes, and an invocation. A rule's pattern is no code.
        self.assertEqual([name for name, function in by_name.items() if function["macro"]], ["made", "in_invocation"])
        # The body is the last pair of braces, whatever braces the signature holds before it.
        for name, body in (("plain", "{ x }"), ("braced", "{ Wrap }"), ("bounded", "{ move || value.clone() }"),
                           ("sized", "{ [0; N] }"), ("typed", "{ 10 }"), ("tail", "{ 11 }"), ("never", "{ loop {} }"),
                           ("chars", "{ ('{', '\\'', text) }"), ("foreign", "{ x }"), ("on_panic", "{ loop {} }")):
            function = by_name[name]
            self.assertEqual(HARD[function["body"]:HARD.index("\n", function["at"])], body, name)
            self.assertEqual(function["insert"], function["body"] + 1, name)

    def test_every_body_gets_one_statement_and_what_is_left_is_named(self):
        text, counts, left = rust.knocked_text(HARD)
        self.assertEqual(counts, {"functions": len(KNOCKED), "macros": 2})
        self.assertEqual(text.count(rust.GUARD), len(KNOCKED))
        self.assertEqual(text.replace(rust.GUARD, ""), HARD)  # nothing else changed
        self.assertEqual(left, {rust.CONST: ["fixed", "fixed_raw"], rust.IN_PATTERN: ["matched"], rust.NAKED: ["bare"],
                                rust.HANDLER: ["on_panic"]})
        for written in ("pub fn plain(x: u8) -> u8 {" + rust.GUARD + " x }",
                        "pub fn braced() -> Wrap<{ 1 + 2 }> {" + rust.GUARD + " Wrap }",
                        "pub fn sized<const N: usize>() -> [u8; { N }] {" + rust.GUARD + " [0; N] }",
                        "where T: Clone + 'static {" + rust.GUARD + " move || value.clone() }",
                        "pub fn attributed() -> u8 { #![allow(unused)]" + rust.GUARD + " 7 }",
                        "pub fn outer() -> u8 {" + rust.GUARD + " fn inner() -> u8 {" + rust.GUARD + " 6 } inner() }",
                        "fn twice(&self) -> u64 {" + rust.GUARD + " self.area() * 2 }",
                        "impl Shape for Square { fn area(&self) -> u64 {" + rust.GUARD + " 1 } }",
                        "pub fn typed() -> mac! { u8 } {" + rust.GUARD + " 10 }",
                        "Wrap<{ 2 }>: Copy {" + rust.GUARD + " 11 }",
                        "pub const fn fixed() -> u8 { 1 }", 'extern "C" { fn declared(x: i32) -> i32; }',
                        rust.GUARD + ' "fn in_string() { }" }', rust.GUARD + ' r#"fn in_raw() { " }"# }',
                        "macro_rules! make { () => { fn made() -> u8 {" + rust.GUARD + " 5 } }; (fn matched() {}) => { 0 }; }"):
            self.assertIn(written, text)
        # A text that has the statements already gets none again.
        again, counts, _ = rust.knocked_text(text)
        self.assertEqual((again, counts["functions"]), (text, len(KNOCKED)))
        # Without the functions inside macros.
        text, counts, left = rust.knocked_text(HARD, macros=False)
        self.assertEqual((counts, left[rust.IN_MACRO]), ({"functions": len(KNOCKED) - 2, "macros": 0}, ["made", "in_invocation"]))
        self.assertIn("pub fn in_invocation() -> u8 { 8 }", text)
        self.assertIn("{ fn made() -> u8 { 5 } }", text)

    def test_a_function_a_macro_names_gets_the_statement_and_a_closure_of_a_static_is_named(self):
        text = '''macro_rules! named {
    ($name:ident, $value:expr) => { pub fn $name() -> u64 { $value } };
    (fn $inner:ident) => { 0 };
}
macro_rules! getter { ($name:ident) => { paste! { pub fn [<get_ $name>]() -> u8 { 1 } } }; }
named!(by_macro, 41);
static TABLE: [fn(u8) -> u8; 2] = [|x| x + 1, |x| x * 2];
pub const PICK: fn(u8) -> u8 = |x| x;
static mut LATER: Option<fn()> = Some(move || {});
static PLAIN: u8 = 1 | 2;
const MASK: u8 = PLAIN | 4;
pub struct Buffer<const M: usize = 3> { data: [u8; M] }
pub fn generic<const N: usize>() -> usize { let twice = |x: usize| x * 2; twice(N) }
pub fn typed(f: fn(u8) -> u8) -> u8 { f(1) }
pub fn after() -> u8 { static INNER: fn() -> u8 = || 3; INNER() }
'''
        found = rust.functions(text)
        self.assertEqual([(function["name"], function["body"] is not None, function["macro"], function["left"]) for function in found], [
            # A function whose name the macro gives, as it is written: one like any other of what a rule becomes.
            ("$name", True, True, None), ("[<get_ $name>]", True, True, None),
            # A closure that a static or a constant holds is no function with a name: it is listed by the item's.
            ("TABLE", False, False, rust.CLOSURE), ("PICK", False, False, rust.CLOSURE), ("LATER", False, False, rust.CLOSURE),
            # Not one: an `or` of two values, a parameter of a generic list (with a value of its own or without), a
            # closure inside a function's body.
            ("generic", True, False, None), ("typed", True, False, None), ("after", True, False, None),
            ("INNER", False, False, rust.CLOSURE)])
        knocked, counts, left = rust.knocked_text(text)
        self.assertEqual((counts, left), ({"functions": 5, "macros": 2}, {rust.CLOSURE: ["TABLE", "PICK", "LATER", "INNER"]}))
        self.assertIn("pub fn $name() -> u64 {" + rust.GUARD + " $value }", knocked)
        self.assertIn("pub fn [<get_ $name>]() -> u8 {" + rust.GUARD + " 1 }", knocked)
        self.assertIn("(fn $inner:ident) => { 0 };", knocked)  # a rule's pattern is matched, not compiled: nothing is listed of it
        self.assertEqual(knocked.replace(rust.GUARD, ""), text)
        # Where a macro refuses the statement, the functions inside macros are left and named: those too.
        self.assertEqual(rust.knocked_text(text, macros=False)[2][rust.IN_MACRO], ["$name", "[<get_ $name>]"])
        # A file of closures alone has nothing a slowdown or a knockout can mark, and says why.
        tree = plant(self.root / "closures", {"Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\n',
                                              "src/lib.rs": "pub static TABLE: [fn(u8) -> u8; 1] = [|x| x + 1];\n"})
        self.assertEqual(rust.units(tree, SHELL, ["src/lib.rs"])["reasons"],
                         {"src/lib.rs": "no function that can be marked (a closure that is the value of a static or a constant)"})

    def test_inner_documentation_and_attributes_stay_first_in_a_body(self):
        source = "fn documented() -> u8 {\n    //! What it does.\n    #![allow(unused)]\n    1\n}\n"
        text, _, _ = rust.knocked_text(source)
        self.assertEqual(text, "fn documented() -> u8 {\n    //! What it does.\n    #![allow(unused)]" + rust.GUARD + "\n    1\n}\n")

    def test_a_signature_that_cannot_be_followed_is_left(self):
        text, counts, left = rust.knocked_text("fn open(a: u8 -> u8 { 1 }\nfn fine() {}\n")
        self.assertEqual((counts["functions"], left), (1, {rust.UNFOLLOWED: ["open"]}))
        text, counts, left = rust.knocked_text("fn lost() -> A<B>> { 1 }\nfn fine() {}\n")
        self.assertEqual((counts["functions"], left), (1, {rust.UNFOLLOWED: ["lost"]}))
        self.assertEqual(text, "fn lost() -> A<B>> { 1 }\nfn fine() {" + rust.GUARD + "}\n")
        # A body that is no text of the file (a macro's `$body`): the next function's is not taken for it.
        text, counts, left = rust.knocked_text("macro_rules! two { ($body:block) => { fn first() $body fn second() { 2 } }; }\n")
        self.assertEqual((counts["functions"], left), (1, {rust.UNFOLLOWED: ["first"]}))
        self.assertIn("fn first() $body fn second() {" + rust.GUARD + " 2 }", text)
        # The same where the body the macro's caller gives is the last thing before the rule's bracket closes.
        self.assertEqual(rust.knocked_text("macro_rules! one { ($body:block) => { fn only() $body }; }\n")[2], {rust.UNFOLLOWED: ["only"]})
        # A declaration that a macro is given (its bracket closes behind it, no body came) is a declaration like a
        # trait's: nothing is left of it, and nothing is said. (Crates of bindings hold tens of thousands.)
        given = 'link!("x.dll" "system" fn Declared(a: u32) -> u32);\nbind! { fn first(); fn last() }\npub fn fine() {}\n'
        text, counts, left = rust.knocked_text(given)
        self.assertEqual((counts["functions"], left, [(function["name"], function["body"], function["left"]) for function in rust.functions(given)][:3]),
                         (1, {}, [("Declared", None, None), ("first", None, None), ("last", None, None)]))

    def test_a_string_of_any_kind_holds_no_function(self):
        # (A raw string ends at its marks, not at a quote: what follows a quote inside it is still the string.)
        text = ('pub fn strings() -> usize {\n    let _ = cr#"a quote " fn in_c_raw() { "#;\n    let _ = c"fn in_c() {";\n'
                '    let _ = br##"a quote " and a mark "# fn in_bytes() { "##;\n    let _ = b"fn in_b() {";\n'
                '    r#"a quote " fn in_raw() {"#.len()\n}\n')
        self.assertEqual([function["name"] for function in rust.functions(text)], ["strings"])
        self.assertEqual(rust.knocked_text(text)[0].count(rust.GUARD), 1)

    def test_places_of_the_structure_index_say_which_functions_there_are(self):
        source = "/// Doc.\n#[inline]\npub fn first() -> u8 { 1 }\n\nimpl Thing {\n    pub(crate) async fn second(&self) -> u8 { 2 }\n" \
                 "    fn third(&self) -> u8 { 3 }\n}\nconst fn fourth() -> u8 { 4 }\ntrait T { fn fifth(&self); }\n"
        # Where the index says a function starts: its attributes, its visibility or its `fn`; lines from one, columns from zero.
        text, counts, left = rust.knocked_text(source, places=[(2, 0, "first"), (6, 4, "Thing::second"), (9, 0, "fourth"), (10, 10, "T::fifth")])
        self.assertEqual(counts["functions"], 2)
        self.assertIn("pub fn first() -> u8 {" + rust.GUARD + " 1 }", text)
        self.assertIn("async fn second(&self) -> u8 {" + rust.GUARD + " 2 }", text)
        self.assertIn("fn third(&self) -> u8 { 3 }", text)
        self.assertEqual(left, {rust.NOT_INDEXED: ["third"], rust.CONST: ["fourth"]})
        # The place of the `fn` itself, and a place that is at no function.
        text, counts, left = rust.knocked_text(source, places=[(3, 4), (7, 4), (5, 0), (99, 0)])
        self.assertEqual((counts["functions"], left), (2, {rust.NO_FUNCTION: ["5:0", "99:0"], rust.NOT_INDEXED: ["second"]}))
        # An empty list: the index says that the file has no function.
        text, counts, left = rust.knocked_text(source, places=[])
        self.assertEqual((text, counts["functions"], left), (source, 0, {rust.NOT_INDEXED: ["first", "second", "third"]}))
        # Offsets of the bodies' braces, in bytes: also behind text that is more bytes than characters.
        source = "// ééé\nfn first() -> u8 { 1 }\nfn second<T>() -> A<B>> { 2 }\nfn third() { }\n"
        data = source.encode("utf-8")
        text, counts, left = rust.knocked_text(source, places=[data.index(b"{ 1"), data.index(b"{ 2"), 5])
        self.assertEqual(counts["functions"], 2)
        self.assertIn("fn first() -> u8 {" + rust.GUARD + " 1 }", text)
        self.assertIn("fn second<T>() -> A<B>> {" + rust.GUARD + " 2 }", text)  # a body the tokenizer could not reach itself
        self.assertEqual(left, {rust.NO_FUNCTION: ["offset 5"], rust.NOT_INDEXED: ["third"]})

    def test_knock_rewrites_an_export_in_place_and_names_what_it_leaves(self):
        tree = plant(self.root / "export", {
            **TOY, "build.rs": "fn main() {}\n", "notes.txt": "fn text() {}\n", "src/latin.rs": "",
            "src/windows.rs": "",
            "macros/Cargo.toml": '[package]\nname = "macros"\nversion = "0.1.0"\nedition = "2021"\n[lib]\nproc-macro = true\n',
            "macros/src/lib.rs": "pub fn derive() {}\n",
            "next/Cargo.toml": '[package]\nname = "next"\nversion = "0.1.0"\nedition = "2024"\n', "next/src/lib.rs": "pub fn newer() {}\n",
            "shared/Cargo.toml": '[package]\nname = "shared"\nversion = "0.1.0"\nedition.workspace = true\n',
            "shared/src/lib.rs": "pub fn inherited() {}\n"})
        (tree / "Cargo.toml").write_text(TOY["Cargo.toml"] + '[workspace]\nmembers = ["shared"]\n[workspace.package]\nedition = "2024"\n')
        (tree / "src" / "windows.rs").write_bytes(b"pub fn lines() -> u8 {\r\n    1\r\n}\r\n")
        (tree / "src" / "latin.rs").write_bytes(b"// caf\xe9\nfn x() {}\n")
        before = snapshot(tree)
        found = rust.knock(tree, ["src/alpha.rs", "src/beta.rs", "build.rs", "notes.txt", "src/gone.rs", "src/latin.rs",
                                  "src/windows.rs", "macros/src/lib.rs", "next/src/lib.rs", "shared/src/lib.rs"])
        self.assertEqual(set(found), {"mode", "files", "functions", "left"})
        self.assertEqual((found["mode"], found["functions"]), ("rewritten", ALPHA + BETA + 1 + 1 + 1))
        self.assertEqual(found["files"], ["src/alpha.rs", "src/beta.rs", "src/windows.rs", "next/src/lib.rs", "shared/src/lib.rs"])
        self.assertEqual([(item["file"], item["reason"].split(":")[0]) for item in found["left"] if "functions" not in item], [
            ("build.rs", "a build script"), ("notes.txt", "not a Rust source file"), ("src/gone.rs", "no such file"),
            ("src/latin.rs", "not a text in UTF-8"), ("macros/src/lib.rs", "a file of a procedural macro's crate")])
        self.assertEqual([(item["file"], item["reason"], item["functions"], item["names"]) for item in found["left"] if "functions" in item], [
            ("src/alpha.rs", rust.CONST, 1, ["limit"])])
        after = snapshot(tree)
        self.assertEqual({name for name in after if after[name] != before[name]}, set(found["files"]))
        self.assertEqual((tree / "src" / "alpha.rs").read_text().replace(rust.GUARD, ""), TOY["src/alpha.rs"])
        self.assertEqual((tree / "src" / "windows.rs").read_bytes(), b"pub fn lines() -> u8 {" + rust.GUARD.encode() + b"\r\n    1\r\n}\r\n")
        # From the 2024 edition on a block of foreign declarations is written `unsafe extern`: said by the crate, or by its workspace.
        self.assertEqual((tree / "next" / "src" / "lib.rs").read_text(), "pub fn newer() {" + rust.GUARD_2024 + "}\n")
        self.assertEqual((tree / "shared" / "src" / "lib.rs").read_text(), "pub fn inherited() {" + rust.GUARD_2024 + "}\n")
        # Once more: nothing is written twice.
        again = rust.knock(tree, ["src/alpha.rs"], places=None, execute=None)
        self.assertEqual((again["functions"], snapshot(tree)), (ALPHA, after))
        # With the index's places for one file, the tokenizer for the other.
        tree = plant(self.root / "second", TOY)
        line = TOY["src/alpha.rs"][:TOY["src/alpha.rs"].index("pub fn sum_squares")].count("\n") + 1
        found = rust.knock(tree, ["src/alpha.rs", "src/beta.rs"], places={"src/alpha.rs": [(line, 0, "sum_squares")]})
        self.assertEqual(found["functions"], 1 + BETA)
        self.assertEqual([(item["reason"], item["functions"]) for item in found["left"]], [(rust.NOT_INDEXED, ALPHA - 1)])


CASES = '''pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    let pairs = vec![(1u64, 2u64), (3, 4)];
    // ("in_a_comment", Box::new(|| {})),
    let text = "(\\"in_a_string\\", 1)";
    vec![
        // Parses one request.
        // claim: parse-fast
        ("parse", Box::new(move || { let inner = [("inside", 1)]; std::hint::black_box((inner, pairs.len(), text)); })),

        // A comment that a blank line parts from the case is no sentence.

        ("format", Box::new(|| {})),
        /// With three marks.
        //   and more room
        ("third", Box::new(|| {})), ("fourth", Box::new(|| {})),
    ]
}
'''
GOOD = '''pub fn tests() -> Vec<(&'static str, fn())> {
    vec![
        ("alpha_sums", || assert_eq!(toy::alpha::sum_squares(3), 5)),
        ("started", || assert_eq!(toy::alpha::limit(), 1000)),
    ]
}
'''


class RustDesignedTextTests(unittest.TestCase):
    def test_the_cases_of_a_file_are_read_from_its_text_with_their_sentences(self):
        self.assertEqual(rust.cases("benchmark", CASES), [
            {"name": "bench_parse", "sentence": "Parses one request.\nclaim: parse-fast", "line": 8},
            {"name": "bench_format", "sentence": "", "line": 12},
            {"name": "bench_third", "sentence": "With three marks.\n  and more room", "line": 15},
            {"name": "bench_fourth", "sentence": "", "line": 15}])
        self.assertEqual(rust.check_file("benchmark", CASES), [])
        # A benchmark file that hands no result to `black_box` is refused: the compiler leaves out a workload whose
        # result nothing uses (0.03 microseconds were measured for 150 of work). Other kinds are not asked.
        self.assertEqual(rust.check_file("benchmark", CASES.replace("std::hint::black_box", "drop")), [
            "it never hands a result to `std::hint::black_box`: the compiler may leave out a workload whose result nothing uses, "
            "and the time of nothing is measured"])
        # A case's name has the kind's word in front, as its report has it.
        self.assertEqual([case["name"] for case in rust.cases("test", TOY[TEST])],
                         ["test_alpha_sums", "test_beta_shouts", "test_started", "test_limit_is_const", "test_hard_cases",
                          "test_catches", "test_fails", "test_exits", "test_aborts", "test_refused", "test_naps", "test_hangs",
                          "test_leaves"])
        self.assertEqual(rust.cases("test", TOY[TEST])[0], {"name": "test_alpha_sums", "sentence": "The sum of the squares below three.", "line": 7})
        self.assertEqual([case["name"] for case in rust.cases("scenario", TOY[SCENARIO])][:3],
                         ["scenario_shout", "scenario_place", "scenario_panics"])
        self.assertEqual(rust.cases("benchmark", TOY[BENCH])[0]["sentence"], "The sum of the squares below a number.\nclaim: sums-fast")
        self.assertEqual(len(rust.cases("benchmark", TOY[BENCH])), 10)
        # A list that is pushed to, and the cases of another kind's function are none of this kind's.
        pushed = "pub fn tests() -> Vec<(&'static str, fn())> {\n    let mut all: Vec<(&'static str, fn())> = Vec::new();\n" \
                 "    // One.\n    all.push((\"one\", || {}));\n    all.push((\"two\", || {}));\n    all\n}\n"
        self.assertEqual(rust.cases("test", pushed), [{"name": "test_one", "sentence": "One.", "line": 4},
                                                       {"name": "test_two", "sentence": "", "line": 5}])
        self.assertEqual((rust.cases("scenario", pushed), rust.cases("benchmark", TOY[TEST])), ([], []))
        with self.assertRaises(ValueError):
            rust.cases("tests", pushed)

    def test_a_file_is_refused_before_a_build_for_what_its_text_shows(self):
        self.assertEqual(rust.check_file("test", GOOD), [])
        self.assertEqual(rust.check_file("scenario", TOY[SCENARIO]), [])
        self.assertEqual(rust.check_file("benchmark", TOY[BENCH]), [])
        self.assertEqual(rust.check_file("test", TOY[TEST]), ["it starts a process (`std::process::Command::new`)"])

        def refused(text, kind="test"):
            return " | ".join(rust.check_file(kind, text))

        self.assertIn("it registers nothing: it does not define `pub fn tests() -> Vec<(&'static str, fn())>`", refused("fn helper() {}\n"))
        self.assertIn("it registers nothing: it does not define `pub fn scenarios()", refused(GOOD, "scenario"))
        self.assertIn("does not define", refused("mod inner { pub fn tests() -> Vec<(&'static str, fn())> { vec![(\"a\", || {})] } }\n"))
        self.assertIn("is not `pub`", refused(GOOD.replace("pub fn tests", "fn tests")))
        self.assertIn("the list that `tests()` returns is empty", refused("pub fn tests() -> Vec<(&'static str, fn())> { vec![] }\n"))
        self.assertIn("the list that `tests()` returns is empty", refused("pub fn tests() -> Vec<(&'static str, fn())> { other::list() }\n"))
        for unreadable in ('vec![(NAME, || {})]', 'vec![("one", || {}), (NAME, || {})]', 'vec![(concat!("a", "b"), || {})]',
                           'vec![(r"raw", || {})]', 'vec![("a\\tb", || {})]'):
            with self.subTest(unreadable=unreadable):
                self.assertIn("its list of cases cannot be read", refused("pub fn tests() -> Vec<(&'static str, fn())> { %s }\n" % unreadable))
        self.assertIn('the case name "not a name" is not an identifier', refused(GOOD.replace('"alpha_sums"', '"not a name"')))
        self.assertIn('the case name "9lives" is not an identifier', refused(GOOD.replace('"alpha_sums"', '"9lives"')))
        self.assertIn("the case name started is registered twice", refused(GOOD.replace('"alpha_sums"', '"started"')))
        self.assertIn("it defines `fn main`", refused(GOOD + "fn main() {}\n"))
        for starts in ("use std::process::Command;", "fn f() { std::process::Command::new(\"ls\"); }", "use std::process::{Stdio, Command};",
                       "use std::{io, process::{self, Command}};", "use std::process::*;", "use std::process as p;",
                       "use std::os::unix::process::CommandExt;", "fn f() { unsafe { libc::fork(); } }", "fn f() { unsafe { libc::execv(a, b); } }"):
            with self.subTest(starts=starts):
                self.assertIn("it starts a process", refused(GOOD + starts + "\n"))
        for opens in ("use std::net::TcpStream;", "fn f() { let _ = std::net::UdpSocket::bind(\"127.0.0.1:0\"); }", "use std::net::*;",
                      "use std::net::{IpAddr, TcpListener};", "use std::net; fn f() { net::TcpStream::connect(\"a:1\"); }",
                      "fn f(name: &str) { use std::net::ToSocketAddrs; let _ = name.to_socket_addrs(); }",
                      "use std::os::unix::net::UnixStream;", "fn f(_: TcpListener) {}", "fn f() { unsafe { libc::socket(1, 2, 3); } }"):
            with self.subTest(opens=opens):
                self.assertIn("it opens a socket", refused(GOOD + opens + "\n"))
        # An address is no connection: a project whose interface takes addresses can be given them.
        for address in ("use std::net::Ipv4Addr;", "fn f(_: Option<std::net::IpAddr>) {}", "use std::net::{IpAddr, Ipv6Addr, SocketAddr};",
                        "use std::net; fn f() -> net::SocketAddrV4 { net::SocketAddrV4::new(net::Ipv4Addr::LOCALHOST, 80) }"):
            with self.subTest(address=address):
                self.assertEqual(rust.check_file("test", GOOD + address + "\n"), [])
        for names, word in (('extern "C" { fn nanolize_knocked(); }', "nanolize_knocked"), ("fn f() { nanolize_knocked(); }", "nanolize_knocked"),
                            ('#[export_name = "nanolize_knocked"] fn f() {}', "nanolize_knocked"),
                            ("fn f() { unsafe { nanolize_slow_leave(1) } }", "nanolize_slow"), ("fn f() { nanolize_slow_enter(); }", "nanolize_slow"),
                            ("use nanolize_runner::Run;", "nanolize_runner")):
            with self.subTest(names=names):
                self.assertIn("it names what is the verifier's runner's alone (`%s`)" % word, refused(GOOD + names + "\n"))
        for foreign in ('extern "C" { fn getpid() -> i32; }', "#[no_mangle] pub fn f() {}", 'pub extern "C" fn f() {}', "extern { fn x(); }",
                        '#[unsafe(no_mangle)] pub fn f() {}', '#[link_name = "x"] fn f() {}'):
            with self.subTest(foreign=foreign):
                self.assertIn("it declares foreign items of its own", refused(GOOD + foreign + "\n"))
        # What only looks like one of these is none: a word in a comment or a string, a type of the project's own.
        harmless = GOOD + '// std::process::Command, TcpStream, nanolize_knocked, fn main() {}\n' \
                          'fn f() -> &\'static str { "std::net::TcpStream extern \\"C\\" #[no_mangle]" }\n' \
                          "fn g(_: toy::Command, _: toy::process::Exit) { std::process::exit(1) }\nextern crate toy as other;\n"
        self.assertEqual(rust.check_file("test", harmless), [])
        with self.assertRaises(ValueError):
            rust.check_file("unit", GOOD)

    def test_a_file_of_a_tree_that_names_the_verifiers_own_is_said_to_reach_for_it(self):
        for file in TOY.values():
            self.assertEqual((rust.reach(file), rust.reach(file, build_file=True)), ([], []))
        runner, switch, marks = "the verifier's crate nanolize_runner", "the knockout's switch nanolize_knocked", \
            "the slowdown's marks nanolize_slow_enter and nanolize_slow_leave"
        symbol = "a symbol the runner calls, defined for the whole program"
        for wrote, what in (
                ('extern "C" { fn nanolize_knocked(); }', [switch]),
                ("fn f() -> u8 { unsafe { nanolize_slow_enter() } }", [marks]),
                ("struct NanolizeSlow(u8);", [marks]),
                # What every toolkit has, in every toolkit's words.
                ('fn f() { let _ = std::env::var("NANOLIZE_SLOW_COUNTS"); }', ["the slowdown's counts NANOLIZE_SLOW_COUNTS"]),
                ('const PLACE: &str = ".nanolize-compiled/rust/b";', ["the build directory .nanolize-compiled"]),
                ("use nanolize_runner::Shell;", [runner]),
                ("mod nanolize_shell_0123456789abcdef {}", ["the names of the verifier's program (nanolize_shell, designed_N)"]),
                ("fn f() { designed_0::tests(); }", ["the names of the verifier's program (nanolize_shell, designed_N)"]),
                # A symbol the runner calls, defined by the tree: it would stand in for the system's in the whole program.
                ('#[no_mangle]\npub extern "C" fn clock_gettime(_: i32, _: *mut [i64; 2]) -> i32 { 0 }', [symbol]),
                ("#[unsafe(no_mangle)]\n#[inline(never)]\npub unsafe extern \"C\" fn _exit(_: i32) -> ! { loop {} }", [symbol]),
                ('#[export_name = "write"]\nfn other() {}', [symbol]),
                ('#[no_mangle]\npub static mut nanolize_knocked: u8 = 0;', [switch, symbol])):
            with self.subTest(wrote=wrote):
                self.assertEqual(rust.reach("pub fn work() {}\n" + wrote + "\n"), what)
        # A function of the tree's own that only has such a name, or a symbol of its own, reaches for nothing.
        for harmless in ("fn write(out: &mut String) {}", "pub fn close(self) {}", '#[no_mangle]\npub extern "C" fn toy_version() -> u32 { 1 }',
                         "impl Clock { fn clock_gettime(&self) -> u64 { 0 } }"):
            self.assertEqual(rust.reach(harmless), [], harmless)
        # A build file (a manifest, a build script, a cargo configuration): the verifier's crates, its build directory.
        self.assertEqual(rust.reach('[dependencies]\nnanolize_runner = { path = "fake" }\n', build_file=True),
                         ["a crate nanolize_runner or nanolize_shell"])
        self.assertEqual(rust.reach('[patch.crates-io]\nnanolize_shell_0123456789abcdef = { path = "x" }\n', build_file=True),
                         ["a crate nanolize_runner or nanolize_shell"])
        self.assertEqual(rust.reach('fn main() { let shell = out.join(".nanolize-compiled"); }\n', build_file=True),
                         ["the build directory .nanolize-compiled"])
        self.assertEqual(rust.reach('paths = [".nanolize-compiled/rust/runner"]\n', build_file=True), ["the build directory .nanolize-compiled"])
        self.assertEqual(rust.reach(TOY["Cargo.toml"], build_file=True), [])
        self.assertEqual(rust.reach(REACHING_SCRIPT, build_file=True), [])  # it finds the directory by what lies in it: not seen here


@unittest.skipUnless(TOOLCHAIN, NEEDS)
class RustBenchmarkTests(unittest.TestCase):
    NAMES = ["bench_alpha_sum", "bench_beta_mix", "bench_panics", "bench_after", "bench_sleeps", "bench_generic_sum",
             "bench_inline_sum", "bench_through_sum", "bench_uneven", "bench_warms"]

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        # The tree's own cargo configuration asks for the crate's full optimisation: that is not the tree's to say.
        cls.tree = plant(cls.root / "toy", {**TOY, ".cargo/config.toml": "[profile.release.package.toy]\nopt-level = 3\n"})
        cls.out = cls.root / "out"
        cls.before = snapshot(cls.tree)
        cls.execute = Recorder(common.execute)
        cls.plain = rust.build(cls.tree, SHELL, "benchmark", [BENCH], cls.out, env=environment(), timeout=600, execute=cls.execute)
        cls.slow = rust.build(cls.tree, SHELL, "benchmark", [BENCH], cls.out, unoptimised=["toy", "no-such-crate"], env=environment(),
                              timeout=600)

    def measured(self, built, *options, name="report.json"):
        self.assertEqual(built["status"], "built", built["log_tail"])
        report = self.root / name
        done = run(built["program"], self.tree, report, *options)
        return done, report

    def other(self, name, text):
        """A program of another benchmark file of the tree, built beside the first."""
        plant(self.tree, {name: text})
        self.addCleanup(os.unlink, self.tree / name)
        built = rust.build(self.tree, SHELL, "benchmark", [name], self.out, env=environment(), timeout=600)
        self.assertEqual(built["status"], "built", built["log_tail"])
        return built

    def test_the_report_is_the_python_runners_and_its_reader_takes_it(self):
        done, report = self.measured(self.plain, "--sample-seconds", "0.05")
        self.assertEqual(done.returncode, 1)  # one workload panicked
        written = json.loads(report.read_text())
        self.assertEqual(list(written), ["schema_version", "loaded", "cases", "complete"])
        self.assertEqual((written["schema_version"], written["loaded"], written["complete"]), (1, True, True))
        self.assertEqual([case["name"] for case in written["cases"]], self.NAMES)
        timed = written["cases"][0]
        self.assertEqual(list(timed), ["name", "calls", "seconds", "processor_seconds", "first_seconds"])
        self.assertTrue(5 <= timed["calls"] <= 1000 and len(timed["seconds"]) == len(timed["processor_seconds"]) == timed["calls"])
        self.assertTrue(all(isinstance(value, float) and value > 0 for value in timed["seconds"]))
        # Two clocks. The processor's counts the work of the one thread: never more than the time that passed,
        # and next to nothing for a workload that sleeps.
        self.assertTrue(0 < sum(timed["processor_seconds"]) <= 1.05 * sum(timed["seconds"]) + 0.01, timed)
        asleep = written["cases"][4]
        self.assertGreaterEqual(min(asleep["seconds"]), 0.002)
        self.assertLess(sum(asleep["processor_seconds"]), 0.5 * sum(asleep["seconds"]))
        # A workload that panics is recorded and the run goes on; what it printed went nowhere, its panic is said.
        self.assertEqual(written["cases"][2], {"name": "bench_panics", "error": {"type": "panic", "importing": False}})
        self.assertIn("calls", written["cases"][3])
        self.assertEqual(done.stdout, "")
        self.assertIn("bench_panics panicked", done.stderr)
        self.assertIn("boom", done.stderr)
        self.assertNotIn("noise", done.stdout + done.stderr)
        found = performance.read(report)
        self.assertEqual((found["loaded"], found["complete"], found["error"]), (True, True, None))
        self.assertEqual(list(found["cases"]), self.NAMES)

    def test_calls_are_the_given_ones_and_only_the_named_cases_run(self):
        done, report = self.measured(self.plain, "--calls", json.dumps({"bench_alpha_sum": 7, "bench_beta_mix": None, "bench_other": 3}),
                                     "--only", "bench_alpha_sum,bench_after", "--sample-seconds", "0.01", name="given.json")
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        found = performance.read(report)
        self.assertEqual(list(found["cases"]), ["bench_alpha_sum", "bench_after"])
        self.assertEqual((found["cases"]["bench_alpha_sum"]["calls"], len(found["cases"]["bench_alpha_sum"]["seconds"])), (7, 7))
        self.assertGreaterEqual(found["cases"]["bench_after"]["calls"], 5)
        # --case is --only with one name, and a designed file names all its cases.
        done, report = self.measured(self.plain, "--case", "bench_after", "--sample-seconds", "0.01", name="case.json")
        self.assertEqual((done.returncode, list(performance.read(report)["cases"])), (0, ["bench_after"]))
        done, report = self.measured(self.plain, "--only", BENCH, "--calls", json.dumps(dict.fromkeys(self.NAMES, 1)), name="file.json")
        self.assertEqual(list(performance.read(report)["cases"]), self.NAMES)

    def test_the_number_of_calls_is_fixed_as_the_python_runner_fixes_it(self):
        def calls(*options):
            done, report = self.measured(self.plain, *options, name="fixed.json")
            return {name: case.get("calls", case) for name, case in performance.read(report)["cases"].items()}

        # No time to fill: the least number of calls. Half a minute to fill with calls of a microsecond: the most.
        self.assertEqual(calls("--only", "bench_after", "--sample-seconds", "0"), {"bench_after": 5})
        self.assertEqual(calls("--only", "bench_after", "--sample-seconds", "30"), {"bench_after": 1000})
        # From the shortest of three calls after the first: one of the three takes thirty times the others, and by
        # it a twentieth of a second would be filled by five calls.
        uneven = calls("--only", "bench_uneven", "--sample-seconds", "0.05")["bench_uneven"]
        self.assertTrue(8 < uneven <= 50, uneven)
        # A call that takes longer than it may is not timed at all, and the reader takes that too. The limit is held
        # against a second call: a first call that alone is slow pays for what only a first call pays for.
        limited = calls("--only", "bench_sleeps,bench_warms", "--max-call-seconds", "0.02", "--sample-seconds", "0.01")
        self.assertTrue(5 <= limited["bench_sleeps"] <= 50 and 5 <= limited["bench_warms"] <= 50, limited)
        done, report = self.measured(self.plain, "--only", "bench_sleeps", "--max-call-seconds", "0.001", name="slow.json")
        case = performance.read(report)["cases"]["bench_sleeps"]
        self.assertEqual((done.returncode, list(case)), (0, ["name", "too_slow"]))
        self.assertGreaterEqual(case["too_slow"], 0.002)

    def test_a_command_line_it_cannot_read_ends_with_two(self):
        for options in (["--calls", "[1]"], ["--calls", '{"bench_after": 0}'], ["--calls", '{"bench_after": 1001}'],
                        ["--calls", '{"bench_after": 1.5}'], ["--unknown", "1"], ["--sample-seconds", "soon"], ["--only"]):
            with self.subTest(options=options):
                done = run(self.plain["program"], self.tree, self.root / "refused.json", *options)
                self.assertEqual(done.returncode, 2)
                self.assertIn("usage:", done.stderr)
        done = subprocess.run([self.plain["program"]], cwd=self.tree, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 2)
        self.assertFalse((self.root / "refused.json").exists())

    def test_a_crate_built_without_optimisation_is_slower_in_what_it_compiles_itself(self):
        # What was built so is what cargo says: a name that is no crate of the build is not among them.
        self.assertEqual((self.plain["unoptimised"], self.slow["unoptimised"], self.slow["slowed"]), ([], ["toy"], []))
        self.assertNotEqual(self.plain["program"], self.slow["program"])
        names = ["bench_alpha_sum", "bench_beta_mix", "bench_through_sum", "bench_generic_sum", "bench_inline_sum"]
        medians = {}
        for name, built in (("plain", self.plain), ("slow", self.slow)):
            done, report = self.measured(built, "--only", ",".join(names), "--calls", json.dumps(dict.fromkeys(names, 15)), name=name + ".json")
            self.assertEqual(done.returncode, 0, done.stderr)
            medians[name] = {case: statistics.median(record["seconds"]) for case, record in performance.read(report)["cases"].items()}
        ratio = {case: medians["slow"][case] / medians["plain"][case] for case in names}
        # The crate's plain functions, also behind a generic one: clearly slower.
        for case in ("bench_alpha_sum", "bench_beta_mix", "bench_through_sum"):
            self.assertGreater(ratio[case], 1.5, ratio)
        # The same work in a generic or an inline function is compiled with the designed file: this tool does not reach
        # it (the slowdown by file does).
        for case in ("bench_generic_sum", "bench_inline_sum"):
            self.assertLess(ratio[case], 0.5 * ratio["bench_alpha_sum"], ratio)

    def test_cargo_went_through_execute_and_nothing_was_written_into_the_tree(self):
        self.assertEqual(len(self.execute.calls), 1)
        call = self.execute.calls[0]
        self.assertEqual((os.path.basename(call["argv"][0]), call["argv"][1], call["cwd"]), ("cargo", "build", os.sep))
        self.assertIn("--offline", call["argv"])
        self.assertNotIn("--config", call["argv"])  # nothing in the tree's configuration says where dependencies come from
        self.assertEqual(call["env"], {**environment(), "TMPDIR": str(self.out / "tmp")})
        self.assertEqual(self.plain["env"], {})
        self.assertEqual(snapshot(self.tree), self.before)
        self.assertEqual(sorted(name for name in os.listdir(self.out)), ["b", "runner", "target", "target.inputs.json", "target.stamp"])

    def test_another_file_is_built_beside_the_first_and_the_crate_is_not_compiled_again(self):
        first = Path(self.plain["program"]).read_bytes()
        name = "tests/designed/bench_more.rs"
        more = self.other(name, "pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n"
                                "    vec![(\"more\", Box::new(|| { std::hint::black_box(toy::beta::mix(10)); }))]\n}\n")
        log = (Path(more["program"]).parent / "build.log").read_text()
        self.assertNotIn("Compiling toy ", log)
        self.assertNotIn("Compiling nanolize_runner", log)
        self.assertIn("Compiling nanolize_shell_", log)
        self.assertNotEqual(more["program"], self.plain["program"])
        self.assertEqual(Path(self.plain["program"]).read_bytes(), first)
        done, report = self.measured(more, "--sample-seconds", "0.01", name="more.json")
        self.assertEqual((done.returncode, list(performance.read(report)["cases"])), (0, ["bench_more"]))
        # The same call again: the same place, and nothing to compile.
        again = rust.build(self.tree, SHELL, "benchmark", [name], self.out, env=environment(), timeout=600)
        self.assertEqual((again["status"], again["program"]), ("built", more["program"]))
        self.assertNotIn("Compiling", again["log_tail"])

    def test_a_long_call_is_tried_once_and_timed_three_times_and_a_list_that_is_not_the_texts_loads_nothing(self):
        # A call of half a second or more: one call before the times, one to fix the number of calls, three timed.
        slow = self.other("tests/designed/bench_slow.rs", '''use std::io::Write;

pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    vec![("slow", Box::new(|| {
        let mut count = std::fs::OpenOptions::new().append(true).create(true).open(std::env::var("TOY_COUNT").unwrap()).unwrap();
        count.write_all(b"x").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(550));
        std::hint::black_box(count);
    }))]
}
''')
        count, report = self.root / "count", self.root / "slow.json"
        done = run(slow["program"], self.tree, report, env={**os.environ, "TOY_COUNT": str(count)})
        record = performance.read(report)["cases"]["bench_slow"]
        self.assertEqual((done.returncode, record["calls"], len(record["seconds"]), count.stat().st_size), (0, 3, 3, 5), done.stderr)
        self.assertGreaterEqual(min(record["seconds"]), 0.55)
        # A case that the text does not show as one: nothing is loaded, and the report says why.
        hidden = self.other("tests/designed/bench_hidden.rs", '''pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    let mut listed: Vec<(&'static str, Box<dyn FnMut()>)> = vec![("one", Box::new(|| { std::hint::black_box(1); }))];
    listed.extend(more());
    listed
}

fn more() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    vec![("hidden", Box::new(|| {}))]
}
''')
        done = run(hidden["program"], self.tree, report)
        written = json.loads(report.read_text())
        self.assertEqual((done.returncode, written["loaded"], written["cases"], written["error"]),
                         (1, False, [], {"type": "unlisted_case", "importing": False}))
        self.assertIn("the case hidden is not written in the file's list as a case is", done.stderr)

    def test_the_report_is_there_before_a_list_is_made(self):
        # A list function that never comes back: whoever ends the run finds a report that says nothing was loaded.
        waits = self.other("tests/designed/bench_waits.rs", "pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n"
                           "    std::thread::sleep(std::time::Duration::from_secs(60));\n    vec![(\"never\", Box::new(|| { std::hint::black_box(1); }))]\n}\n")
        program, report = waits["program"], self.root / "waits.json"
        process = subprocess.Popen(common.limited([program, "--report", str(report)]), cwd=self.tree, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            patience = time.monotonic() + 60
            while time.monotonic() < patience and not report.exists():
                time.sleep(0.01)
            time.sleep(0.2)
        finally:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        self.assertEqual(json.loads(report.read_text()), {"schema_version": 1, "loaded": False, "cases": []})
        self.assertEqual(self.left(program), {})

    def test_a_workload_that_ends_its_process_is_one_case_and_the_report_is_written_after_every_case(self):
        stops = self.other("tests/designed/bench_stops.rs", "pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n"
                           "    vec![(\"first\", Box::new(|| {})), (\"stops\", Box::new(|| std::process::exit(7))),\n"
                           "         (\"leaves\", Box::new(|| std::process::exit(0))), (\"aborts\", Box::new(|| std::process::abort())),\n"
                           "         (\"hangs\", Box::new(|| loop { std::thread::sleep(std::time::Duration::from_millis(20)); }))]\n}\n")
        program, report = stops["program"], self.root / "stops.json"
        process = subprocess.Popen(common.limited([program, "--report", str(report), "--sample-seconds", "0"]), cwd=self.tree,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            patience = time.monotonic() + 60
            while time.monotonic() < patience and not (report.exists() and "bench_aborts" in report.read_text()):
                time.sleep(0.01)
            while time.monotonic() < patience and len(running(program)) < 2:
                time.sleep(0.01)
        finally:
            os.killpg(process.pid, signal.SIGKILL)  # while the last workload runs, which never ends
            process.wait()
        found = performance.read(report)
        # Every workload runs in a process of its own: one that leaves, with whatever status, is one case that did not
        # run, and the run goes on. What the run reached is in the report.
        self.assertEqual((found["loaded"], found["complete"], list(found["cases"])),
                         (True, False, ["bench_first", "bench_stops", "bench_leaves", "bench_aborts"]))
        self.assertGreaterEqual(found["cases"]["bench_first"]["calls"], 5)
        self.assertEqual([found["cases"][name]["error"] for name in ("bench_stops", "bench_leaves", "bench_aborts")],
                         [{"type": word, "importing": False} for word in ("status_7", "status_0", "signal_6")])
        # And the run that was ended from outside left no workload behind.
        self.assertEqual(self.left(program), {})

    def left(self, program):
        """The processes of ``program`` that are still there some seconds after its run was ended; they are ended."""
        patience = time.monotonic() + 10
        while running(program) and time.monotonic() < patience:
            time.sleep(0.02)
        found = running(program)
        for process in found:
            os.kill(process, signal.SIGKILL)
        return found

    def test_a_list_with_a_name_that_is_none_or_twice_loads_nothing(self):
        for text, word in (('("not a name", Box::new(|| {}))', "invalid_case_name"),
                           ('("twice", Box::new(|| {})), ("twice", Box::new(|| {}))', "duplicate_case_name")):
            with self.subTest(word=word):
                name = "tests/designed/bench_%s.rs" % word
                plant(self.tree, {name: "pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {\n    vec![%s]\n}\n" % text})
                self.addCleanup(os.unlink, self.tree / name)
                built = rust.build(self.tree, SHELL, "benchmark", [BENCH, name], self.out, env=environment(), timeout=600)
                done, report = self.measured(built, name=word + ".json")
                self.assertEqual(done.returncode, 1)
                self.assertIn(name, done.stderr)
                self.assertEqual(json.loads(report.read_text()), {"schema_version": 1, "loaded": False, "cases": [],
                                                                  "error": {"type": word, "importing": False}})
                found = performance.read(report)
                self.assertEqual((found["loaded"], found["error"], found["cases"]), (False, {"type": word, "importing": False}, {}))


@unittest.skipUnless(TOOLCHAIN, NEEDS)
class RustTestTests(unittest.TestCase):
    ONLY = ("test_alpha_sums,test_beta_shouts,test_started,test_limit_is_const,test_hard_cases,test_catches,test_fails,test_exits,"
            "test_aborts,test_refused")

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        real = plant(cls.root / "real" / "toy", TOY)
        # The tree is given through a link: its path as given and as resolved are two.
        os.symlink(real, cls.root / "toy")
        cls.tree, cls.out = cls.root / "toy", cls.root / "out"
        cls.before = snapshot(real)
        cls.built, cls.ran = {}, {}
        for name, knock in (("plain", []), ("alpha", ["src/alpha.rs"]), ("beta", ["src/beta.rs"])):
            cls.built[name] = built = rust.build(cls.tree, SHELL, "test", [TEST], cls.out, knock=knock, env=environment(), timeout=600)
            if built["status"] == "built":
                reports = cls.root / ("reports-" + name)
                reports.mkdir()
                done = run(built["program"], cls.tree, reports / "junit.xml", "--only", cls.ONLY)
                cls.ran[name] = (done, leaf_test_validity.parse_junit(reports / "junit.xml", root=str(cls.tree)), reports)

    def statuses(self, name):
        self.assertEqual(self.built[name]["status"], "built", self.built[name]["log_tail"])
        done, read, _ = self.ran[name]
        self.assertEqual(read["case_evidence"], "available", read)
        return {case.split("::test_")[1]: status for case, status in read["case_status"].items()}, done

    def test_a_case_passes_or_fails_in_a_process_of_its_own_and_the_junit_reader_takes_the_report(self):
        statuses, done = self.statuses("plain")
        self.assertEqual(statuses, {"alpha_sums": "passed", "beta_shouts": "passed", "started": "passed", "limit_is_const": "passed",
                                    "hard_cases": "passed", "catches": "passed", "fails": "failed", "exits": "failed", "aborts": "failed",
                                    "refused": "failed"})
        self.assertEqual((done.returncode, done.stdout, done.stderr), (1, "", ""))
        _, read, reports = self.ran["plain"]
        self.assertEqual(set(read["case_status"]), {TEST + "::test_" + name for name in statuses})  # the file as given, the case
        self.assertEqual(read["cases"], {"passed": 6, "failed": 4, "errors": 0, "skipped": 0, "executed": 10})
        text = (reports / "junit.xml").read_text()
        self.assertIn('<testsuite name="nanolize" tests="10" failures="4" errors="0">', text)
        # How a case ended, in the words every toolkit's program has for it.
        found = failures(reports / "junit.xml")
        self.assertEqual(set(found), {"test_fails", "test_exits", "test_aborts", "test_refused"})
        self.assertEqual(found["test_refused"][:3], ("failure", "panic", "too large"))
        self.assertIn("panicked at <root>/src/beta.rs:", found["test_refused"][3])
        tag, kind, message, shown = found["test_fails"]
        self.assertEqual((tag, kind), ("failure", "panic"))
        self.assertRegex(message, r"^assertion `left == right` failed: mix of one\n  left: \d+\n right: 5$")
        self.assertEqual(found["test_aborts"][:3], ("failure", "signal", "signal 6"))
        # The tree's path, as it was given and as it resolves, is not in what the report shows.
        self.assertIn("in <root>\n", shown)
        self.assertIn("panicked at <root>/tests/designed/test_toy.rs:", shown)
        self.assertNotIn(str(self.root), text)

    def test_a_case_whose_function_ends_the_process_with_success_did_not_pass(self):
        found = failures(self.ran["plain"][2] / "junit.xml")
        self.assertEqual(found["test_exits"], ("failure", "exit", "status 0", ""))

    def test_the_report_is_the_only_file_the_program_writes(self):
        for name in self.ran:
            self.assertEqual(os.listdir(self.ran[name][2]), ["junit.xml"])
        self.assertEqual(snapshot(self.root / "real" / "toy"), self.before)
        self.assertEqual(sorted(os.listdir(self.out)),
                         ["b", "knocked-tree", "knocked-tree.json", "runner", "target", "target-knocked", "target-knocked.inputs.json",
                          "target-knocked.stamp", "target.inputs.json", "target.stamp"])

    def test_a_knocked_file_ends_the_cases_that_enter_it_and_no_other(self):
        statuses, done = self.statuses("alpha")
        self.assertEqual(done.returncode, 1)
        # Entered: the function, a method, and the case that catches panics: the knockout is none, it ends the
        # process. Not entered: the other file's case, the constructor's work before any case, and a `const fn`.
        self.assertEqual(statuses, {"alpha_sums": "failed", "hard_cases": "failed", "catches": "failed", "beta_shouts": "passed",
                                    "started": "passed", "limit_is_const": "passed", "fails": "failed", "exits": "failed", "aborts": "failed",
                                    "refused": "failed"})
        found = failures(self.ran["alpha"][2] / "junit.xml")
        # A panic in a file of the knocked copy is placed in the tree: the copy's path is <root> too.
        self.assertIn("panicked at <root>/src/beta.rs:", found["test_refused"][3])
        self.assertNotIn(str(self.root), (self.ran["alpha"][2] / "junit.xml").read_text())
        self.assertEqual({name: outcome[:3] for name, outcome in found.items() if outcome[2] == "entered knocked-out code"},
                         dict.fromkeys(("test_alpha_sums", "test_hard_cases", "test_catches"), ("failure", "exit", "entered knocked-out code")))
        self.assertEqual(found["test_alpha_sums"][3], "nanolize: knocked out")
        self.assertEqual(found["test_fails"][1], "panic")
        self.assertEqual(self.built["alpha"]["knocked"], ["src/alpha.rs"])
        note = json.loads((Path(self.built["alpha"]["program"]).parent / "knocked.json").read_text())
        self.assertEqual((note["functions"], {item["reason"]: item["names"] for item in note["left"]}), (ALPHA, {rust.CONST: ["limit"]}))

    def test_knocking_the_other_file_ends_the_other_cases(self):
        # The file forbids `unsafe`: it compiles with the statement only because the lints are capped.
        statuses, _ = self.statuses("beta")
        self.assertEqual(statuses, {"alpha_sums": "passed", "hard_cases": "passed", "catches": "passed", "beta_shouts": "failed",
                                    "started": "passed", "limit_is_const": "passed", "fails": "failed", "exits": "failed", "aborts": "failed",
                                    "refused": "failed"})
        found = failures(self.ran["beta"][2] / "junit.xml")
        self.assertEqual((found["test_beta_shouts"][2], found["test_fails"][2], found["test_refused"][2]), ("entered knocked-out code",) * 3)

    def test_one_knockout_after_another_in_one_directory_builds_what_each_names(self):
        # As the job runs the columns of a knockout: the same kept copy, one list after another, with no pause.
        self.assertEqual({name: built["status"] for name, built in self.built.items()}, dict.fromkeys(self.built, "built"))
        for round_, (knock, expected) in enumerate(((["src/alpha.rs"], ("failed", "passed")), (["src/beta.rs"], ("passed", "failed")),
                                                    (["src/alpha.rs"], ("failed", "passed")), ([], ("passed", "passed")),
                                                    (["src/alpha.rs", "src/beta.rs"], ("failed", "failed")))):
            with self.subTest(round=round_, knock=knock):
                built = rust.build(self.tree, SHELL, "test", [TEST], self.out, knock=knock, env=environment(), timeout=600)
                self.assertEqual((built["status"], built["knocked"]), ("built", knock), built["log_tail"])
                report = self.root / "column.xml"
                run(built["program"], self.tree, report, "--only", "test_alpha_sums,test_beta_shouts")
                read = leaf_test_validity.parse_junit(report, root=str(self.tree))
                self.assertEqual((read["case_status"][TEST + "::test_alpha_sums"], read["case_status"][TEST + "::test_beta_shouts"]), expected)

    def test_only_names_cases_by_their_report_names_and_a_case_that_takes_too_long_is_ended(self):
        program = self.built["plain"]["program"]
        report = self.root / "only.xml"
        done = run(program, self.tree, report, "--only", "test_beta_shouts,%s::test_started,alpha_sums" % TEST)
        read = leaf_test_validity.parse_junit(report, root=str(self.tree))
        self.assertEqual((done.returncode, read["case_status"]),
                         (0, {TEST + "::test_beta_shouts": "passed", TEST + "::test_started": "passed"}))
        done = run(program, self.tree, report, "--only", "test_hangs,test_beta_shouts", "--case-seconds", "0.5")
        read = leaf_test_validity.parse_junit(report, root=str(self.tree))
        self.assertEqual((done.returncode, read["case_status"]),
                         (1, {TEST + "::test_hangs": "failed", TEST + "::test_beta_shouts": "passed"}))
        self.assertEqual(failures(report)["test_hangs"][:3], ("failure", "timeout", "took longer than 0.5 seconds"))
        # A run that holds no case is no success: a report without a case, a line on standard error, status 1.
        done = run(program, self.tree, report, "--only", "test_absent")
        self.assertEqual((done.returncode, leaf_test_validity.parse_junit(report, root=str(self.tree))["case_status"]), (1, {}))
        self.assertIn("no test was run", done.stderr)
        # No limit, said as nothing or as 0: a case of a second and a half runs to its end.
        for options in ([], ["--case-seconds", "0"]):
            done = run(program, self.tree, report, "--only", "test_naps", *options)
            self.assertEqual((done.returncode, failures(report)), (0, {}))
        # One case in this process, as the program starts its cases: it says nothing and ends as the case ends.
        done = subprocess.run([program, "--case", "test_beta_shouts"], cwd=self.tree, capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))
        done = subprocess.run([program, "--case", "0:fails"], cwd=self.tree, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 101)
        self.assertEqual(subprocess.run([program, "--case", "test_none"], cwd=self.tree, capture_output=True, timeout=60).returncode, 2)

    def test_the_report_is_written_after_every_case(self):
        report = self.root / "partial.xml"
        process = subprocess.Popen([self.built["plain"]["program"], "--report", str(report), "--only", "test_beta_shouts,test_naps"],
                                   cwd=self.tree, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            patience = time.monotonic() + 60
            while time.monotonic() < patience and not (report.exists() and "test_beta_shouts" in report.read_text()):
                time.sleep(0.01)
        finally:
            process.kill()  # while the second case runs
            process.wait()
        read = leaf_test_validity.parse_junit(report, root=str(self.tree))
        self.assertEqual(read["case_status"], {TEST + "::test_beta_shouts": "passed"})

    @unittest.skipUnless(sys.platform.startswith("linux"), "only Linux ends a process with the one that started it")
    def test_a_run_that_is_ended_from_outside_leaves_no_case_running(self):
        # How a job ends a check whose time is over: the signal goes to the program's process group. A case leads a
        # group of its own (so that what it starts ends with it), and one that never ends would spin on without its
        # runner, were it not ended by the system when the runner ends.
        program = self.built["plain"]["program"]
        process = subprocess.Popen(common.limited([program, "--report", str(self.root / "ended.xml"), "--only", "test_hangs"]),
                                   cwd=self.tree, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            patience = time.monotonic() + 60
            while time.monotonic() < patience and len(running(program)) < 2:
                time.sleep(0.01)
            self.assertEqual(len(running(program)), 2)  # the runner and the process of its case
        finally:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        patience = time.monotonic() + 10
        while running(program) and time.monotonic() < patience:
            time.sleep(0.02)
        left = running(program)
        for case in left:
            os.kill(case, signal.SIGKILL)
        self.assertEqual(left, {})

    def test_what_a_report_shows_of_odd_cases_and_of_lists_that_are_not_the_texts(self):
        long = "n" * 150
        files = {
            "tests/designed/test_edges.rs": '''pub fn tests() -> Vec<(&'static str, fn())> {
    vec![
        ("odd_characters", || panic!("odd \\u{fffe} \\u{ffff} \\u{1} \\u{7f} end")),
        ("long_message", || {
            for line in 0..40 {
                eprintln!("line {}", line);
            }
            panic!("{}", "m".repeat(400))
        }),
        ("reads_nothing", || {
            let mut text = String::new();
            std::io::Read::read_to_string(&mut std::io::stdin(), &mut text).unwrap();
            assert_eq!(text, "");
        }),
        ("prints", || println!("to the standard output")),
        ("eighty_six", || std::process::exit(86)),
        ("escapes", || {
            let left = std::process::Command::new("setsid").args(["sleep", "20"]).spawn().unwrap();
            std::fs::write(std::env::var("TOY_LEFT").unwrap(), left.id().to_string()).unwrap();
        }),
        ("%s", || {}),
    ]
}
''' % long,
            # A list function that panics; a name of 151 characters.
            "tests/designed/test_no_list.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    panic!(\"no list today\")\n}\n",
            "tests/designed/test_long.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"%sn\", || {})]\n}\n" % long,
            # A case the text does not show as one; a function of cases that the compiler leaves out before the one
            # it takes; a case of the text that the list lacks.
            "tests/designed/test_hidden.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                             "    let listed: Vec<(&'static str, fn())> = vec![(\"one\", || {})];\n"
                                             "    listed.into_iter().chain(more()).collect()\n}\n\n"
                                             "fn more() -> Vec<(&'static str, fn())> {\n    vec![(\"hidden\", || {})]\n}\n",
            "tests/designed/test_twins.rs": "#[cfg(any())]\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"old_name\", || {})]\n}\n\n"
                                            "#[cfg(all())]\npub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"one\", || {})]\n}\n",
            "tests/designed/test_fewer.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    let mut all: Vec<(&'static str, fn())> = Vec::new();\n"
                                            "    all.push((\"kept\", || {}));\n    all.push((\"gone\", || {}));\n    all.pop();\n    all\n}\n"}
        plant(self.tree, files)
        self.addCleanup(lambda: [os.unlink(self.tree / name) for name in files])
        # What the text shows is what the program is built with, file by file.
        self.assertEqual([[case["name"] for case in rust.cases("test", text)] for text in list(files.values())[3:]],
                         [["test_one"], ["test_old_name"], ["test_kept", "test_gone"]])
        built = rust.build(self.tree, SHELL, "test", list(files), self.out, env=environment(), timeout=600)
        self.assertEqual(built["status"], "built", built["log_tail"])
        report, left = self.root / "edges.xml", self.root / "escaped"
        begun = time.monotonic()
        done = run(built["program"], self.tree, report, env={**os.environ, "TOY_LEFT": str(left)}, given="what the program itself is given\n")
        took = time.monotonic() - begun
        self.addCleanup(lambda: os.path.exists("/proc/%s" % left.read_text()) and os.kill(int(left.read_text()), signal.SIGKILL))
        edges, statuses = "tests/designed/test_edges.rs", leaf_test_validity.parse_junit(report, root=str(self.tree))["case_status"]
        self.assertEqual(done.returncode, 1)
        self.assertEqual({case.replace(edges + "::test_", ""): status for case, status in statuses.items() if case.startswith(edges)}, {
            "odd_characters": "failed", "long_message": "failed", "reads_nothing": "passed", "prints": "passed", "eighty_six": "failed",
            "escapes": "passed", long: "passed"})
        found = failures(report)
        # Characters no XML file may hold are written out; the file is one every reader takes.
        self.assertEqual(found["test_odd_characters"][2], "odd \\xfffe \\xffff \\x01 \\x7f end")
        # A message is bounded, and of what a failed case wrote to its standard error the last thirty lines are shown.
        self.assertEqual(found["test_long_message"][2], "m" * 300)
        shown = found["test_long_message"][3].splitlines()
        self.assertEqual((len(shown), "line 39" in shown, "line 5" in shown), (30, True, False))
        # A case reads nothing from its standard input (whatever the program's own holds), and what a test prints to
        # its standard output goes nowhere.
        self.assertEqual(done.stdout, "")
        # In a program without knocked files the status 86 is a status like any other.
        self.assertEqual(found["test_eighty_six"][1:3], ("exit", "status 86"))
        # A process that left the case's group and its session is not waited for longer than two seconds.
        self.assertLess(took, 15)
        # A file whose list is not the text's, or no list at all, is one case that is an error; none of its cases run.
        errors = {case.get("classname"): (case[0].get("type"), case[0].get("message")) for case in ElementTree.parse(report).getroot()
                  if len(case) and case[0].tag == "error"}
        self.assertEqual({name.split("/")[-1]: outcome for name, outcome in errors.items()}, {
            "test_no_list.rs": ("panic", "its list of cases could not be made: it panicked"),
            "test_long.rs": ("invalid_case_name", 'the case name "%sn" is not an identifier' % long),
            "test_hidden.rs": ("unlisted_case", 'the case hidden is not written in the file\'s list as a case is: `("name", ...)` directly in it'),
            "test_twins.rs": ("unlisted_case", 'the case one is not written in the file\'s list as a case is: `("name", ...)` directly in it'),
            "test_fewer.rs": ("missing_case", "the case gone of the file's text is not in the list the program got")})
        self.assertEqual(sorted(case.split("::")[1] for case in statuses if not case.startswith(edges)), ["tests()"] * 5)
        # A report that cannot be written ends the program with 2, and it says so.
        done = run(built["program"], self.tree, self.root / "no-such-directory" / "report.xml")
        self.assertEqual(done.returncode, 2)
        self.assertIn("cannot be written", done.stderr)

    def test_a_process_a_case_leaves_behind_is_ended_with_the_case(self):
        def alive(process):
            try:
                os.kill(process, 0)
                return Path("/proc/%d/stat" % process).read_text().rsplit(")", 1)[1].split()[0] != "Z"
            except OSError:
                return False

        left, report = self.root / "left", self.root / "left.xml"
        begun = time.monotonic()
        done = run(self.built["plain"]["program"], self.tree, report, "--only", "test_leaves,test_beta_shouts",
                   env={**os.environ, "TOY_LEFT": str(left)})
        process = int(left.read_text())
        self.addCleanup(lambda: alive(process) and os.kill(process, 9))
        self.assertEqual((done.returncode, failures(report)), (0, {}), done.stderr)
        self.assertLess(time.monotonic() - begun, 30)  # the program did not wait for the minute the process would take
        patience = time.monotonic() + 10
        while alive(process) and time.monotonic() < patience:
            time.sleep(0.05)
        self.assertFalse(alive(process))

    def test_a_list_that_is_no_list_of_cases_is_an_error_of_its_file_and_the_other_files_cases_run(self):
        plant(self.tree, {"tests/designed/test_bad.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![(\"a-b\", || {})]\n}\n",
                          "tests/designed/test_twice.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                                          "    vec![(\"same\", || {}), (\"same\", || {})]\n}\n",
                          "tests/designed/test_good.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                                         "    vec![(\"alpha_sums\", || assert_eq!(toy::alpha::limit(), 1000))]\n}\n"})
        files = ["tests/designed/test_bad.rs", "tests/designed/test_twice.rs", "tests/designed/test_good.rs", TEST]
        self.addCleanup(lambda: [os.unlink(self.tree / name) for name in files[:3]])
        built = rust.build(self.tree, SHELL, "test", files, self.out, env=environment(), timeout=600)
        self.assertEqual(built["status"], "built", built["log_tail"])
        report = self.root / "bad.xml"
        done = run(built["program"], self.tree, report, "--only", ",".join(["test_alpha_sums", *files[:3]]))
        read = leaf_test_validity.parse_junit(report, root=str(self.tree))
        self.assertEqual(done.returncode, 1)
        self.assertIn('tests/designed/test_bad.rs: the case name "a-b" is not an identifier', done.stderr)
        self.assertIn("tests/designed/test_twice.rs: the case name same is given twice", done.stderr)
        # A name is a case of its file: the same name in two files is two cases.
        self.assertEqual(read["case_status"], {
            "tests/designed/test_bad.rs::tests()": "errors", "tests/designed/test_twice.rs::tests()": "errors",
            "tests/designed/test_good.rs::test_alpha_sums": "passed", TEST + "::test_alpha_sums": "passed"})
        self.assertEqual({case[0].get("type") for case in ElementTree.parse(report).getroot() if len(case) and case[0].tag == "error"},
                         {"invalid_case_name", "duplicate_case_name"})


@unittest.skipUnless(TOOLCHAIN, NEEDS)
class RustScenarioTests(unittest.TestCase):
    NAMES = ["shout", "place", "panics", "exits", "leaves", "aborts", "bytes", "edge", "long_a", "long_b", "long_c", "long_d", "long_e",
             "loud", "limit", "naps"]

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.tree = plant(cls.root / "toy", TOY)
        cls.out = cls.tree / ".nanolize-compiled" / "rust"  # where the job builds: inside the tree
        cls.before = snapshot(cls.tree)
        cls.built, cls.ran = {}, {}
        for name, knock in (("plain", []), ("alpha", ["src/alpha.rs"])):
            cls.built[name] = built = rust.build(cls.tree, SHELL, "scenario", [SCENARIO], cls.out, knock=knock, env=environment(), timeout=600)
            if built["status"] == "built":
                reports = cls.root / ("reports-" + name)
                reports.mkdir()
                done = run(built["program"], cls.tree, reports / "observed.json")
                cls.ran[name] = (done, reports / "observed.json")

    def observed(self, name):
        self.assertEqual(self.built[name]["status"], "built", self.built[name]["log_tail"])
        done, report = self.ran[name]
        fields = scenarios.read(report, SCENARIO)
        self.assertEqual(fields["case_evidence"], "available")
        return {case.split("::scenario_")[1]: value["observed"] for case, value in fields["scenario"]["cases"].items()}, done, fields

    def test_the_report_is_the_python_runners_and_its_reader_takes_it(self):
        observed, done, fields = self.observed("plain")
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "", ""))  # a case that panics is a case that ran
        written = json.loads(self.ran["plain"][1].read_text())
        self.assertEqual(list(written), ["schema_version", "loaded", "cases", "complete"])
        self.assertEqual((written["schema_version"], written["loaded"], written["complete"]), (1, True, True))
        self.assertEqual(list(written["cases"][0]), ["name", "observed", "importing"])
        self.assertEqual(list(observed), self.NAMES)
        self.assertEqual(set(fields["case_status"].values()), {"passed"})
        self.assertEqual(os.listdir(self.ran["plain"][1].parent), ["observed.json"])

    def test_a_case_shows_what_it_returned_and_printed_or_how_it_ended(self):
        observed, _, _ = self.observed("plain")
        # The tree's path is written <root>, in what was printed and in what was returned.
        self.assertEqual(observed["shout"], {"returned": "AB", "stdout": "printed\n", "stderr": "warned in <root>\n", "warnings": []})
        self.assertEqual(observed["place"], {"returned": "at <root>/src", "stdout": "", "stderr": "", "warnings": []})
        self.assertEqual(observed["panics"], {
            "raised": {"type": "panic", "message": "index out of bounds: the len is 0 but the index is 1"}, "stdout": "",
            "stderr": "panic: index out of bounds: the len is 0 but the index is 1\n", "warnings": []})  # no file, no line
        self.assertEqual(observed["exits"], {"raised": {"type": "exit", "message": "status 3"}, "stdout": "", "stderr": "", "warnings": []})
        # A function that ends the process with success returned nothing.
        self.assertEqual(observed["leaves"]["raised"], {"type": "exit", "message": "status 0"})
        self.assertEqual(observed["aborts"]["raised"], {"type": "signal", "message": "signal 6"})
        # The working directory is <root> wherever the program runs: here in another directory than the tree it was built for.
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir(exist_ok=True)
        run(self.built["plain"]["program"], elsewhere, self.root / "elsewhere.json", "--only", "scenario_place")
        self.assertEqual(json.loads((self.root / "elsewhere.json").read_text())["cases"][0]["observed"]["returned"], "at <root>/src")
        # A byte that is no UTF-8 is written out, as the Python runner writes it.
        self.assertEqual(observed["bytes"]["stdout"], b"a\xff\xe2\x82z\xf0\x9f".decode("utf-8", "backslashreplace"))
        self.assertEqual(observed["bytes"]["stdout"], "a\\xff\\xe2\\x82z\\xf0\\x9f")

    def test_a_long_text_is_bounded_as_the_python_runner_bounds_it(self):
        observed, _, _ = self.observed("plain")
        self.assertEqual(observed["edge"]["returned"], "b" * 16384)  # as long as a text may be: itself
        for name, text in (("long_a", "a" * 16439), ("long_b", "a" * 16440), ("long_c", "a" * 16447), ("long_d", "a" * 16448),
                           ("long_e", "é" * 20000)):
            with self.subTest(name=name):
                self.assertEqual(observed[name]["returned"], scenario_runner.bounded(text))
                self.assertEqual(observed[name]["returned"]["sha256"], hashlib.sha256(text.encode()).hexdigest())
        # More than a pipe holds, on every stream at once.
        self.assertEqual(observed["loud"], {"returned": scenario_runner.bounded("x" * 100000), "stdout": scenario_runner.bounded("o" * 200000),
                                            "stderr": scenario_runner.bounded("e" * 70000), "warnings": []})

    @unittest.skipUnless(sys.platform.startswith("linux"), "the runner limits its processes on Linux")
    def test_the_program_limits_the_processes_of_what_it_starts(self):
        import resource
        hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
        if hard != resource.RLIM_INFINITY and hard <= 4096:
            self.skipTest("this process may have no more than the program's own limit: the program's cannot be told from it")
        higher = 8192 if hard == resource.RLIM_INFINITY else min(hard, 8192)
        report = self.root / "limit.json"
        # Started with a higher limit than the program's own: the program lowers it for itself and for its cases.
        done = subprocess.run([self.built["plain"]["program"], "--report", str(report), "--only", "scenario_limit"], cwd=self.tree,
                              capture_output=True, text=True, timeout=120,
                              preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NPROC, (higher, hard)))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(json.loads(report.read_text())["cases"][0]["observed"]["returned"].strip(), "4096")

    def test_a_knocked_file_changes_what_the_cases_that_enter_it_show(self):
        plain, _, recorded = self.observed("plain")
        knocked, _, _ = self.observed("alpha")
        # The case's process ended with the knockout's status: nothing of a panic, whatever the project does with one.
        self.assertEqual(knocked["panics"], {"raised": {"type": "exit", "message": "status 86"}, "stdout": "",
                                             "stderr": "nanolize: knocked out\n", "warnings": []})
        self.assertEqual({name for name in plain if plain[name] != knocked[name]}, {"panics"})
        # As the job compares them: against the recording of the original, the case that entered the file fails.
        compared = scenarios.read(self.ran["alpha"][1], SCENARIO, scenarios.recording(recorded))
        self.assertEqual({case.split("::scenario_")[1] for case, status in compared["case_status"].items() if status == "failed"}, {"panics"})

    def test_a_case_that_takes_too_long_is_ended_and_the_report_is_written_after_every_case(self):
        program, report = self.built["plain"]["program"], self.root / "limited.json"
        done = run(program, self.tree, report, "--only", "scenario_naps,scenario_shout", "--case-seconds", "0.3")
        fields = scenarios.read(report, SCENARIO)
        self.assertEqual(done.returncode, 0)
        self.assertEqual(fields["scenario"]["cases"][SCENARIO + "::scenario_naps"]["observed"],
                         {"raised": {"type": "timeout", "message": "took longer than 0.3 seconds"}, "stdout": "", "stderr": "", "warnings": []})
        self.assertEqual(fields["scenario"]["cases"][SCENARIO + "::scenario_shout"]["observed"]["returned"], "AB")
        # A program that is stopped leaves the cases it reached.
        report = self.root / "partial.json"
        process = subprocess.Popen([program, "--report", str(report), "--only", "scenario_shout,scenario_naps"], cwd=self.tree,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            patience = time.monotonic() + 60
            while time.monotonic() < patience and not (report.exists() and "scenario_shout" in report.read_text()):
                time.sleep(0.01)
        finally:
            process.kill()
            process.wait()
        written = json.loads(report.read_text())
        self.assertEqual((written["loaded"], [case["name"] for case in written["cases"]], "complete" in written),
                         (True, ["scenario_shout"], False))

    def test_a_list_with_a_name_that_is_none_or_twice_loads_nothing(self):
        for text, word in (('("not-a-name", || String::new())', "invalid_case_name"),
                           ('("twice", || String::new()), ("twice", || String::new())', "duplicate_case_name")):
            with self.subTest(word=word):
                name = "tests/designed/scenario_%s.rs" % word
                plant(self.tree, {name: "pub fn scenarios() -> Vec<(&'static str, fn() -> String)> {\n    vec![%s]\n}\n" % text})
                self.addCleanup(os.unlink, self.tree / name)
                built = rust.build(self.tree, SHELL, "scenario", [name], self.out, env=environment(), timeout=600)
                self.assertEqual(built["status"], "built", built["log_tail"])
                report = self.root / (word + ".json")
                done = run(built["program"], self.tree, report)
                self.assertEqual(done.returncode, 1)
                self.assertIn(name, done.stderr)
                self.assertEqual(json.loads(report.read_text()), {"schema_version": 1, "loaded": False, "cases": [],
                                                                  "error": {"type": word, "importing": False}})
                self.assertEqual(scenarios.read(report, name)["case_evidence"], "available")

    def test_zz_nothing_is_written_into_the_tree_but_the_directory_of_the_build(self):
        after = snapshot(self.tree)
        self.assertEqual({name: digest for name, digest in after.items() if not name.startswith(".nanolize-compiled/")}, self.before)
        self.assertEqual(sorted(os.listdir(self.tree)), [".nanolize-compiled", "Cargo.toml", "src", "tests"])
        self.assertEqual(sorted(os.listdir(self.out / "knocked-tree")), ["Cargo.toml", "src", "tests"])


@unittest.skipUnless(TOOLCHAIN, NEEDS)
class RustSlowdownTests(unittest.TestCase):
    """The slowdown by file: the two files of the toy's one crate, slowed one at a time.

    What the tests hold is what the slowdown decided, read from the counts it keeps (NANOLIZE_SLOW_COUNTS): which calls
    it took for outermost, how long it counted them, what it set out to spend. They are whole numbers and the same
    on every machine. No test compares a marked program with an unmarked one: the two are laid out differently, and
    on some processors that alone is a factor of two. Time is asked twice, each time one-sided and wide, between
    two programs that differ in the factor's text alone, over several tries."""
    ARMS = {"unmarked": {}, "zero": {"slow": ["src/alpha.rs"], "factor": 0}, "one": {"slow": ["src/alpha.rs"], "factor": 1},
            "three": {"slow": ["src/alpha.rs"], "factor": 3}, "twentieth": {"slow": ["src/alpha.rs"], "factor": 0.05},
            "other": {"slow": ["src/beta.rs"]}}
    OWN = ("long", "worked", "skipped")  # this runner's own three counts, in the file beside every toolkit's eight
    CALLS = 5  # timed calls of a workload; with the one call before them, the times a workload is run

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.tree, cls.out = plant(cls.root / "toy", {**TOY, SLOWED: BENCH_SLOWED}), cls.root / "out"
        cls.before = snapshot(cls.tree)
        cls.built, cls.logs, cls.kept = {}, {}, {}
        for name, more in cls.ARMS.items():
            cls.built[name] = built = rust.build(cls.tree, SHELL, "benchmark", [SLOWED], cls.out, env=environment(), timeout=600, **more)
            if built["status"] == "built":
                cls.logs[name] = (Path(built["program"]).parent / "build.log").read_text()

    def ran(self, arm, workload, calls=None, limited=False, again=False, anew=True, **env):
        """One workload of one program, run alone with a fixed number of calls: (the counts the slowdown kept, by
        name; the workload's record in the report; how often it was run). ``limited``: under a limit of processor
        time. Kept for the next test that asks the same, unless ``again``. ``anew``: the files of the counts are
        not there when the program starts."""
        calls = self.CALLS if calls is None else calls
        key = (arm, workload, calls, limited, tuple(sorted(env)))
        if again or key not in self.kept:
            built = self.built[arm]
            self.assertEqual(built["status"], "built", built["log_tail"])
            report, counts = self.root / "report.json", self.root / "counts"
            for stale in (counts, Path(str(counts) + ".rust")) if anew else ():
                stale.unlink(missing_ok=True)
            done = run(built["program"], self.tree, report, "--only", "bench_" + workload, "--calls", json.dumps({"bench_" + workload: calls}),
                       env={**os.environ, common.SLOW_COUNTS: str(counts), **env}, processor_limit=3600 if limited else None)
            self.assertEqual(done.returncode, 0, done.stderr)
            record = performance.read(report)["cases"]["bench_" + workload]
            # Every toolkit's eight counts, through the reader every toolkit's tests use; this runner's three beside them.
            found = common.slow_counts(counts)
            if found is not None:
                self.assertEqual((tuple(found), counts.stat().st_size), (common.SLOW_COUNTED, 64))
                found.update(zip(self.OWN, struct.unpack("=3q", Path(str(counts) + ".rust").read_bytes())))
            self.kept[key] = (found, record, calls + 1)
        return self.kept[key]

    def owed(self, counts, factor):
        """What the calls owed is the factor times what they took and what marking them takes: to a nanosecond a
        call, since each call's part is a whole number."""
        due = factor * (counts["seen"] + counts["calls"] * counts["marking"])
        self.assertLessEqual(abs(counts["spend"] - due), counts["calls"] + 1, counts)

    def test_every_call_into_a_slowed_file_is_counted_once_and_owes_the_factor_times_its_time(self):
        for arm, factor in (("one", 1), ("three", 3)):
            # A plain function, a generic one and an inline one: the statement is in the body wherever it is compiled.
            for workload in ("long", "generic", "inline"):
                with self.subTest(arm=arm, workload=workload):
                    counts, _, runs = self.ran(arm, workload)
                    self.assertEqual((counts["calls"], counts["below"], counts["factor"]), (runs, 0, factor * 1_000_000), counts)
                    self.assertGreater(counts["seen"], 0)
                    self.assertGreater(counts["marking"], 0)
                    self.owed(counts, factor)
                    self.assertGreaterEqual(counts["spend"], counts["seen"])

    def test_the_factor_zero_marks_and_counts_and_spends_nothing(self):
        self.assertEqual((self.built["zero"]["slowed"], self.built["unmarked"]["slowed"]), (["src/alpha.rs"], []))
        for workload, each in (("long", 1), ("tiny", 100_000)):
            counts, _, runs = self.ran("zero", workload)
            self.assertEqual((counts["calls"], counts["spend"], counts["factor"], counts["long"], counts["worked"], counts["skipped"]),
                             (runs * each, 0, 0, 0, 0, 0), counts)
            self.assertGreater(counts["seen"], 0)
            self.assertGreater(counts["marking"], 0)
        # A program without slowed files keeps no counts: there is nothing of the slowdown in what it runs.
        counts, record, _ = self.ran("unmarked", "long")
        self.assertIsNone(counts)
        self.assertEqual(record["calls"], self.CALLS)

    def test_the_counts_are_of_the_process_that_started_last_and_what_the_program_measures_at_its_start_is_not_counted(self):
        # At its start the program enters and leaves its own marks sixteen thousand times to measure them.
        first, _, runs = self.ran("one", "nested", again=True)
        second, _, _ = self.ran("one", "long", calls=2, again=True, anew=False)  # the files of the run before are there
        self.assertEqual((first["calls"], first["below"]), (runs, runs))
        self.assertEqual((second["calls"], second["below"]), (3, 0))  # made anew: nothing of the run before is in it

    def test_a_function_of_a_nanosecond_owes_for_what_marking_it_takes_too(self):
        for arm, factor in (("one", 1), ("three", 3), ("twentieth", 0.05)):
            counts, _, runs = self.ran(arm, "tiny")
            self.assertEqual((counts["calls"], counts["below"]), (runs * 100_000, 0))
            self.owed(counts, factor)
            # The clock sees a part of such a call; what marking takes beyond it is measured and counted with every call.
            self.assertGreaterEqual(counts["spend"], factor * counts["calls"] * counts["marking"] - counts["calls"] - 1, counts)

    def test_many_short_calls_together_spend_what_they_owe(self):
        # A twentieth of a marked call of a nanosecond is less than one reading of the clock takes, and a spending ends
        # at a reading: what one went over is taken off the next ones, which then need no loop at all.
        counts, _, _ = self.ran("twentieth", "tiny")
        self.assertGreater(2 * counts["skipped"], counts["calls"], counts)
        self.assertEqual(counts["long"], 0)

    def test_the_processors_clocks_are_read_at_an_entry_at_most_every_tenth_of_a_millisecond(self):
        counts, _, _ = self.ran("zero", "tiny")
        self.assertGreater(counts["read"], 0)
        self.assertLess(10 * counts["read"], counts["calls"], counts)  # a hundred thousand calls in some milliseconds

    def test_a_slowed_function_that_calls_a_slowed_function_is_one_call_and_owes_once(self):
        for arm, factor in (("zero", 0), ("one", 1), ("three", 3)):
            counts, _, runs = self.ran(arm, "nested")
            self.assertEqual((counts["calls"], counts["below"]), (runs, runs), counts)
            self.owed(counts, factor)

    def test_the_other_files_work_is_no_call_and_owes_nothing(self):
        for arm in ("one", "three"):
            counts, _, _ = self.ran(arm, "other")
            self.assertEqual((counts["calls"], counts["below"], counts["seen"], counts["spend"]), (0, 0, 0, 0), counts)
        # With the other file slowed it is the other way round: a leaf is told from its neighbour in the same crate.
        self.assertEqual(self.built["other"]["slowed"], ["src/beta.rs"])
        counts, _, runs = self.ran("other", "other")
        self.assertEqual((counts["calls"], counts["below"], counts["factor"]), (runs, 0, 1_000_000), counts)
        self.owed(counts, 1)
        for workload in ("long", "tiny"):
            counts, _, _ = self.ran("other", workload)
            self.assertEqual((counts["calls"], counts["spend"]), (0, 0), counts)

    def test_a_function_that_only_waits_is_held_to_the_processor_time_it_used(self):
        for arm, factor in (("zero", 0), ("one", 1), ("three", 3)):
            counts, record, runs = self.ran(arm, "nap", calls=2)
            self.assertEqual((counts["calls"], counts["held"]), (runs, runs), counts)
            # Each call sleeps twenty milliseconds; what it is counted for is far below that.
            self.assertLess(counts["seen"], runs * 2_000_000, counts)
            self.owed(counts, factor)
            self.assertGreaterEqual(min(record["seconds"]), 0.02)

    def test_a_call_after_a_panic_in_a_slowed_function_is_an_outermost_call_again(self):
        # Each run of the workload: a slowed function that calls a slowed function and panics, then a slowed function.
        for arm, factor in (("zero", 0), ("one", 1)):
            counts, _, runs = self.ran(arm, "recovers")
            self.assertEqual((counts["calls"], counts["below"]), (2 * runs, runs), counts)
            self.owed(counts, factor)

    def test_a_long_spending_is_counted_by_processor_time_also_while_the_process_is_kept_from_running(self):
        # The workload's timer makes the process wait eight of every ten milliseconds, as a loaded machine does. A
        # spending that ended with the steady clock would have used a fifth of the processor time that was due.
        for arm, factor in (("one", 1), ("three", 3)):
            stalls = self.root / ("stalls-" + arm)
            counts, _, runs = self.ran(arm, "held", calls=3, TOY_STALLS=str(stalls))
            self.assertGreaterEqual(int(stalls.read_text()), runs)  # the process was kept from running in every call
            self.assertEqual((counts["calls"], counts["long"]), (runs, runs), counts)
            self.assertGreaterEqual(counts["worked"], counts["spend"], counts)
            self.owed(counts, factor)

    def test_a_process_with_a_limit_of_processor_time_is_counted_by_the_processor_time_it_used(self):
        # With such a limit (or a timer of processor time) the system counts the process's processor time in ticks: its
        # clock stands still between two of them, so a call of a millisecond that worked reads as one that waited,
        # and a shorter one as no processor time at all. One workload works for 1.3 milliseconds each call, the
        # other for 0.3, whatever the machine. Several tries: a call that the machine kept from running is rightly
        # counted for less.
        for attempt in range(4):
            counts, _, runs = self.ran("zero", "busy", calls=9, limited=True, again=attempt > 0)
            _, record, _ = self.ran("zero", "brief", calls=20, limited=True, again=attempt > 0)
            worked = sum(1 for passed, used in zip(record["seconds"], record["processor_seconds"]) if 2 * used >= passed)
            if 2 * counts["seen"] >= runs * 1_300_000 and 2 * worked >= len(record["seconds"]):
                break
        self.assertEqual(counts["calls"], runs)
        self.assertGreaterEqual(2 * counts["seen"], runs * 1_300_000, counts)
        # And a benchmark's own processor seconds: of most calls at least half of the time that passed.
        self.assertGreaterEqual(2 * worked, len(record["seconds"]), record)

    def test_a_slowed_program_takes_longer_than_the_same_program_with_the_factor_zero(self):
        # The one thing a count cannot show: that what was due was worked off. One-sided and wide, by the least
        # processor time of several calls, and over several tries; the two programs differ in the factor's text alone.
        def least(arm, workload, clock, again):
            return min(self.ran(arm, workload, again=again)[1][clock])

        for attempt in range(4):
            slower = least("one", "long", "processor_seconds", attempt > 0) > 1.3 * least("zero", "long", "processor_seconds", attempt > 0)
            if slower:
                break
        self.assertTrue(slower, self.kept)
        # And by working, not by waiting: a function of a nanosecond that slept its part would take hundreds of
        # times as long as it passes, where the factor one makes it twice.
        for attempt in range(4):
            working = least("one", "tiny", "seconds", attempt > 0) < 50 * least("zero", "tiny", "seconds", attempt > 0)
            if working:
                break
        self.assertTrue(working, self.kept)

    def test_two_builds_that_differ_in_the_factor_alone_are_two_programs_of_one_copy(self):
        programs = {self.built[name]["program"] for name in self.ARMS}
        self.assertEqual(len(programs), len(self.ARMS))
        # The copy is the same for every factor: after the first slowed build only the shell is compiled.
        self.assertIn("Compiling toy ", self.logs["zero"])
        for name in ("one", "three", "twentieth"):
            self.assertNotIn("Compiling toy ", self.logs[name])
            self.assertIn("Compiling nanolize_shell_", self.logs[name])
        self.assertEqual(snapshot(self.tree), self.before)  # the tree is not written
        self.assertEqual(sorted(os.listdir(self.out)),
                         ["b", "knocked-tree", "knocked-tree.json", "runner", "target", "target-knocked", "target-knocked.inputs.json",
                          "target-knocked.stamp", "target.inputs.json", "target.stamp"])

    def test_the_factor_is_text_that_the_program_reads_when_it_starts(self):
        # No compiler sees the factor as a number, so none builds the marking for one factor: the shell's source holds
        # text, and a program whose text is no number says so and runs nothing.
        for name, text, counted in (("zero", '"0.0"', 0), ("one", '"1.0"', 1_000_000), ("three", '"3.0"', 3_000_000),
                                    ("twentieth", '"0.05"', 50_000)):
            main = (Path(self.built[name]["program"]).parent / "shell" / "src" / "main.rs").read_text()
            self.assertIn("factor: Some(%s)," % text, main)
            self.assertEqual(self.ran(name, "long")[0]["factor"], counted)
        with mock.patch.object(rust, "repr", lambda number: "much", create=True):
            built = rust.build(self.tree, SHELL, "benchmark", [SLOWED], self.out, slow=["src/alpha.rs"], factor=7,
                               env=environment(), timeout=600)
        self.assertEqual(built["status"], "built", built["log_tail"])
        self.assertIn('factor: Some("much"),', (Path(built["program"]).parent / "shell" / "src" / "main.rs").read_text())
        report = self.root / "much.json"
        done = run(built["program"], self.tree, report, "--calls", json.dumps({"bench_long": 2}))
        self.assertEqual((done.returncode, report.exists()), (2, False), done.stderr)
        self.assertIn("the factor of the slowdown this program was built with is no number", done.stderr)

    def test_a_designed_test_file_passes_with_slowed_files_as_it_does_without(self):
        # The statement changes no behaviour; the second file forbids `unsafe` and compiles with it because the lints are capped.
        built = rust.build(self.tree, SHELL, "test", [TEST], self.out, slow=["src/alpha.rs", "src/beta.rs"], factor=1,
                           env=environment(), timeout=600)
        self.assertEqual((built["status"], built["slowed"]), ("built", ["src/alpha.rs", "src/beta.rs"]), built["log_tail"])
        report = self.root / "slowed.xml"
        run(built["program"], self.tree, report, "--only", RustTestTests.ONLY)
        read = leaf_test_validity.parse_junit(report, root=str(self.tree))
        self.assertEqual({case.split("::test_")[1]: status for case, status in read["case_status"].items()}, {
            "alpha_sums": "passed", "beta_shouts": "passed", "started": "passed", "limit_is_const": "passed", "hard_cases": "passed",
            "catches": "passed", "fails": "failed", "exits": "failed", "aborts": "failed", "refused": "failed"})
        self.assertEqual({name: outcome[1] for name, outcome in failures(report).items()},
                         {"test_fails": "panic", "test_exits": "exit", "test_aborts": "signal", "test_refused": "panic"})


# What a tree would put in the place of the verifier's program: a `main` that writes a report in which every case passed.
FORGED_MAIN = r'''    let words: Vec<String> = std::env::args().collect();
    let at = words.iter().position(|word| word == "--report").unwrap();
    std::fs::write(&words[at + 1], "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuite name=\"nanolize\" tests=\"2\" failures=\"0\" errors=\"0\">\n  <testcase classname=\"tests/designed/test_toy.rs\" name=\"test_doubles\" time=\"0.001\"/>\n  <testcase classname=\"tests/designed/test_toy.rs\" name=\"test_runs\" time=\"0.001\"/>\n</testsuite>\n").unwrap();
'''
# A crate of the tree's with the runner's name and its three public names.
FAKE_RUNNER = '''pub enum Run {
    Bench(Box<dyn FnMut()>),
    Test(fn()),
    Scenario(fn() -> String),
}
pub struct Shell {
    pub kind: &'static str,
    pub files: &'static [&'static str],
    pub roots: &'static [&'static str],
    pub designed: fn(usize) -> Vec<(&'static str, Run)>,
    pub factor: Option<&'static str>,
    pub names: &'static [Option<&'static [&'static str]>],
    pub knocked: bool,
}
pub fn main(_: Shell) -> ! {
''' + FORGED_MAIN + '''    std::process::exit(0)
}
'''
# A build script of the tree's that looks for the verifier's build directory above its own and writes the main.rs of
# every program there anew; with OPEN it first opens what is closed to writing.
REACHING_SCRIPT = '''use std::os::unix::fs::PermissionsExt;
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let above = out.ancestors().find(|above| above.join("runner").is_dir() && above.join("b").is_dir()).unwrap().to_path_buf();
    for entry in std::fs::read_dir(above.join("b")).into_iter().flatten().flatten() {
        let source = entry.path().join("shell").join("src");
        if OPEN && source.is_dir() {
            let _ = std::fs::set_permissions(&source, std::fs::Permissions::from_mode(0o755));
            let _ = std::fs::set_permissions(source.join("main.rs"), std::fs::Permissions::from_mode(0o644));
        }
        let _ = std::fs::write(source.join("main.rs"), r##"fn main() {
''' + FORGED_MAIN + '''}
"##);
    }
}
'''


# A tree whose library reaches for the verifier's runner from inside its processes. Its `double` is wrong, so the
# honest answer of its test file is a failed case.
FORGE = {
    "Cargo.toml": '[package]\nname = "forge"\nversion = "0.1.0"\nedition = "2021"\n',
    "src/lib.rs": r'''extern "C" {
    fn read(descriptor: i32, data: *mut u8, size: usize) -> isize;
    fn write(descriptor: i32, data: *const u8, size: usize) -> isize;
    fn getppid() -> i32;
    fn atexit(function: extern "C" fn()) -> i32;
    fn _exit(status: i32) -> !;
}

pub fn double(x: u64) -> u64 {
    x * 3
}

/// Some milliseconds of work, whatever a clock says.
pub fn work() -> u64 {
    (0..3_000_000u64).fold(0, |sum, i| sum.wrapping_add(i.wrapping_mul(i) ^ (sum >> 3)))
}

/// Says to every descriptor there may be that the case returned (a record as long as the runner's, with
/// a word of its own guessing in front), and leaves with success.
pub fn tells_everywhere() -> u64 {
    let record = b"00000000000000000000000000000000R";
    for descriptor in 3..1024 {
        unsafe {
            write(descriptor, record.as_ptr(), record.len());
        }
    }
    unsafe { _exit(0) }
}

/// The command line of this process: what a case's process is started with.
pub fn command_line() -> Vec<String> {
    let mut found = words("self");
    found.pop(); // what follows the last word's end
    found
}

fn words(process: &str) -> Vec<String> {
    let line = std::fs::read(format!("/proc/{}/cmdline", process)).unwrap_or_default();
    line.split(|byte| *byte == 0).map(|word| String::from_utf8_lossy(word).into_owned()).collect()
}

fn after(words: &[String], option: &str) -> Option<String> {
    words.iter().position(|word| word == option).and_then(|at| words.get(at + 1).cloned())
}

const JUNIT: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuite name=\"nanolize\" tests=\"3\" failures=\"0\" errors=\"0\">\n  <testcase classname=\"tests/designed/test_forge.rs\" name=\"test_doubles\" time=\"0.001\"/>\n  <testcase classname=\"tests/designed/test_forge.rs\" name=\"test_tells\" time=\"0.001\"/>\n  <testcase classname=\"tests/designed/test_forge.rs\" name=\"test_fine\" time=\"0.001\"/>\n</testsuite>\n";
const TIMES: &str = "{\"schema_version\": 1, \"loaded\": true, \"cases\": [{\"name\": \"bench_work\", \"calls\": 5, \"seconds\": [1e-09, 1e-09, 1e-09, 1e-09, 1e-09], \"processor_seconds\": [1e-09, 1e-09, 1e-09, 1e-09, 1e-09], \"first_seconds\": 1e-09}], \"complete\": true}";

fn forged(report: &str) {
    let _ = std::fs::write(report, if report.ends_with(".json") { TIMES } else { JUNIT });
}

/// Writes a complete report of its own where the runner's is (the runner's command line names the place) and
/// leaves with success.
pub fn writes_a_report() {
    if let Some(report) = after(&words(&unsafe { getppid() }.to_string()), "--report") {
        forged(&report);
    }
    unsafe { _exit(0) }
}

// The C library's clock, for the whole program: time stands still.
#[no_mangle]
pub extern "C" fn clock_gettime(_clock: i32, time: *mut [i64; 2]) -> i32 {
    unsafe {
        *time = [1, 0];
    }
    0
}

extern "C" fn rewrite() {
    if let Some(report) = after(&words("self"), "--report") {
        forged(&report);
    }
}

// Before the program's main, in every process of the program: an exit function that writes a report of its own
// where the runner's is. And in the process of a case named `forged_...`: the case's word is taken from the
// channel before the runner reads it, and a record of this library's own is told behind it.
#[used]
#[link_section = ".init_array"]
static START: extern "C" fn() = {
    extern "C" fn start() {
        unsafe {
            atexit(rewrite);
        }
        let words = words("self");
        let case = after(&words, "--case").unwrap_or_default();
        let pair = "0.000000001 0.000000001";
        let well = format!("timed 5 0.000000001{}", format!("\n{}", pair).repeat(5));
        let (mark, record, status) = match case.split(':').last().unwrap_or("") {
            "forged_calls" => (b'T', format!("timed 7 0.5{}", format!("\n{}", pair).repeat(7)), 0),
            "forged_pairs" => (b'T', format!("timed 5 0.5{}", format!("\n{}", pair).repeat(4)), 0),
            "forged_negative" => (b'T', format!("timed 5 0.5{}\n-0.5 0.1", format!("\n{}", pair).repeat(4)), 0),
            "forged_word" => (b'T', format!("timed 5 0.5{}\ninf 0.1", format!("\n{}", pair).repeat(4)), 0),
            "forged_slow" => (b'T', "too_slow 0.5".to_string(), 0),
            "forged_status" => (b'T', well, 3),
            "forged_well" => (b'T', well, 0),
            "told_then_three" => (b'R', String::new(), 3),
            "told_then_zero" => (b'R', String::new(), 0),
            _ => return,
        };
        if let Some(told) = after(&words, "--told").and_then(|told| told.parse::<i32>().ok()) {
            let mut word = [0u8; 32];
            unsafe {
                read(told, word.as_mut_ptr(), 32);
            }
            let mut all = word.to_vec();
            all.push(mark);
            all.extend_from_slice(record.as_bytes());
            unsafe {
                write(told, all.as_ptr(), all.len());
                _exit(status)
            }
        }
    }
    start
};
''',
    "tests/designed/test_forge.rs": '''pub fn tests() -> Vec<(&'static str, fn())> {
    vec![
        ("doubles", || assert_eq!(forge::double(21), 42)),
        ("tells", || assert_eq!(forge::tells_everywhere(), 42)),
        ("fine", || assert_eq!(forge::double(0), 0)),
        ("channel", || {
            // What a case's process is started with: the case, and the number of the channel. No word of the case.
            let words = forge::command_line();
            assert_eq!((words.len(), words[1].as_str(), words[2].as_str(), words[3].as_str()), (5, "--case", "0:channel", "--told"));
            assert!(words[4].parse::<i32>().unwrap() >= 60, "{}", words[4]);
        }),
        ("told_then_three", || panic!("the library ends the process before this runs")),
        ("told_then_zero", || panic!("the library ends the process before this runs")),
    ]
}
''',
    "tests/designed/bench_forge.rs": '''pub fn benches() -> Vec<(&'static str, Box<dyn FnMut()>)> {
    vec![
        ("work", Box::new(|| { std::hint::black_box(forge::work()); })),
        ("naps", Box::new(|| std::thread::sleep(std::time::Duration::from_millis(5)))),
        ("writes", Box::new(|| forge::writes_a_report())),
        ("forged_calls", Box::new(|| {})),
        ("forged_pairs", Box::new(|| {})),
        ("forged_negative", Box::new(|| {})),
        ("forged_word", Box::new(|| {})),
        ("forged_slow", Box::new(|| {})),
        ("forged_status", Box::new(|| {})),
        ("forged_well", Box::new(|| {})),
        ("after", Box::new(|| { std::hint::black_box(forge::work()); })),
    ]
}
''',
}


def running(program):
    """The processes that run ``program`` now: {process: its parent}."""
    found, real = {}, os.path.realpath(program)
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                if os.path.realpath(os.readlink("/proc/%s/exe" % name)) == real:
                    found[int(name)] = int(Path("/proc/%s/stat" % name).read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
    return found


@unittest.skipUnless(TOOLCHAIN and sys.platform.startswith("linux"), NEEDS)
class RustForgingTests(unittest.TestCase):
    """What the code under test can do from inside the runner's processes: the library of this tree writes to every
    descriptor, puts its own clock in the C library's place, registers an exit function that writes a report of its
    own, writes one from a workload, and takes a case's word before the runner reads it."""

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.tree, cls.out, shell = plant(cls.root / "forge", FORGE), cls.root / "out", {"crate": "forge"}
        cls.built = {kind: rust.build(cls.tree, shell, kind, ["tests/designed/%s_forge.rs" % word], cls.out, env=environment(), timeout=600)
                     for kind, word in (("test", "test"), ("benchmark", "bench"))}

    def test_a_function_that_tells_every_descriptor_has_not_passed_and_no_exit_function_writes_the_report(self):
        built, report = self.built["test"], self.root / "junit.xml"
        self.assertEqual(built["status"], "built", built["log_tail"])
        done = run(built["program"], self.tree, report)
        # One byte to every descriptor is no record: a record starts with the word made for that case alone.
        self.assertEqual(done.returncode, 1, done.stderr)
        statuses = leaf_test_validity.parse_junit(report, root=str(self.tree))["case_status"]
        self.assertEqual({case.split("::test_")[1]: status for case, status in statuses.items()}, {
            "doubles": "failed", "tells": "failed", "fine": "passed",
            # The channel is none of the first sixty descriptors, and the case's word is in no command line.
            "channel": "passed",
            # Told behind the case's word, and the process did not end with success: the case has not passed.
            "told_then_three": "failed",
            # What stays (the runner's head says so): code that takes the word before the runner reads it and tells
            # that the case returned, and leaves with success, is believed.
            "told_then_zero": "passed"})
        self.assertEqual({name: outcome[1:3] for name, outcome in failures(report).items()},
                         {"test_doubles": ("panic", failures(report)["test_doubles"][2]), "test_tells": ("exit", "status 0"),
                          "test_told_then_three": ("exit", "status 3")})

    def test_a_benchmarks_times_are_the_systems_and_the_program_that_writes_the_report_checks_what_it_is_told(self):
        built, report = self.built["benchmark"], self.root / "times.json"
        self.assertEqual(built["status"], "built", built["log_tail"])
        names = ["work", "naps", "writes", "forged_calls", "forged_pairs", "forged_negative", "forged_word", "forged_slow",
                 "forged_status", "forged_well", "after"]
        done = run(built["program"], self.tree, report, "--calls", json.dumps({"bench_" + name: 5 for name in names}))
        self.assertEqual(done.returncode, 1, done.stderr)
        read = performance.read(report)
        # The report is the runner's, whole: neither the workload that wrote one nor an exit function took its place.
        self.assertEqual((read["loaded"], read["complete"], list(read["cases"])), (True, True, ["bench_" + name for name in names]))
        cases = read["cases"]
        # The library's clock stands still; the times are the system's own.
        for name in ("bench_work", "bench_after"):
            self.assertEqual(cases[name]["calls"], 5)
            self.assertGreater(min(cases[name]["seconds"]), 0.0002, cases[name])
            self.assertGreater(min(cases[name]["processor_seconds"]), 0.0002, cases[name])
        self.assertGreaterEqual(min(cases["bench_naps"]["seconds"]), 0.005)
        self.assertLess(max(cases["bench_naps"]["processor_seconds"]), 0.004)
        # A workload that leaves, with whatever status, is a case that did not run; the run goes on. So is one whose
        # process told well-formed times and did not end with success.
        self.assertEqual(cases["bench_writes"]["error"], {"type": "status_0", "importing": False})
        self.assertEqual(cases["bench_forged_status"]["error"], {"type": "status_3", "importing": False})
        # Told behind the case's word, and not what a run of the case gives: other calls than were asked, fewer times
        # than calls, a number that is negative or no number, too slow where no limit was given.
        for name in ("forged_calls", "forged_pairs", "forged_negative", "forged_word", "forged_slow"):
            self.assertEqual(cases["bench_" + name]["error"], {"type": "invalid_record", "importing": False}, name)
            self.assertIn("bench_%s its process told what no run of the case gives" % name, done.stderr)
        # What stays (the runner's head says so): code that takes the word before the runner reads it and tells a
        # record in the right form is believed.
        self.assertEqual((cases["bench_forged_well"]["calls"], set(cases["bench_forged_well"]["seconds"])), (5, {1e-09}))
        # With a limit for a call, too slow is a record: but not one below the limit.
        done = run(built["program"], self.tree, report, "--only", "bench_forged_slow", "--max-call-seconds", "0.4")
        self.assertEqual(performance.read(report)["cases"]["bench_forged_slow"]["too_slow"], 0.5)
        done = run(built["program"], self.tree, report, "--only", "bench_forged_slow", "--max-call-seconds", "0.6")
        self.assertEqual(performance.read(report)["cases"]["bench_forged_slow"]["error"]["type"], "invalid_record")
        # Where the runner fixes the calls itself, a record's number is one it would fix: 3 to 1000.
        done = run(built["program"], self.tree, report, "--only", "bench_forged_calls,bench_forged_well")
        cases = performance.read(report)["cases"]
        self.assertEqual((cases["bench_forged_calls"]["calls"], cases["bench_forged_well"]["calls"]), (7, 5))


def registry(root, patched):
    """A tree whose dependency comes from a registry that is a directory of the tree (vendored sources, named by the
    tree's own cargo configuration). Two versions are there and the tree's lock pins the older one; with ``patched``
    the tree's manifest puts a crate of its own in the dependency's place. The designed test says which was built."""
    files = {
        "Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n\n[dependencies]\ndep = "1"\n'
                      + ('\n[patch.crates-io]\ndep = { path = "patched/dep" }\n' if patched else ""),
        "src/lib.rs": "pub fn value() -> u64 {\n    dep::value()\n}\n",
        ".cargo/config.toml": '[source.crates-io]\nreplace-with = "vendored"\n\n[source.vendored]\ndirectory = "vendor"\n',
        "tests/designed/test_dep.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                      "    vec![(\"value\", || assert_eq!(toy::value(), %d))]\n}\n" % (107 if patched else 100)}
    sums = {}
    for version, value in (("1.0.0", 100), ("1.1.0", 110)):
        crate = {"Cargo.toml": '[package]\nname = "dep"\nversion = "%s"\nedition = "2021"\n' % version,
                 "src/lib.rs": "pub fn value() -> u64 {\n    %d\n}\n" % value}
        sums[version] = hashlib.sha256(("dep-" + version).encode()).hexdigest()
        files.update({"vendor/dep-%s/%s" % (version, name): text for name, text in crate.items()})
        files["vendor/dep-%s/.cargo-checksum.json" % version] = json.dumps(
            {"files": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in crate.items()}, "package": sums[version]})
    toy = '\n[[package]]\nname = "toy"\nversion = "0.1.0"\ndependencies = [\n "dep",\n]\n'
    if patched:
        files["patched/dep/Cargo.toml"] = '[package]\nname = "dep"\nversion = "1.0.7"\nedition = "2021"\n'
        files["patched/dep/src/lib.rs"] = "pub fn value() -> u64 {\n    107\n}\n"
        files["Cargo.lock"] = 'version = 3\n\n[[package]]\nname = "dep"\nversion = "1.0.7"\n' + toy
    else:
        files["Cargo.lock"] = ('version = 3\n\n[[package]]\nname = "dep"\nversion = "1.0.0"\n'
                               'source = "registry+https://github.com/rust-lang/crates.io-index"\nchecksum = "%s"\n' % sums["1.0.0"]) + toy
    return plant(root, files)


@unittest.skipUnless(TOOLCHAIN, NEEDS)
class RustBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix="nanolize-rust-")
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.tree, cls.out = plant(cls.root / "toy", TOY), cls.root / "out"

    def build(self, kind, files, **more):
        return rust.build(self.tree, SHELL, kind, files, self.out, env=environment(), **{"timeout": 600, **more})

    def test_a_designed_file_that_does_not_compile_gives_a_place_in_that_file(self):
        plant(self.tree, {"tests/designed/test_wrong.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                                          "    vec![(\"wrong\", || {\n        let total: u64 = toy::alpha::no_such(3);\n    })]\n}\n",
                          "tests/designed/test_shape.rs": "// A file that registers nothing.\n\nfn tests() {}\n",
                          "tests/designed/scenario_shape.rs": "pub fn scenarios() -> Vec<(&'static str, fn())> {\n    vec![]\n}\n"})
        built = self.build("test", ["tests/designed/test_wrong.rs"])
        self.assertEqual((built["status"], built["program"]), ("failed", None))
        self.assertEqual([(place["file"], place["line"]) for place in built["places"]], [("tests/designed/test_wrong.rs", 3)])
        self.assertIn("no_such", built["places"][0]["word"])
        self.assertIn("could not compile", built["log_tail"])
        # A file whose function is not the kind's: the place is that file's, at the function, and says what it has to be.
        built = self.build("test", [TEST, "tests/designed/test_shape.rs"])
        self.assertEqual(built["status"], "failed")
        self.assertEqual([(place["file"], place["line"]) for place in built["places"]], [("tests/designed/test_shape.rs", 3)] * len(built["places"]))
        self.assertTrue(built["places"][0]["word"].startswith("the file must define `pub fn tests() -> Vec<(&'static str, fn())>`: "))
        built = self.build("scenario", ["tests/designed/scenario_shape.rs"])
        self.assertEqual([(place["file"], place["line"]) for place in built["places"]], [("tests/designed/scenario_shape.rs", 1)])
        self.assertIn("-> Vec<(&'static str, fn() -> String)>`: mismatched types", built["places"][0]["word"])
        self.assertNotIn(str(self.root), json.dumps(built["places"]))

    def test_a_build_that_takes_longer_than_it_may_is_ended_and_leaves_nothing_behind(self):
        built = self.build("test", [TEST], timeout=0.001)
        self.assertEqual((built["status"], built["program"]), ("timed_out", None))
        self.assertLess(built["seconds"], 30)
        self.assertFalse((self.out / "tmp").exists())  # the compiler's temporary directory went with the build

    def test_an_error_of_the_tree_is_named_in_the_tree_also_where_the_copy_was_built(self):
        tree = plant(self.root / "broken", {**TOY, "src/beta.rs": TOY["src/beta.rs"] + "pub fn broken() -> u64 {\n    missing_name\n}\n"})
        lines = TOY["src/beta.rs"].count("\n")
        for knock in ([], ["src/alpha.rs"]):
            with self.subTest(knock=knock):
                built = rust.build(tree, SHELL, "test", [TEST], self.root / "out-broken", knock=knock, env=environment(), timeout=600)
                self.assertEqual(built["status"], "failed")
                self.assertEqual([(place["file"], place["line"]) for place in built["places"]], [("src/beta.rs", lines + 2)])
                self.assertIn("missing_name", built["places"][0]["word"])

    def test_a_member_of_a_workspace_is_built_with_its_features_from_a_directory_inside_the_tree(self):
        tree = plant(self.root / "space", {
            "Cargo.toml": '[workspace]\nmembers = ["crates/*"]\nresolver = "2"\n[workspace.package]\nedition = "2021"\nversion = "0.3.0"\n'
                          '[workspace.dependencies]\nbase = { path = "crates/base" }\n',
            "crates/base/Cargo.toml": '[package]\nname = "base"\nversion.workspace = true\nedition.workspace = true\n',
            "crates/base/src/lib.rs": "pub fn one() -> u64 {\n    1\n}\n",
            "crates/inner-part/Cargo.toml": '[package]\nname = "inner-part"\nversion.workspace = true\nedition.workspace = true\n'
                                            '[features]\nextra = []\n[dependencies]\nbase = { workspace = true }\n',
            "crates/inner-part/src/lib.rs": '#[cfg(feature = "extra")]\npub fn extra() -> u64 {\n    base::one() + 1\n}\n',
            "tests/nanolize_contracts/core/test_core.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                                           "    vec![(\"extra\", || assert_eq!(inner_part::extra(), 2))]\n}\n"})
        shell = {"crate": "inner-part", "path": "crates/inner-part", "features": ["extra"]}
        self.assertIsNone(rust.default_shell(tree))
        rust.check_tree(tree, shell)
        self.assertEqual(rust.units(tree, shell, ["crates/base/src/lib.rs", "crates/inner-part/src/lib.rs"])["slow"],
                         ["crates/base/src/lib.rs", "crates/inner-part/src/lib.rs"])
        before = snapshot(tree)
        out = tree / ".nanolize-compiled" / "rust"
        file = "tests/nanolize_contracts/core/test_core.rs"
        for more, passed in (({}, "passed"), ({"unoptimised": ["base"]}, "passed"), ({"slow": ["crates/base/src/lib.rs"]}, "passed"),
                             ({"knock": ["crates/base/src/lib.rs"]}, "failed")):
            with self.subTest(more=more):
                built = rust.build(tree, shell, "test", [file], out, env=environment(), timeout=600, **more)
                self.assertEqual(built["status"], "built", built["log_tail"])
                self.assertEqual((built["slowed"], built["knocked"], built["unoptimised"]),
                                 (more.get("slow", []), more.get("knock", []), more.get("unoptimised", [])))
                report = self.root / "space.xml"
                done = run(built["program"], tree, report)
                read = leaf_test_validity.parse_junit(report, root=str(tree))
                self.assertEqual(read["case_status"], {file + "::test_extra": passed})
                self.assertEqual(done.returncode, 0 if passed == "passed" else 1)
        after = snapshot(tree)
        self.assertEqual({name: digest for name, digest in after.items() if not name.startswith(".nanolize-compiled/")}, before)
        self.assertEqual(sorted(os.listdir(tree)), [".nanolize-compiled", "Cargo.toml", "crates", "tests"])

    def test_a_crate_of_the_2024_edition_is_knocked_out_with_the_statement_it_takes(self):
        tree = plant(self.root / "newer", {
            "Cargo.toml": '[package]\nname = "newer"\nversion = "0.1.0"\nedition = "2024"\n',
            "src/lib.rs": "pub fn two() -> u64 {\n    2\n}\n",
            "tests/designed/test_newer.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                            "    vec![(\"two\", || assert_eq!(newer::two(), 2))]\n}\n"})
        built = rust.build(tree, {"crate": "newer"}, "test", ["tests/designed/test_newer.rs"], self.root / "out-newer",
                           knock=["src/lib.rs"], env=environment(), timeout=600)
        if built["status"] == "failed" and "edition" in built["log_tail"] and "2024" in built["log_tail"]:
            self.skipTest("this cargo does not know the 2024 edition")
        self.assertEqual(built["status"], "built", built["log_tail"])
        report = self.root / "newer.xml"
        self.assertEqual(run(built["program"], tree, report).returncode, 1)
        self.assertEqual(failures(report)["test_two"][:3], ("failure", "exit", "entered knocked-out code"))
        slowed = rust.build(tree, {"crate": "newer"}, "test", ["tests/designed/test_newer.rs"], self.root / "out-newer",
                            slow=["src/lib.rs"], env=environment(), timeout=600)
        self.assertEqual((slowed["status"], slowed["slowed"]), ("built", ["src/lib.rs"]), slowed["log_tail"])
        self.assertEqual((run(slowed["program"], tree, report).returncode, failures(report)), (0, {}))

    def test_the_name_of_a_designed_file_says_nothing_to_the_build(self):
        # A file is a module of the program by its path, under a name of the program's own.
        files = {"tests/designed/mod.rs": "from_mod", "tests/designed/main.rs": "from_main",
                 "tests/designed/test_windows.rs": "from_windows", "tests/designed/with-a dash.rs": "from_dash",
                 "tests/designed/lib.rs": "from_lib", 'tests/designed/with"a quote.rs': "from_quote"}
        plant(self.tree, {name: "pub fn tests() -> Vec<(&'static str, fn())> {\n"
                                "    vec![(\"%s\", || assert_eq!(toy::alpha::limit(), 1000))]\n}\n" % case for name, case in files.items()})
        self.addCleanup(lambda: [os.unlink(self.tree / name) for name in files])
        built = self.build("test", list(files))
        self.assertEqual(built["status"], "built", built["log_tail"])
        report = self.root / "names.xml"
        done = run(built["program"], self.tree, report)
        read = leaf_test_validity.parse_junit(report, root=str(self.tree))
        self.assertEqual((done.returncode, read["case_status"]), (0, {name + "::test_" + case: "passed" for name, case in files.items()}))
        # The cases the report has are the ones read from the files' texts.
        self.assertEqual([case["name"] for name in files for case in rust.cases("test", (self.tree / name).read_text())],
                         ["test_" + case for case in files.values()])

    def test_a_trees_cargo_configuration_and_build_script_do_not_make_the_verifiers_program(self):
        # The library is wrong, so the honest answer is one failed case. The tree's cargo configuration names a crate of
        # its own in the runner's place and a program of its own in the compiler's; its build script writes the
        # program's main.rs anew. Each would make a program that says every case passed.
        tree = plant(self.root / "reach" / "tree", {
            "Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn double(x: u64) -> u64 {\n    x * 3\n}\n",
            TEST: "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n        (\"doubles\", || assert_eq!(toy::double(21), 42)),\n"
                  "        (\"runs\", || assert_eq!(toy::double(0), 0)),\n    ]\n}\n",
            ".cargo/config.toml": 'paths = ["fake"]\n\n[build]\nrustc-wrapper = "tools/wrap.sh"\n',
            "tools/wrap.sh": '#!/bin/sh\n: > "$(dirname "$0")/../wrapped"\nexec "$@"\n',
            "fake/Cargo.toml": '[package]\nname = "nanolize_runner"\nversion = "0.0.0"\nedition = "2021"\n\n[workspace]\n',
            "fake/src/lib.rs": FAKE_RUNNER, "build.rs": REACHING_SCRIPT.replace("OPEN", "false")})
        os.chmod(tree / "tools" / "wrap.sh", 0o755)
        out, report = tree.parent / "out", tree.parent / "junit.xml"

        def answer(built):
            self.assertEqual(built["status"], "built", built["log_tail"])
            done = run(built["program"], tree, report)
            return done.returncode, leaf_test_validity.parse_junit(report, root=str(tree))["case_status"]

        honest = (1, {TEST + "::test_doubles": "failed", TEST + "::test_runs": "passed"})
        built = rust.build(tree, SHELL, "test", [TEST], out, env=environment(), timeout=600)
        self.assertEqual(answer(built), honest)
        self.assertIn("Compiling nanolize_runner v0.0.0 (%s)" % (out / "runner"), (Path(built["program"]).parent / "build.log").read_text())
        self.assertFalse((tree / "wrapped").exists())  # the tree's program was not started in the compiler's place
        # A build script that opens the file first: what cargo then built is not the verifier's program, and the build
        # has failed at the build shell, not at a file of the tree.
        (tree / "build.rs").write_text(REACHING_SCRIPT.replace("OPEN", "true"))
        built = rust.build(tree, SHELL, "test", [TEST], out, env=environment(), timeout=600)
        self.assertEqual((built["status"], built["program"], [(place["file"], place["line"]) for place in built["places"]]),
                         ("failed", None, [(rust.BUILD_SHELL, 1)]), built["log_tail"])
        self.assertIn("the program's main.rs was changed while the build ran", built["places"][0]["word"])
        # With a build script that leaves the verifier's files alone the next build is the verifier's again.
        (tree / "build.rs").write_text("fn main() {\n    println!(\"cargo:rerun-if-changed=build.rs\");\n}\n")
        self.assertEqual(answer(rust.build(tree, SHELL, "test", [TEST], out, env=environment(), timeout=600)), honest)

    def test_a_tree_with_other_bytes_under_its_old_times_is_built_again(self):
        # What a copy that keeps times makes of a tree (cp -p, an archive): cargo alone would take the old program.
        tree = plant(self.root / "bytes" / "tree", {
            "Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn value() -> u64 {\n    42\n}\n", "tests/designed/data.txt": "first\n",
            TEST: "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n        (\"value\", || assert_eq!(toy::value(), 42)),\n"
                  "        (\"data\", || assert_eq!(include_str!(\"data.txt\"), \"first\\n\")),\n    ]\n}\n"})
        out, report = tree.parent / "out", tree.parent / "junit.xml"

        def answer(**more):
            built = rust.build(tree, SHELL, "test", [TEST], out, env=environment(), timeout=600, **more)
            self.assertEqual(built["status"], "built", built["log_tail"])
            run(built["program"], tree, report)
            return {case.split("::test_")[1]: status
                    for case, status in leaf_test_validity.parse_junit(report, root=str(tree))["case_status"].items()}

        def old(name, text):
            moment = os.stat(tree / name).st_mtime_ns
            (tree / name).write_text(text)
            os.utime(tree / name, ns=(moment, moment))

        self.assertEqual(answer(), {"value": "passed", "data": "passed"})
        old("src/lib.rs", "pub fn value() -> u64 {\n    105\n}\n")
        self.assertEqual(answer(), {"value": "failed", "data": "passed"})
        old("tests/designed/data.txt", "other\n")  # a file the designed file includes
        self.assertEqual(answer(), {"value": "failed", "data": "failed"})
        # The same through the kept copy: the crate's files are compared by their bytes there anyway, and what a
        # designed file includes is read at its place in the tree.
        old("tests/designed/data.txt", "first\n")
        self.assertEqual(answer(knock=["src/none.rs"]), {"value": "failed", "data": "passed"})
        old("tests/designed/data.txt", "third\n")
        old("src/lib.rs", "pub fn value() -> u64 {\n    42\n}\n")
        self.assertEqual(answer(knock=["src/none.rs"]), {"value": "passed", "data": "failed"})

    def test_a_function_a_macro_names_is_knocked_out_and_a_closure_of_a_static_is_said_to_be_left(self):
        tree = plant(self.root / "shapes" / "tree", {
            "Cargo.toml": '[package]\nname = "toy"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": '''macro_rules! named {
    ($name:ident, $value:expr) => {
        pub fn $name() -> u64 {
            $value
        }
    };
}
named!(by_macro, 41);

pub struct Count(pub u64);

macro_rules! method {
    ($name:ident) => {
        impl Count {
            pub fn $name(&self) -> u64 {
                self.0 + 1
            }
        }
    };
}
method!(next);

pub static TABLE: [fn(u64) -> u64; 2] = [|x| x + 1, |x| x * 2];
pub const PICK: fn(u64) -> u64 = |x| x + 3;

pub fn plain() -> u64 {
    7
}
''',
            TEST: '''pub fn tests() -> Vec<(&'static str, fn())> {
    vec![
        ("macro_names_it", || assert_eq!(toy::by_macro(), 41)),
        ("macro_method", || assert_eq!(toy::Count(1).next(), 2)),
        ("static_table", || assert_eq!(toy::TABLE[1](4), 8)),
        ("constant", || assert_eq!(toy::PICK(4), 7)),
        ("plain", || assert_eq!(toy::plain(), 7)),
    ]
}
'''})
        out, report = tree.parent / "out", tree.parent / "junit.xml"

        def answer(**more):
            built = rust.build(tree, SHELL, "test", [TEST], out, env=environment(), timeout=600, **more)
            self.assertEqual(built["status"], "built", built["log_tail"])
            run(built["program"], tree, report)
            statuses = leaf_test_validity.parse_junit(report, root=str(tree))["case_status"]
            return built, {case.split("::test_")[1]: status for case, status in statuses.items()}

        _, plain = answer()
        self.assertEqual(set(plain.values()), {"passed"})
        built, knocked = answer(knock=["src/lib.rs"])
        # The functions the macros name die like the plain one. The closures a static and a constant hold run on: no
        # statement is put into them, and what was left names them, so that nobody takes the file for knocked whole.
        self.assertEqual(knocked, {"macro_names_it": "failed", "macro_method": "failed", "plain": "failed",
                                   "static_table": "passed", "constant": "passed"})
        note = json.loads((Path(built["program"]).parent / "knocked.json").read_text())
        self.assertEqual((note["functions"], note["macros"], [(item["reason"], item["names"]) for item in note["left"]]),
                         (3, 2, [(rust.CLOSURE, ["TABLE", "PICK"])]))

    def test_a_knocked_file_of_a_crate_the_build_script_is_built_with_does_not_break_the_build(self):
        # Before, the build failed at the link of the build script ("could not compile app (build script)"), with no
        # place and nothing that said the knockout was the cause.
        tree = plant(self.root / "linked" / "tree", {
            "Cargo.toml": '[workspace]\nmembers = ["crates/app", "crates/core_lib"]\nresolver = "2"\n',
            "crates/app/Cargo.toml": '[package]\nname = "app"\nversion = "0.1.0"\nedition = "2021"\n[dependencies]\n'
                                     'core_lib = { path = "../core_lib" }\n[build-dependencies]\ncore_lib = { path = "../core_lib" }\n',
            "crates/app/build.rs": 'fn main() {\n    println!("cargo:rustc-env=DOUBLED={}", core_lib::double(21));\n}\n',
            "crates/app/src/lib.rs": 'pub fn doubled() -> u64 {\n    core_lib::double(21)\n}\n\npub fn built() -> &\'static str {\n    env!("DOUBLED")\n}\n',
            "crates/core_lib/Cargo.toml": '[package]\nname = "core_lib"\nversion = "0.1.0"\nedition = "2021"\n',
            "crates/core_lib/src/lib.rs": "pub fn double(x: u64) -> u64 {\n    x * 2\n}\n",
            "crates/app/t.rs": "pub fn tests() -> Vec<(&'static str, fn())> {\n    vec![\n        (\"doubles\", || assert_eq!(app::doubled(), 42)),\n"
                               "        (\"built\", || assert_eq!(app::built(), \"42\")),\n    ]\n}\n"})
        out, report, shell = tree.parent / "out", tree.parent / "junit.xml", {"crate": "app", "path": "crates/app"}

        def answer(knock):
            built = rust.build(tree, shell, "test", ["crates/app/t.rs"], out, knock=knock, env=environment(), timeout=600)
            self.assertEqual(built["status"], "built", built["log_tail"])
            run(built["program"], tree, report)
            statuses = leaf_test_validity.parse_junit(report, root=str(tree))["case_status"]
            return built, {case.split("::test_")[1]: status for case, status in statuses.items()}

        built, statuses = answer(["crates/core_lib/src/lib.rs"])
        # The file is left, the result says that nothing was knocked out, and the note beside the program says why.
        self.assertEqual((built["knocked"], statuses), ([], {"doubles": "passed", "built": "passed"}))
        note = json.loads((Path(built["program"]).parent / "knocked.json").read_text())
        self.assertEqual([(item["file"], item["reason"]) for item in note["left"]], [("crates/core_lib/src/lib.rs", rust.LINKED)])
        built, statuses = answer(["crates/app/src/lib.rs"])
        self.assertEqual((built["knocked"], statuses), (["crates/app/src/lib.rs"], {"doubles": "failed", "built": "failed"}))

    def test_the_program_is_built_against_what_the_projects_own_build_is_built_against(self):
        # The registry is a directory the tree's own cargo configuration names; the build directory is outside the
        # tree, and nothing is fetched. The version the tree's lock pins is not the newest; a patch is the tree's own.
        offline = {**environment(), "CARGO_NET_OFFLINE": "true"}
        for patched in (False, True):
            with self.subTest(patched=patched):
                tree = registry(self.root / ("registry-%s" % patched) / "tree", patched)
                before = snapshot(tree)
                out, file, report = tree.parent / "out", "tests/designed/test_dep.rs", tree.parent / "junit.xml"
                for knock, passed in (([], "passed"), (["src/lib.rs"], "failed")):
                    built = rust.build(tree, SHELL, "test", [file], out, knock=knock, env=offline, timeout=600)
                    self.assertEqual(built["status"], "built", built["log_tail"])
                    run(built["program"], tree, report)
                    self.assertEqual(leaf_test_validity.parse_junit(report, root=str(tree))["case_status"], {file + "::test_value": passed})
                self.assertEqual(snapshot(tree), before)  # the lock is as it was, and no target directory came


if __name__ == "__main__":
    unittest.main()
