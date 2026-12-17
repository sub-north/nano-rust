// The verifier's runner of designed Rust files: one source for the three kinds of file.
//
// nanolize.compiled.rust writes this text as the library of a small crate (`nanolize_runner`) beside the
// build shells of one build directory, so that it is compiled once there. A shell's `main.rs` is written
// for one build: a module for each designed file (`#[path = "..."] mod designed_N;`), a function that
// gives the cases of the file with a given index, and `main`, which hands them to `main` here with the
// kind ("benchmark", "test" or "scenario"), the designed files as a report names them (relative to the
// tree) and the tree's absolute paths when it was built. Standard library only, and what it needs of the
// system it declares itself: a designed file's program has no dependency but the project.
//
//     <program> --report <path> [--calls <json>] [--only a,b] [--case <name>]
//               [--sample-seconds <f>] [--max-call-seconds <f>] [--case-seconds <f>]
//
// It ends with 0 when everything ran (a test: every case passed), with 1 otherwise, and with 2 for a
// command line it cannot read or a report it cannot write. It writes the report (through a temporary
// file beside it, `<report>.tmp`) and no other file that has a name.
//
// Every case runs in a process of its own: this program started again with `--case <file index>:<name>`.
//
// benchmark: the protocol and the report of benchmark_runner.py. For each case one call that is not timed,
//   then `calls` timed calls with two clocks (the seconds that passed, the processor seconds of the
//   process); `calls` from --calls (a JSON object, case by report name) or fixed as that runner fixes it.
//   The case's process tells its numbers and this one writes them: the number of calls must be the one that
//   was asked (or one the runner would fix), with that many pairs of numbers that are finite and not
//   negative; anything else is the error `invalid_record`. What a workload prints goes nowhere; one that
//   panics is recorded (`error`, type `panic`; one that ends its process `status_N` or `signal_N`) and the
//   run goes on. The report is written again after every case.
// test: every case in a process of its own.
//   A case passes when its process says that the case's function returned and then ends with success: a
//   function that ends the process itself did not finish. The report is a JUnit file, one `testcase` a
//   case (its class name the designed file, its name `test_<name>`), written again after every case. A
//   case that did not pass has a `failure` with how it ended, in the words every toolkit's program uses
//   (type `panic` with the panic's message, `exit` with `status N`, `signal` with `signal N`, `timeout`
//   with `took longer than S seconds`; in a program with knocked files an exit with status 86 is `entered
//   knocked-out code`), and with the last lines of its standard error.
// scenario: every case in a process of its own; the report is scenario_runner.py's: what the case
//   returned, or how it ended (`raised`, with the same type and message; a knocked case is `exit`, `status
//   86`), what it printed to standard output and to standard error. A text is bounded as that runner bounds
//   it, the tree's path is written `<root>` and a byte that is no UTF-8 `\xNN`.
//
// A case's process leads a process group of its own, and the group is ended when the case has ended or has
// taken longer than --case-seconds (a test, a scenario; 0 or not given: no limit): what a case leaves
// running neither outlives it nor holds this program up. On Linux the case's process is also ended by the
// system when this program ends (it asks for that signal before the case's code is loaded): a run that is
// ended from outside leaves no case spinning. What a test or a scenario prints goes to files without a name
// in the temporary directory, read when the case has ended.
//
// What a case's process tells, and what this program takes of it. The code under test runs in the case's
// process and, where a designed file's list is made, in this one. So:
// - What became of a case is told through a channel of the two processes alone (--told, which only this
//   program gives), on a descriptor that is none of the first sixty, and never through what the case
//   prints. Every record starts with a word this program made for that case alone from the system's random
//   bytes and handed over through the channel itself: it is in no command line and in no file. What comes
//   without the word is no record: a function that writes to every descriptor and leaves has ended the
//   case, and the case did not return.
// - This program reads what a record holds and writes the report itself; a benchmark's numbers are checked
//   as said above.
// - Both processes leave with `_exit`: no exit function of the tree runs after a case or after the last
//   report.
// - The times of a benchmark and of a case are read from the system by its own call (Linux on x86-64 and
//   arm64), not through the C library's function, which a symbol of the tree's can stand in for. (The
//   slowdown's own clock stays the library's, which costs a tenth: it is used on the original tree.)
// What stays, as for a test runner of any language: the code under test shares the memory of the process it
// runs in. Code that finds the word there can tell a record of its own; code that runs while the program is
// loaded can change the runner itself; a process that leaves its session outlives the run. That takes a
// program written against this runner: a stated limit, and the job reads a candidate's source for a reach
// to the verifier's names.
//
// A case's name in a report is the name its file's list gives it behind the kind's word: `bench_x`,
// `test_x`, `scenario_x`. --only names the cases to run, by those names (a test's also as
// `<file>::test_x`) or by a designed file (all its cases). --case runs one case in this process, as the
// processes of the test and scenario kinds are started; for a benchmark it is --only with one name.
//
// A knockout (nanolize.compiled.rust.knock) puts a call of `nanolize_knocked()` where every function of a
// file starts. While a case of a test or a scenario runs (in the case's process, from right before the
// case's function is called) that call writes `nanolize: knocked out` to standard error and ends the
// process with status 86: no panic, so nothing the project does with a panic keeps the case alive. What
// runs before a case (a constructor of the program, the designed file's own list of cases) runs as written.
//
// A slowdown (nanolize.compiled.rust, `build(slow=...)`) puts a value where every function of a file
// starts: making it calls `nanolize_slow_enter()`, and its end (a return, `?`, an unwind) calls
// `nanolize_slow_leave()`. The first call into the slowed files is the outermost: the steady clock is read
// when it is entered and when it is left, and `factor` times the time between is spent again, by working,
// before the call returns. A call below the outermost one only counts itself in and out. There is one count
// for the process: what another thread calls while one is inside counts as below it. Where more than a
// millisecond passed, the time is held to the processor time the process used meanwhile and never more
// than the seconds that passed, so a function that only waits is not slowed; the processor time at the
// entry is read at most every tenth of a millisecond and counted on from there by the steady clock. What
// marking an outermost call takes beyond what its own two readings of the clock see is measured once,
// when the program starts, and counted with every outermost call's time: a marked function of nanoseconds
// then takes `1 + factor` times what it takes marked with the factor 0. A spending of a twentieth of a
// millisecond or more is counted by the processor time the process uses, so that a process the machine
// keeps from running meanwhile still works all of it off; a shorter one by the steady clock alone, since
// reading the processor time is a call of the system. Its loop ends at the first reading of the clock at
// or after its end, up to one reading late: what one spending went over is taken off the next, so that
// many short calls together spend what they owe and not a reading more each. With the factor 0 everything
// is marked and measured alike and nothing is spent. The factor is the program's: its `main.rs` hands it
// over as text that is read when the program starts, so that the code of the marked functions and of what
// they call is the same for every factor.
//
// The process's processor clock is read after the calling thread's, always. In a process that has a limit
// of processor time or a timer of it, the system counts the process's time in ticks: its clock stands still
// between two of them and reads next to nothing for a call shorter than a tick. Asked for the calling
// thread's time, the system counts what that thread used up to now, into the process's time too. So a long
// call that worked is not taken for one that waited, a long spending ends when it is worked off, and a
// benchmark's processor seconds are not zero.
//
// The slowdown keeps counts of what it decided, so that a test can hold them and no clock of its own. Where
// the environment names a file (NANOLIZE_SLOW_COUNTS) when the program starts, the counts are that file:
// eight whole numbers of 64 bits in the machine's byte order, as memory the process shares with the file,
// so that they are current whenever anyone reads it, also when the process was ended. The file is made anew
// by every process that starts: it holds the counts of the process that started last. In this order:
//   0 calls    outermost calls into the slowed files (what this program measures when it starts is not
//              counted: the counts are 0 when that is done)
//   1 below    calls that were entered below an outermost one
//   2 seen     nanoseconds the outermost calls took, as counted here (after the bound by processor time)
//   3 spend    nanoseconds that were due to be spent again: for each call `factor` times what it took and
//              what marking it takes, as a whole number
//   4 held     outermost calls whose time was cut to the processor time used meanwhile (a call that waits)
//   5 read     readings of the processor's clocks when a call was entered
//   6 marking  nanoseconds: what marking an outermost call was measured to take, when the program started
//   7 factor   the program's factor times 1,000,000, rounded
// The same eight are every toolkit's. Three more are this runner's own, in a second file of the same name
// with `.rust` behind it:
//   0 long     spendings that were counted by the processor time used (0.05 ms and more)
//   1 worked   nanoseconds of processor time those spendings used, as read here: never less than was due
//   2 skipped  short spendings that needed no loop, because the ones before had gone that much over
// Without the variable the counts are kept in the same way in the program's own memory: they cost the same.
// A count is not written in one step: the outermost call is one at a time, so its counts have one writer;
// two threads that enter below it in the same instant can lose one of `below`.
#![allow(dead_code)]

use std::any::Any;
use std::io::{Read, Seek, SeekFrom, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const WORD: usize = 32; // characters of a case's word

/// What one case of a designed file is: the function its file's list names.
pub enum Run {
    Bench(Box<dyn FnMut()>),
    Test(fn()),
    Scenario(fn() -> String),
}

/// What one build's `main.rs` hands over.
pub struct Shell {
    /// "benchmark", "test" or "scenario".
    pub kind: &'static str,
    /// The designed files, as a report names them.
    pub files: &'static [&'static str],
    /// The tree's absolute paths when the program was built: written `<root>` in what a report shows.
    pub roots: &'static [&'static str],
    /// The cases of the file with this index.
    pub designed: fn(usize) -> Vec<(&'static str, Run)>,
    /// How many times the time of a call into the slowed files is spent again, as the text of a number
    /// (read when the program starts: no constant of the build); None for a program that was built without
    /// slowed files.
    pub factor: Option<&'static str>,
    /// For the file with the same index: the names of the cases its text shows, as the toolkit read them;
    /// None where it could not read the file's list.
    pub names: &'static [Option<&'static [&'static str]>],
    /// Whether files of the tree are knocked out in this program.
    pub knocked: bool,
}

static SHELL: OnceLock<Shell> = OnceLock::new();

fn shell() -> &'static Shell {
    SHELL.get().expect("nanolize_runner::main was not called")
}

fn designed(file: usize) -> Vec<(&'static str, Run)> {
    (shell().designed)(file)
}

const KNOCKED: i32 = 86; // the status of a case that entered knocked-out code, as every toolkit's program has it
// benchmark_runner.py's numbers.
const MIN_CALLS: u64 = 5;
const LONG: f64 = 0.5;
const LONG_CALLS: u64 = 3;
const TRIES: usize = 3;
const MAX_CALLS: u64 = 1000;
const SAMPLE_SECONDS: f64 = 0.2;
// scenario_runner.py's: characters kept of one text; the rest is recorded by its length and digest.
const MAX_TEXT: usize = 16 * 1024;
const MAX_NAME: usize = 150; // characters of a case's name
const SHOWN_BYTES: usize = 16 * 1024; // of a failed case's standard error, the end
const SHOWN_LINES: usize = 30;
const MAX_MESSAGE: usize = 300; // characters of a failure's message

static ARMED: AtomicI32 = AtomicI32::new(0);
static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());
static SCRATCH: AtomicI32 = AtomicI32::new(0);

/// What a knocked-out function calls first: while a case runs it does not return.
#[no_mangle]
pub extern "C" fn nanolize_knocked() {
    if ARMED.load(Ordering::SeqCst) != 0 {
        sys::say("nanolize: knocked out\n");
        sys::end_now(KNOCKED);
    }
}

// ---- the slowdown

const SLOW_LONG: u64 = 1_000_000; // nanoseconds: a call that took longer is held to the processor time used meanwhile
const SLOW_STALE: u64 = 100_000; // nanoseconds: the processor time is read at most this often when a call is entered
const SLOW_BY_PROCESSOR: u64 = 50_000; // nanoseconds: a spending from here on is counted by the processor time used
const SLOW_OVER_MOST: u64 = 1_000; // nanoseconds: more than a reading of the clock went over is the machine's doing

static SLOW_DEPTH: AtomicUsize = AtomicUsize::new(0); // the calls into the slowed files that are running
static SLOW_ENTERED: AtomicU64 = AtomicU64::new(0); // the steady clock when the outermost was entered
static SLOW_USED: AtomicU64 = AtomicU64::new(0); // the processor time then, counted on from the last reading
static SLOW_READ_AT: AtomicU64 = AtomicU64::new(0); // the steady clock at the last reading of the processor time
static SLOW_READ: AtomicU64 = AtomicU64::new(0); // what that reading was
static SLOW_FACTOR: AtomicU64 = AtomicU64::new(0); // the factor, as the bits of a float; 0.0 until the program says
static SLOW_MARKING: AtomicU64 = AtomicU64::new(0); // what marking an outermost call takes that its clocks do not see
static SLOW_OVER: AtomicU64 = AtomicU64::new(0); // what the short spendings so far went on beyond what was due
static STEADY: OnceLock<Instant> = OnceLock::new();

// The counts (the head says what each is): every toolkit's eight, and this runner's own three behind them.
const CALLS: usize = 0;
const BELOW: usize = 1;
const SEEN: usize = 2;
const SPEND: usize = 3;
const HELD: usize = 4;
const READ: usize = 5;
const MARKING: usize = 6;
const FACTOR: usize = 7;
const COUNTS: usize = 8;
const LONG_SPENDINGS: usize = 0;
const WORKED: usize = 1;
const SKIPPED: usize = 2;
const OWN_COUNTS: usize = 3;
#[allow(clippy::declare_interior_mutable_const)]
const NOTHING: AtomicI64 = AtomicI64::new(0);
static SLOW_HERE: [AtomicI64; COUNTS] = [NOTHING; COUNTS]; // where the counts are kept where no file is named
static SLOW_HERE_OWN: [AtomicI64; OWN_COUNTS] = [NOTHING; OWN_COUNTS];
static SLOW_COUNTS: AtomicPtr<AtomicI64> = AtomicPtr::new(SLOW_HERE.as_ptr() as *mut AtomicI64); // where they are kept
static SLOW_COUNTS_OWN: AtomicPtr<AtomicI64> = AtomicPtr::new(SLOW_HERE_OWN.as_ptr() as *mut AtomicI64);

/// Add `more` to the count `which` of the counts at `counts`: read and written, not in one step.
#[inline(always)]
fn counted(counts: &AtomicPtr<AtomicI64>, which: usize, more: u64) {
    let place = unsafe { &*counts.load(Ordering::Relaxed).add(which) };
    place.store(place.load(Ordering::Relaxed).wrapping_add(more as i64), Ordering::Relaxed);
}

/// The steady clock in nanoseconds, from the first time it is asked; never 0.
fn steady() -> u64 {
    STEADY.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

/// The processor time of the process, in nanoseconds. The calling thread's clock is asked first, for what
/// the asking does: where the system counts a process's time in ticks (a process with a limit or a timer
/// of processor time), it then counts what this thread used up to now, and the process's clock is current.
fn processor() -> u64 {
    sys::thread_nanos();
    sys::processor_nanos()
}

/// What a slowed function calls when it is entered: 1 for the outermost call into the slowed files, whose
/// time is taken from here; 0 for a call below it.
#[no_mangle]
pub extern "C" fn nanolize_slow_enter() -> u8 {
    if SLOW_DEPTH.fetch_add(1, Ordering::Relaxed) != 0 {
        counted(&SLOW_COUNTS, BELOW, 1);
        return 0;
    }
    let now = steady();
    let read_at = SLOW_READ_AT.load(Ordering::Relaxed);
    let used = if read_at != 0 && now.saturating_sub(read_at) <= SLOW_STALE {
        SLOW_READ.load(Ordering::Relaxed) + now.saturating_sub(read_at)
    } else {
        let used = processor();
        SLOW_READ_AT.store(now, Ordering::Relaxed);
        SLOW_READ.store(used, Ordering::Relaxed);
        counted(&SLOW_COUNTS, READ, 1);
        used
    };
    SLOW_USED.store(used, Ordering::Relaxed);
    SLOW_ENTERED.store(now, Ordering::Relaxed);
    counted(&SLOW_COUNTS, CALLS, 1);
    1
}

/// What a slowed function calls when it is left, with what its entry was told. The outermost call spends
/// `factor` times its time again, by working: a loop that reads the clock, and no sleep. A spending that is
/// long enough for the machine to take the process off the processor meanwhile goes on until that much
/// processor time is used; a short one ends with the steady clock, and what its loop went on beyond its end
/// (a reading of the clock at most) is taken off the next one.
#[no_mangle]
pub extern "C" fn nanolize_slow_leave(outer: u8) {
    if outer != 0 {
        let now = steady();
        let mut passed = now.saturating_sub(SLOW_ENTERED.load(Ordering::Relaxed));
        if passed > SLOW_LONG {
            // Long enough for the process to have been kept from running: what it computed is what counts.
            let read = processor();
            let used = read.saturating_sub(SLOW_USED.load(Ordering::Relaxed));
            SLOW_READ_AT.store(now, Ordering::Relaxed);
            SLOW_READ.store(read, Ordering::Relaxed);
            if used < passed {
                passed = used;
                counted(&SLOW_COUNTS, HELD, 1);
            }
        }
        let factor = f64::from_bits(SLOW_FACTOR.load(Ordering::Relaxed));
        let owed = (factor * (passed + SLOW_MARKING.load(Ordering::Relaxed)) as f64) as u64;
        counted(&SLOW_COUNTS, SEEN, passed);
        counted(&SLOW_COUNTS, SPEND, owed);
        if owed >= SLOW_BY_PROCESSOR {
            let begun = processor();
            let (mut left, mut read) = (owed, begun);
            while left > 0 {
                let until = steady() + left;
                while steady() < until {}
                read = processor();
                left = owed.saturating_sub(read.saturating_sub(begun));
            }
            counted(&SLOW_COUNTS_OWN, LONG_SPENDINGS, 1);
            counted(&SLOW_COUNTS_OWN, WORKED, read.saturating_sub(begun));
            // The last reading serves the next call that is entered soon.
            SLOW_READ_AT.store(steady(), Ordering::Relaxed);
            SLOW_READ.store(read, Ordering::Relaxed);
        } else if owed > 0 {
            let over = SLOW_OVER.load(Ordering::Relaxed);
            if owed > over {
                let until = now + (owed - over);
                let mut read = steady();
                while read < until {
                    read = steady();
                }
                SLOW_OVER.store((read - until).min(SLOW_OVER_MOST), Ordering::Relaxed);
            } else {
                SLOW_OVER.store(over - owed, Ordering::Relaxed);
                counted(&SLOW_COUNTS_OWN, SKIPPED, 1);
            }
        }
    }
    SLOW_DEPTH.fetch_sub(1, Ordering::Relaxed);
}

/// Before any designed code runs: measure what marking an outermost call takes that the call's own two
/// readings of the clock do not see (between one and two milliseconds), and take the program's factor.
/// Until here the factor is 0: what a constructor of the program calls is marked and not slowed. The
/// factor is read from its text here and nowhere a constant: no compiler builds the marking for one factor.
/// Only then are the counts taken to the file the environment names for them (made anew, all 0): what was
/// counted until here is this measuring and what ran before the program's main, not the run's.
fn slowdown(factor: &str) {
    let factor = match std::hint::black_box(factor).parse::<f64>() {
        Ok(factor) => std::hint::black_box(factor),
        Err(_) => refuse("the factor of the slowdown this program was built with is no number"),
    };
    const TURNS: u64 = 1000;
    let enter: extern "C" fn() -> u8 = std::hint::black_box(nanolize_slow_enter);
    let leave: extern "C" fn(u8) = std::hint::black_box(nanolize_slow_leave);
    // The least of eight rounds of each number: what else the machine does only ever adds to one.
    let (mut whole, mut seen) = (u64::MAX, u64::MAX);
    for _ in 0..8 {
        let begun = steady();
        for _ in 0..TURNS {
            leave(enter());
        }
        whole = whole.min(steady() - begun);
        let mut between = 0;
        for _ in 0..TURNS {
            let outer = enter();
            between += steady().saturating_sub(SLOW_ENTERED.load(Ordering::Relaxed));
            leave(outer);
        }
        seen = seen.min(between);
    }
    let marking = whole.saturating_sub(seen) / TURNS;
    if let Some(named) = std::env::var_os("NANOLIZE_SLOW_COUNTS").filter(|named| !named.is_empty()) {
        let mut own = named.clone();
        own.push(".rust");
        match (sys::shared(&named, COUNTS), sys::shared(&own, OWN_COUNTS)) {
            (Some(counts), Some(more)) => {
                SLOW_COUNTS.store(counts as *mut AtomicI64, Ordering::Relaxed);
                SLOW_COUNTS_OWN.store(more as *mut AtomicI64, Ordering::Relaxed);
            }
            _ => eprintln!("nanolize runner: the counts of the slowdown cannot be kept in {}", named.to_string_lossy()),
        }
    }
    counted(&SLOW_COUNTS, MARKING, marking);
    counted(&SLOW_COUNTS, FACTOR, (factor * 1e6).round().max(0.0) as u64);
    SLOW_MARKING.store(marking, Ordering::Relaxed);
    SLOW_FACTOR.store(factor.to_bits(), Ordering::Relaxed);
}

#[cfg(unix)]
mod sys {
    use std::os::raw::{c_int, c_long};

    #[repr(C)]
    struct Timespec {
        seconds: c_long,
        nanoseconds: c_long,
    }

    extern "C" {
        fn clock_gettime(clock: c_int, time: *mut Timespec) -> c_int;
        fn close(descriptor: c_int) -> c_int;
        fn write(descriptor: c_int, data: *const std::ffi::c_void, size: usize) -> isize;
        fn kill(process: c_int, signal: c_int) -> c_int;
        fn socketpair(domain: c_int, kind: c_int, protocol: c_int, ends: *mut c_int) -> c_int;
        fn fcntl(descriptor: c_int, command: c_int, ...) -> c_int;
        fn getppid() -> c_int;
        fn _exit(status: c_int) -> !;
    }

    /// End the process at once: no unwinding, no handler and no exit function of the program's.
    pub fn end_now(status: i32) -> ! {
        unsafe { _exit(status) }
    }

    const FIRST: c_int = 60; // a case's channel is none of the descriptors below this one

    /// A channel between this process and one it starts: (this end, the number of the other end, which
    /// the started process inherits). The other end is none of the first sixty descriptors, and which
    /// one it is goes by `word`: code that writes to the first descriptors does not reach it.
    pub fn channel(word: &str) -> std::io::Result<(std::fs::File, i32)> {
        use std::os::unix::io::FromRawFd;
        let mut ends: [c_int; 2] = [0; 2];
        if unsafe { socketpair(1, 1, 0, ends.as_mut_ptr()) } != 0 {
            return Err(std::io::Error::last_os_error());
        }
        let here = unsafe { std::fs::File::from_raw_fd(ends[0]) };
        let spread = word.bytes().fold(0u32, |sum, byte| sum.wrapping_mul(31).wrapping_add(byte as u32)) % 120;
        // F_SETFD FD_CLOEXEC: this end stays here. F_DUPFD: the lowest free descriptor from the given one on.
        let high = unsafe {
            fcntl(ends[0], 2, 1 as c_int);
            fcntl(ends[1], 0, FIRST + 4 + spread as c_int)
        };
        let failed = if high < 0 { Some(std::io::Error::last_os_error()) } else { None };
        unsafe {
            close(ends[1]);
        }
        match failed {
            Some(error) => Err(error),
            None => Ok((here, high)),
        }
    }

    /// An end of `channel`, by its number: in the process that made it to close it, in the one that
    /// inherited it to read and to write.
    pub fn end(descriptor: i32) -> std::fs::File {
        use std::os::unix::io::FromRawFd;
        unsafe { std::fs::File::from_raw_fd(descriptor) }
    }

    /// The system's clock `clock`, in nanoseconds, read by the system's own call and not through the C
    /// library's `clock_gettime`: a symbol of that name in the tree stands in for the library's, in the
    /// whole program. None where the call says no.
    #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "x86_64"))]
    fn system_clock(clock: c_long) -> Option<u64> {
        let mut time = Timespec { seconds: 0, nanoseconds: 0 };
        let answer: c_long;
        unsafe {
            std::arch::asm!("syscall", inlateout("rax") 228 as c_long => answer, in("rdi") clock,
                            in("rsi") &mut time as *mut Timespec, lateout("rcx") _, lateout("r11") _, options(nostack));
        }
        if answer == 0 {
            Some(time.seconds as u64 * 1_000_000_000 + time.nanoseconds as u64)
        } else {
            None
        }
    }

    #[cfg(all(any(target_os = "linux", target_os = "android"), target_arch = "aarch64"))]
    fn system_clock(clock: c_long) -> Option<u64> {
        let mut time = Timespec { seconds: 0, nanoseconds: 0 };
        let answer: c_long;
        unsafe {
            std::arch::asm!("svc 0", in("x8") 113 as c_long, inlateout("x0") clock => answer,
                            in("x1") &mut time as *mut Timespec, options(nostack));
        }
        if answer == 0 {
            Some(time.seconds as u64 * 1_000_000_000 + time.nanoseconds as u64)
        } else {
            None
        }
    }

    /// Elsewhere the C library's function is all there is.
    #[cfg(not(all(any(target_os = "linux", target_os = "android"), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    fn system_clock(clock: c_long) -> Option<u64> {
        let mut time = Timespec { seconds: 0, nanoseconds: 0 };
        if unsafe { clock_gettime(clock as c_int, &mut time) } != 0 {
            return None;
        }
        Some(time.seconds as u64 * 1_000_000_000 + time.nanoseconds as u64)
    }

    /// The steady clock, in nanoseconds (CLOCK_MONOTONIC).
    pub fn steady_nanos() -> u64 {
        let clock = if cfg!(any(target_os = "macos", target_os = "ios")) {
            6
        } else if cfg!(target_os = "freebsd") {
            4
        } else {
            1
        };
        system_clock(clock).unwrap_or(0)
    }

    /// The processor time this process has used, in nanoseconds (CLOCK_PROCESS_CPUTIME_ID).
    pub fn processor_nanos() -> u64 {
        let clock = if cfg!(any(target_os = "macos", target_os = "ios")) {
            12
        } else if cfg!(target_os = "freebsd") {
            15
        } else {
            2
        };
        system_clock(clock).unwrap_or(0)
    }

    /// The processor time the calling thread has used, in nanoseconds (CLOCK_THREAD_CPUTIME_ID).
    pub fn thread_nanos() -> u64 {
        let clock = if cfg!(any(target_os = "macos", target_os = "ios")) {
            16
        } else if cfg!(target_os = "freebsd") {
            14
        } else {
            3
        };
        system_clock(clock).unwrap_or(0)
    }

    /// The file `path`, made anew with `count` whole numbers of 64 bits that are all 0, as memory this
    /// process shares with it: what is written there is in the file at once, whatever becomes of the
    /// process. None where the file or the memory cannot be had.
    pub fn shared(path: &std::ffi::OsStr, count: usize) -> Option<*mut i64> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(address: *mut std::ffi::c_void, size: usize, protection: c_int, flags: c_int, descriptor: c_int,
                    offset: i64) -> *mut std::ffi::c_void;
        }
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(path).ok()?;
        file.set_len((count * 8) as u64).ok()?;
        // PROT_READ and PROT_WRITE, MAP_SHARED: the mapping stays when the file is closed.
        let place = unsafe { mmap(std::ptr::null_mut(), count * 8, 3, 1, file.as_raw_fd(), 0) };
        if place as isize == -1 {
            None
        } else {
            Some(place as *mut i64)
        }
    }

    /// Before the started process is this program again: it is ended by the system when the process that
    /// starts it ends (a run that is ended from outside leaves no case behind), and it does not start at
    /// all where that process is gone already. Linux alone can be asked so.
    pub fn with_its_runner(command: &mut std::process::Command) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            use std::os::unix::process::CommandExt;
            extern "C" {
                fn prctl(option: c_int, ...) -> c_int;
            }
            let runner = std::process::id() as c_int;
            unsafe {
                command.pre_exec(move || {
                    prctl(1, 9 as std::os::raw::c_ulong); // PR_SET_PDEATHSIG, SIGKILL
                    if getppid() != runner {
                        _exit(1);
                    }
                    Ok(())
                });
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            let _ = command;
        }
    }

    /// `text` on standard error, past every buffer and whatever hook the code under test set.
    pub fn say(text: &str) {
        unsafe {
            write(2, text.as_ptr() as *const std::ffi::c_void, text.len());
        }
    }

    /// End every process of the group a case's process leads.
    pub fn kill_group(process: u32) {
        unsafe {
            kill(-(process as c_int), 9);
        }
    }

    pub fn own_group(command: &mut std::process::Command) {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }

    pub fn signal(status: &std::process::ExitStatus) -> Option<i32> {
        use std::os::unix::process::ExitStatusExt;
        status.signal()
    }

    /// At most 4096 processes for this one and what it starts: a case that starts processes without end
    /// stops there. Only ever lowered, and only the soft limit.
    #[cfg(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64"))]
    pub fn limit_processes() {
        #[repr(C)]
        struct Limit {
            soft: u64,
            hard: u64,
        }
        extern "C" {
            fn getrlimit(resource: c_int, limit: *mut Limit) -> c_int;
            fn setrlimit(resource: c_int, limit: *const Limit) -> c_int;
        }
        let mut limit = Limit { soft: 0, hard: 0 };
        unsafe {
            if getrlimit(6, &mut limit) == 0 && limit.soft > limit.hard.min(4096) {
                limit.soft = limit.hard.min(4096);
                setrlimit(6, &limit);
            }
        }
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "android"), target_pointer_width = "64")))]
    pub fn limit_processes() {}

    /// No core file for this process and what it starts: a case that a signal ends (an abort, a fault)
    /// would leave one in its working directory, which is the tree, where a file that was not there
    /// before reads as a check that changed its inputs.
    #[cfg(all(any(target_os = "linux", target_os = "android", target_os = "macos"), target_pointer_width = "64"))]
    pub fn no_core_files() {
        #[repr(C)]
        struct Limit {
            soft: u64,
            hard: u64,
        }
        extern "C" {
            fn setrlimit(resource: c_int, limit: *const Limit) -> c_int;
        }
        let limit = Limit { soft: 0, hard: 0 };
        unsafe {
            setrlimit(4, &limit); // RLIMIT_CORE
        }
    }

    #[cfg(not(all(any(target_os = "linux", target_os = "android", target_os = "macos"), target_pointer_width = "64")))]
    pub fn no_core_files() {}
}

#[cfg(not(unix))]
mod sys {
    // Without the calls of a unix system: the processor's clock is the steady one, and no case can run (a
    // case's process has no channel to this one).
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

    pub fn steady_nanos() -> u64 {
        START.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
    }

    pub fn thread_nanos() -> u64 {
        steady_nanos()
    }

    pub fn shared(_path: &std::ffi::OsStr, _count: usize) -> Option<*mut i64> {
        None
    }

    pub fn processor_nanos() -> u64 {
        steady_nanos()
    }

    pub fn with_its_runner(_command: &mut std::process::Command) {}

    pub fn say(text: &str) {
        let _ = std::io::Write::write_all(&mut std::io::stderr(), text.as_bytes());
    }

    pub fn end_now(status: i32) -> ! {
        std::process::exit(status)
    }

    pub fn channel(_word: &str) -> std::io::Result<(std::fs::File, i32)> {
        Err(std::io::Error::new(std::io::ErrorKind::Other, "a case's process has no channel to this one on this system"))
    }

    pub fn end(_descriptor: i32) -> std::fs::File {
        unreachable!("no pipe was made")
    }

    pub fn kill_group(_process: u32) {}

    pub fn own_group(_command: &mut std::process::Command) {}

    pub fn signal(_status: &std::process::ExitStatus) -> Option<i32> {
        None
    }

    pub fn limit_processes() {}

    pub fn no_core_files() {}
}

fn flush() {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
}

// ---- the command line

struct Options {
    report: Option<String>,
    calls: Vec<(String, u64)>,
    only: Option<Vec<String>>,
    case: Option<String>,
    told: Option<i32>,
    sample_seconds: f64,
    max_call_seconds: Option<f64>,
    case_seconds: Option<f64>,
}

fn refuse(why: &str) -> ! {
    eprintln!("nanolize runner: {}", why);
    eprintln!(
        "usage: <program> --report <path> [--calls <json>] [--only a,b] [--case <name>] \
         [--sample-seconds <f>] [--max-call-seconds <f>] [--case-seconds <f>]"
    );
    sys::end_now(2)
}

fn seconds(name: &str, text: &str) -> f64 {
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => value,
        _ => refuse(&format!("{} takes a number of seconds", name)),
    }
}

fn options() -> Options {
    let arguments: Vec<String> = std::env::args_os().skip(1).map(|item| item.to_string_lossy().into_owned()).collect();
    let mut found = Options {
        report: None,
        calls: Vec::new(),
        only: None,
        case: None,
        told: None,
        sample_seconds: SAMPLE_SECONDS,
        max_call_seconds: None,
        case_seconds: None,
    };
    let mut at = 0;
    while at < arguments.len() {
        let name = arguments[at].as_str();
        let value = match arguments.get(at + 1) {
            Some(value) => value.as_str(),
            None => refuse(&format!("{} needs a value", name)),
        };
        match name {
            "--report" => found.report = Some(value.to_string()),
            "--calls" => found.calls = calls(value).unwrap_or_else(|why| refuse(&format!("--calls: {}", why))),
            "--only" => {
                found.only = Some(value.split(',').filter(|item| !item.is_empty()).map(str::to_string).collect())
            }
            "--case" => found.case = Some(value.to_string()),
            "--told" => {
                found.told = Some(value.parse::<i32>().unwrap_or_else(|_| refuse("--told is this program's own option")))
            }
            "--sample-seconds" => found.sample_seconds = seconds(name, value),
            "--max-call-seconds" => found.max_call_seconds = Some(seconds(name, value)),
            "--case-seconds" => found.case_seconds = Some(seconds(name, value)),
            _ => refuse(&format!("unknown option {}", name)),
        }
        at += 2;
    }
    if shell().kind == "benchmark" && found.told.is_none() {
        // A person's `--case x` of a benchmark is `--only x`: the case's own process is started by this program.
        if let Some(case) = found.case.take() {
            found.only = Some(vec![case]);
        }
    }
    found
}

/// What --calls gives: a JSON object of case names and whole numbers of calls (null: not given).
fn calls(text: &str) -> Result<Vec<(String, u64)>, String> {
    let chars: Vec<char> = text.chars().collect();
    let wrong = || -> Result<Vec<(String, u64)>, String> {
        Err("not a JSON object of case names and whole numbers".to_string())
    };
    let space = |at: &mut usize| {
        while *at < chars.len() && chars[*at].is_whitespace() {
            *at += 1;
        }
    };
    let mut found = Vec::new();
    let mut at = 0;
    space(&mut at);
    if chars.get(at) != Some(&'{') {
        return wrong();
    }
    at += 1;
    space(&mut at);
    if chars.get(at) == Some(&'}') {
        at += 1;
    } else {
        loop {
            space(&mut at);
            if chars.get(at) != Some(&'"') {
                return wrong();
            }
            at += 1;
            let mut name = String::new();
            loop {
                match chars.get(at) {
                    Some('"') => {
                        at += 1;
                        break;
                    }
                    Some('\\') => match chars.get(at + 1) {
                        Some(escaped @ ('"' | '\\' | '/')) => {
                            name.push(*escaped);
                            at += 2;
                        }
                        _ => return wrong(),
                    },
                    Some(other) => {
                        name.push(*other);
                        at += 1;
                    }
                    None => return wrong(),
                }
            }
            space(&mut at);
            if chars.get(at) != Some(&':') {
                return wrong();
            }
            at += 1;
            space(&mut at);
            let start = at;
            while at < chars.len() && chars[at].is_ascii_digit() {
                at += 1;
            }
            if at > start {
                let digits: String = chars[start..at].iter().collect();
                match digits.parse::<u64>() {
                    Ok(number) if (1..=MAX_CALLS).contains(&number) => found.push((name, number)),
                    _ => return Err(format!("the calls of {} are not between 1 and {}", name, MAX_CALLS)),
                }
            } else if chars[at..].starts_with(&['n', 'u', 'l', 'l']) {
                at += 4;
            } else {
                return wrong();
            }
            space(&mut at);
            match chars.get(at) {
                Some(',') => at += 1,
                Some('}') => {
                    at += 1;
                    break;
                }
                _ => return wrong(),
            }
        }
    }
    space(&mut at);
    if at != chars.len() {
        return wrong();
    }
    Ok(found)
}

// ---- what a report is written with

/// `text` as a JSON string, in ASCII as Python's json writes it.
fn quoted(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ' '..='~' => out.push(character),
            _ => {
                let mut units = [0u16; 2];
                for unit in character.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{:04x}", unit));
                }
            }
        }
    }
    out.push('"');
    out
}

/// A time as a JSON number: never negative, never anything but a number.
fn number(value: f64) -> String {
    if value.is_finite() && value > 0.0 {
        format!("{}", value)
    } else {
        "0.0".to_string()
    }
}

/// The report at `path` holds `text`, whole or not at all: written beside it and then put in its place.
fn write_report(path: &str, text: &str) {
    let temporary = format!("{}.tmp", path);
    if let Err(error) = std::fs::write(&temporary, text).and_then(|_| std::fs::rename(&temporary, path)) {
        eprintln!("nanolize runner: the report {} cannot be written: {}", path, error);
        sys::end_now(2);
    }
}

/// benchmark_runner.py's and scenario_runner.py's report with `cases`; `rest` is what follows them.
fn document(loaded: bool, cases: &[String], rest: &str) -> String {
    format!("{{\"schema_version\": 1, \"loaded\": {}, \"cases\": [{}]{}}}", loaded, cases.join(", "), rest)
}

fn payload_text(payload: &(dyn Any + Send)) -> String {
    if let Some(text) = payload.downcast_ref::<&str>() {
        text.to_string()
    } else if let Some(text) = payload.downcast_ref::<String>() {
        text.clone()
    } else {
        "Box<dyn Any>".to_string()
    }
}

/// The SHA-256 of `data`, in hexadecimal.
fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut state: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&(data.len() as u64).wrapping_mul(8).to_be_bytes());
    for block in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let first = h.wrapping_add(s1).wrapping_add(choice).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let second = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(first);
            d = c;
            c = b;
            b = a;
            a = first.wrapping_add(second);
        }
        for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
    state.iter().map(|word| format!("{:08x}", word)).collect()
}

/// What a stream holds, as text: a byte that is no UTF-8 is written out (`\xNN`), as scenario_runner.py
/// writes it, so that two outputs that differ in such a byte are two texts.
fn decoded(mut data: &[u8]) -> String {
    let mut text = String::with_capacity(data.len());
    loop {
        match std::str::from_utf8(data) {
            Ok(rest) => {
                text.push_str(rest);
                return text;
            }
            Err(error) => {
                let (valid, after) = data.split_at(error.valid_up_to());
                text.push_str(&String::from_utf8_lossy(valid));
                let wrong = error.error_len().unwrap_or(after.len());
                for byte in &after[..wrong] {
                    text.push_str(&format!("\\x{:02x}", byte));
                }
                data = &after[wrong..];
            }
        }
    }
}

/// The paths that are written `<root>`: the tree's as the build was given it (and its knocked copy's: what
/// the compiler wrote into the program as the places of its files), and the working directory, which the
/// system names as it resolves; the longest first.
fn roots() -> Vec<String> {
    let mut found: Vec<String> = shell().roots.iter().map(|root| root.to_string()).collect();
    found.extend(std::env::current_dir().ok().and_then(|here| here.to_str().map(str::to_string)));
    found.retain(|root| root.len() > 1);
    found.sort_by(|one, other| other.len().cmp(&one.len()).then(one.cmp(other)));
    found.dedup();
    found
}

fn rooted(mut text: String, roots: &[String]) -> String {
    for root in roots {
        if text.contains(root.as_str()) {
            text = text.replace(root.as_str(), "<root>");
        }
    }
    text
}

/// `text` as a report records it (scenario_runner.bounded): itself, or its first MAX_TEXT characters with
/// the length and the digest of the whole.
fn bounded(text: &str) -> String {
    match text.char_indices().nth(MAX_TEXT) {
        None => quoted(text),
        Some((cut, _)) => format!(
            "{{\"start\": {}, \"length\": {}, \"sha256\": {}}}",
            quoted(&text[..cut]),
            text.chars().count(),
            quoted(&sha256(text.as_bytes()))
        ),
    }
}

fn recorded(data: &[u8], roots: &[String]) -> String {
    bounded(&rooted(decoded(data), roots))
}

// ---- the cases

struct Case {
    file: usize,
    name: &'static str,
    run: Run,
}

fn identifier(name: &str) -> bool {
    let mut characters = name.chars();
    name.len() <= MAX_NAME
        && characters.next().map_or(false, |first| first == '_' || first.is_ascii_alphabetic())
        && characters.all(|other| other == '_' || other.is_ascii_alphanumeric())
}

/// The name a report has for a case.
fn report_name(name: &str) -> String {
    match shell().kind {
        "benchmark" => format!("bench_{}", name),
        "scenario" => format!("scenario_{}", name),
        _ => format!("test_{}", name),
    }
}

/// The cases of every designed file, and for a file whose list is no list of cases what is wrong with it:
/// (the file, the word a report has for it, the sentence). A name is an identifier, and it is one case's:
/// in its file for a test (a case is its file and its name there), in the whole program otherwise. And the
/// list is the one the file's text shows: a case that the text does not show as a case, or a case of the
/// text that the list lacks, makes the list no list of cases (who reads the text is told the same cases as
/// who runs the program).
fn load() -> (Vec<Case>, Vec<(usize, &'static str, String)>) {
    let (mut cases, mut wrong): (Vec<Case>, Vec<(usize, &'static str, String)>) = (Vec::new(), Vec::new());
    let (kind, files) = (shell().kind, shell().files);
    for file in 0..files.len() {
        let listed = match catch_unwind(|| designed(file)) {
            Ok(listed) => listed,
            Err(_) => {
                wrong.push((file, "panic", "its list of cases could not be made: it panicked".to_string()));
                continue;
            }
        };
        let start = cases.len();
        let mut reason = None;
        for (name, run) in listed {
            if !identifier(name) {
                reason = Some(("invalid_case_name", format!("the case name {:?} is not an identifier", name)));
            } else if cases.iter().any(|case: &Case| case.name == name && (kind != "test" || case.file == file)) {
                reason = Some(("duplicate_case_name", format!("the case name {} is given twice", name)));
            }
            if reason.is_some() {
                break;
            }
            cases.push(Case { file, name, run });
        }
        if let (None, Some(shown)) = (&reason, shell().names.get(file).copied().flatten()) {
            let got: Vec<&str> = cases[start..].iter().map(|case| case.name).collect();
            if let Some(name) = got.iter().find(|name| !shown.contains(name)) {
                reason = Some((
                    "unlisted_case",
                    format!("the case {} is not written in the file's list as a case is: `(\"name\", ...)` directly in it", name),
                ));
            } else if let Some(name) = shown.iter().find(|name| !got.contains(name)) {
                reason = Some(("missing_case", format!("the case {} of the file's text is not in the list the program got", name)));
            }
        }
        if let Some((word, sentence)) = reason {
            cases.truncate(start);
            wrong.push((file, word, sentence));
        }
    }
    for (file, _, sentence) in &wrong {
        eprintln!("nanolize runner: {}: {}", files[*file], sentence);
    }
    (cases, wrong)
}

fn selected(case: &Case, only: &Option<Vec<String>>) -> bool {
    match only {
        None => true,
        Some(names) => names.iter().any(|wanted| {
            wanted == shell().files[case.file]
                || *wanted == report_name(case.name)
                || (shell().kind == "test"
                    && *wanted == format!("{}::{}", shell().files[case.file], report_name(case.name)))
        }),
    }
}

// ---- benchmark

/// One call: (the seconds that passed, the processor seconds the process used).
fn once(run: &mut Box<dyn FnMut()>) -> (f64, f64) {
    let used = processor();
    let started = sys::steady_nanos();
    run();
    let passed = sys::steady_nanos().saturating_sub(started);
    (passed as f64 / 1e9, processor().saturating_sub(used) as f64 / 1e9)
}

/// What a benchmark case's process tells of its calls, as benchmark_runner.timed makes them: `too_slow` and
/// the seconds of the call that was, or `timed`, the number of calls and the first call's seconds, then a
/// line for each timed call: the seconds that passed and the processor seconds.
fn timed(run: &mut Box<dyn FnMut()>, given: Option<u64>, options: &Options) -> String {
    let first = once(run).0;
    if let Some(limit) = options.max_call_seconds {
        if first > limit {
            // A first call pays for what only a first call pays for: the limit is held against a second.
            let again = once(run).0;
            if again > limit {
                return format!("too_slow {}", again);
            }
        }
    }
    let calls = match given {
        Some(calls) => calls,
        None => {
            // From calls after the first, the shortest: a call that was held up says nothing about the workload.
            let tries = if first < LONG { TRIES } else { 1 };
            let single = (0..tries).map(|_| once(run).0).fold(f64::INFINITY, f64::min);
            let wanted = (options.sample_seconds / single.max(1e-9)).ceil().min(MAX_CALLS as f64) as u64;
            wanted.max(if single < LONG { MIN_CALLS } else { LONG_CALLS })
        }
    };
    let mut told = format!("timed {} {}", calls, first);
    for _ in 0..calls {
        let (passed, used) = once(run);
        told.push_str(&format!("\n{} {}", passed, used));
    }
    told
}

/// A time a case's process told: digits and a point, as a time is written. So it is a number, finite and
/// not negative: no sign, no exponent, no word.
fn told_number(text: &str) -> Option<f64> {
    if text.is_empty() || text.len() > 40 || !text.bytes().all(|byte| byte.is_ascii_digit() || byte == b'.') {
        return None;
    }
    text.parse::<f64>().ok()
}

/// The fields of a benchmark case's record from what its process told, where that is what a run of the
/// case gives: the calls that were asked (`given`), or a number the runner would fix; that many pairs of
/// numbers; `too_slow` only where a limit was given, and not below it. None otherwise.
fn timed_record(told: &[u8], given: Option<u64>, options: &Options) -> Option<String> {
    let mut lines = std::str::from_utf8(told).ok()?.split('\n');
    let head: Vec<&str> = lines.next()?.split(' ').collect();
    match head.as_slice() {
        ["too_slow", seconds] => {
            let (limit, seconds) = (options.max_call_seconds?, told_number(seconds)?);
            if seconds < limit || lines.next().is_some() {
                return None;
            }
            Some(format!("\"too_slow\": {}", number(seconds)))
        }
        ["timed", calls, first] => {
            let first = told_number(first)?;
            let calls = calls.parse::<u64>().ok().filter(|_| calls.bytes().all(|byte| byte.is_ascii_digit()))?;
            let fits = match given {
                Some(given) => calls == given,
                None => (LONG_CALLS..=MAX_CALLS).contains(&calls),
            };
            if !fits {
                return None;
            }
            let (mut passed, mut used) = (Vec::new(), Vec::new());
            for line in lines {
                let (one, other) = line.split_once(' ')?;
                passed.push(number(told_number(one)?));
                used.push(number(told_number(other)?));
            }
            if passed.len() as u64 != calls {
                return None;
            }
            Some(format!(
                "\"calls\": {}, \"seconds\": [{}], \"processor_seconds\": [{}], \"first_seconds\": {}",
                calls,
                passed.join(", "),
                used.join(", "),
                number(first)
            ))
        }
        _ => None,
    }
}

fn load_error(word: &str) -> String {
    format!(", \"error\": {{\"type\": {}, \"importing\": false}}", quoted(word))
}

fn benchmark(options: &Options, report: &str) -> i32 {
    write_report(report, &document(false, &[], ""));
    let (cases, wrong) = load();
    if let Some((_, word, _)) = wrong.first() {
        write_report(report, &document(false, &[], &load_error(word)));
        return 1;
    }
    let (mut written, mut failed) = (Vec::new(), false);
    for case in cases.iter().filter(|case| selected(case, &options.only)) {
        let name = report_name(case.name);
        let given = options.calls.iter().find(|(wanted, _)| *wanted == name).map(|(_, calls)| *calls);
        // The case's process tells; what goes into the report is read, checked and written here.
        let outcome: Result<String, (String, String)> = match started(case, options) {
            Err(why) => Err(("runner".to_string(), why)),
            Ok(ended) => match (ended.mark, ended.status) {
                (Some(b'T'), Some(status)) if status.success() => {
                    timed_record(&ended.told, given, options).ok_or_else(|| {
                        ("invalid_record".to_string(), "its process told what no run of the case gives".to_string())
                    })
                }
                (Some(b'P'), _) => Err(("panic".to_string(), bounded_words(&decoded(&ended.told)))),
                (_, Some(status)) => match status.code() {
                    Some(code) => Err((format!("status_{}", code), "its process ended before it told its times".to_string())),
                    None => Err((
                        format!("signal_{}", sys::signal(&status).unwrap_or(0)),
                        "a signal ended its process".to_string(),
                    )),
                },
                (_, None) => Err(("runner".to_string(), "the case's process could not be waited for".to_string())),
            },
        };
        let record = outcome.unwrap_or_else(|(word, sentence)| {
            failed = true;
            for line in sentence.lines() {
                eprintln!("nanolize runner: {} {}", name, line);
            }
            format!("\"error\": {{\"type\": {}, \"importing\": false}}", quoted(&word))
        });
        written.push(format!("{{\"name\": {}, {}}}", quoted(&name), record));
        write_report(report, &document(true, &written, "")); // after every case: a run that is stopped leaves what it reached
    }
    write_report(report, &document(true, &written, ", \"complete\": true"));
    if failed {
        1
    } else {
        0
    }
}

/// The words of a workload's panic as this program says them: a few lines, each of a bounded length.
fn bounded_words(text: &str) -> String {
    text.lines().take(5).map(|line| line.chars().take(MAX_MESSAGE).collect::<String>()).collect::<Vec<String>>().join("\n")
}

// ---- a case in a process of its own

/// What a case's process told through its pipe, as a thread of this one reads it.
struct Told {
    data: Vec<u8>,
    done: bool,
}

fn held(told: &Arc<Mutex<Told>>) -> std::sync::MutexGuard<'_, Told> {
    told.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Read `from` to its end in a thread of its own.
fn collect(mut from: impl Read + Send + 'static) -> Result<Arc<Mutex<Told>>, String> {
    let told = Arc::new(Mutex::new(Told { data: Vec::new(), done: false }));
    let shared = Arc::clone(&told);
    let reading = move || {
        let mut piece = vec![0u8; 64 * 1024];
        loop {
            match from.read(&mut piece) {
                Ok(0) => break,
                Ok(size) => held(&shared).data.extend_from_slice(&piece[..size]),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        held(&shared).done = true;
    };
    std::thread::Builder::new()
        .spawn(reading)
        .map_err(|error| format!("what the case's process tells cannot be read: {}", error))?;
    Ok(told)
}

/// A file without a name in the temporary directory: what a case's process writes to one of its streams.
fn scratch() -> Result<std::fs::File, String> {
    let directory = std::env::temp_dir();
    let mut last = String::new();
    for _ in 0..100 {
        let name = format!("nanolize-{}-{}", std::process::id(), SCRATCH.fetch_add(1, Ordering::SeqCst));
        let path = directory.join(name);
        match std::fs::OpenOptions::new().read(true).write(true).create_new(true).open(&path) {
            Ok(file) => {
                let _ = std::fs::remove_file(&path);
                return Ok(file);
            }
            Err(error) => last = error.to_string(),
        }
    }
    Err(format!("no file for a case's output in {}: {}", directory.display(), last))
}

/// What `file` holds: all of it, or its last `keep` bytes.
fn kept(file: &mut std::fs::File, keep: Option<u64>) -> Vec<u8> {
    let size = file.seek(SeekFrom::End(0)).unwrap_or(0);
    let from = keep.map_or(0, |keep| size.saturating_sub(keep));
    let mut data = Vec::new();
    if file.seek(SeekFrom::Start(from)).is_ok() {
        let _ = file.read_to_end(&mut data);
    }
    data
}

struct Ended {
    status: Option<ExitStatus>,
    timed_out: bool,
    seconds: f64,
    output: Vec<u8>,
    errors: Vec<u8>,
    /// What the case's process told behind the case's word: its kind (`R`, `P`, `T`) and its text. None
    /// where what came through the channel does not start with the word: no record.
    mark: Option<u8>,
    told: Vec<u8>,
}

/// What one case may take: --case-seconds; nothing, or 0, is no limit. A benchmark has its own bounds.
fn limit(options: &Options) -> Option<f64> {
    options.case_seconds.filter(|seconds| *seconds > 0.0 && shell().kind != "benchmark")
}

/// A word for one case that nobody can guess: 32 hexadecimal digits of the system's random bytes.
fn word() -> Result<String, String> {
    let mut bytes = [0u8; WORD / 2];
    std::fs::File::open("/dev/urandom")
        .and_then(|mut source| source.read_exact(&mut bytes))
        .map_err(|error| format!("no random bytes for the case's word: {}", error))?;
    Ok(bytes.iter().map(|byte| format!("{:02x}", byte)).collect())
}

/// Run `case` in a process of its own, this program started again, and wait for it. The process leads a
/// group of its own, and what is left of the group when it has ended, or when its time is over, is ended;
/// the system ends it when this program ends. A test's and a scenario's standard error goes to a file
/// without a name (so does a scenario's standard output; a test's and all a benchmark prints goes nowhere),
/// read when the case has ended: a process the case left behind holds nothing this one waits for. What it
/// tells of the case comes through a channel of the two alone, behind the word made here for this case.
fn started(case: &Case, options: &Options) -> Result<Ended, String> {
    let kind = shell().kind;
    let program = std::env::current_exe()
        .ok()
        .or_else(|| std::env::args_os().next().map(std::path::PathBuf::from))
        .ok_or_else(|| "this program's own path is not known".to_string())?;
    let mut errors = if kind == "benchmark" { None } else { Some(scratch()?) };
    let mut output = if kind == "scenario" { Some(scratch()?) } else { None };
    let word = word()?;
    let (mut channel, other) = sys::channel(&word).map_err(|error| format!("no channel for the case's process: {}", error))?;
    let mut command = Command::new(program);
    command.arg("--case").arg(format!("{}:{}", case.file, case.name)).arg("--told").arg(other.to_string());
    if kind == "benchmark" {
        // What the case's process times with: the calls that were named for it, and the bounds of this run.
        let name = report_name(case.name);
        if let Some((_, calls)) = options.calls.iter().find(|(wanted, _)| *wanted == name) {
            command.arg("--calls").arg(format!("{{{}: {}}}", quoted(&name), calls));
        }
        command.arg("--sample-seconds").arg(options.sample_seconds.to_string());
        if let Some(seconds) = options.max_call_seconds {
            command.arg("--max-call-seconds").arg(seconds.to_string());
        }
    }
    command.stdin(Stdio::null());
    command.stdout(match &output {
        Some(file) => Stdio::from(file.try_clone().map_err(|error| error.to_string())?),
        None => Stdio::null(),
    });
    command.stderr(match &errors {
        Some(file) => Stdio::from(file.try_clone().map_err(|error| error.to_string())?),
        None => Stdio::null(),
    });
    sys::own_group(&mut command);
    sys::with_its_runner(&mut command);
    let limit = limit(options);
    let begun = sys::steady_nanos();
    let passed = || sys::steady_nanos().saturating_sub(begun) as f64 / 1e9;
    // The word goes to the case's process through the channel, and nowhere else.
    let handed = channel.write_all(word.as_bytes()).is_ok();
    let spawned = command.spawn();
    drop(sys::end(other)); // the process has its own; while this one's is open the channel has no end
    let mut child = spawned.map_err(|error| format!("the case's process could not be started: {}", error))?;
    let told = collect(channel)?;
    let (mut pause, mut timed_out) = (Duration::from_micros(200), false);
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {}
            Err(_) => break None,
        }
        if limit.map_or(false, |limit| passed() > limit) {
            timed_out = true;
            sys::kill_group(child.id());
            let _ = child.kill();
            break child.wait().ok();
        }
        std::thread::sleep(pause);
        pause = (pause * 2).min(Duration::from_millis(10));
    };
    let seconds = passed();
    sys::kill_group(child.id()); // what the case left running ends with it
    // The channel ends when nothing holds it open. A process that got away from the group may: it is not
    // waited for, and what the case's own process told is there by now.
    let patience = sys::steady_nanos() + 2_000_000_000;
    while sys::steady_nanos() < patience && !held(&told).done {
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut told = std::mem::take(&mut held(&told).data);
    // A record is the case's word, a letter for what became of the case, and its text.
    let mark = if handed && told.len() > WORD && told[..WORD] == *word.as_bytes() { Some(told[WORD]) } else { None };
    told.drain(..told.len().min(WORD + 1));
    let shown = if kind == "test" { Some(SHOWN_BYTES as u64) } else { None };
    let errors = errors.as_mut().map_or_else(Vec::new, |file| kept(file, shown));
    let output = output.as_mut().map_or_else(Vec::new, |file| kept(file, None));
    Ok(Ended { status, timed_out, seconds, output, errors, mark, told })
}

/// How a case ended.
enum How<'a> {
    /// Its function returned (a scenario's: this text), and its process said so and ended with success.
    Returned(&'a [u8]),
    /// Otherwise: the word for it that every toolkit's program uses, and what it says.
    Raised(&'static str, String),
}

fn how<'a>(ended: &'a Ended, options: &Options) -> How<'a> {
    if ended.timed_out {
        return How::Raised("timeout", format!("took longer than {} seconds", limit(options).unwrap_or(0.0)));
    }
    match (ended.mark, ended.status) {
        (Some(b'R'), Some(status)) if status.success() => How::Returned(&ended.told),
        (Some(b'P'), _) => How::Raised("panic", decoded(&ended.told)),
        (_, Some(status)) => match status.code() {
            Some(code) => How::Raised("exit", format!("status {}", code)),
            None => How::Raised("signal", format!("signal {}", sys::signal(&status).unwrap_or(0))),
        },
        (_, None) => How::Raised("runner", "the case's process could not be waited for".to_string()),
    }
}

/// The process of one case (--case): the case's function is called here, armed. What became of the case is
/// told through the channel of --told, behind the case's word, which is read from the channel first: `R`
/// and the text a scenario's function returned (nothing for a test's), `T` and a benchmark's times, or `P`
/// and the message of the panic that ended it. Without --told (a person runs one case) nothing is told.
fn child(wanted: &str, options: &Options) -> i32 {
    let (file, name) = match wanted.split_once(':') {
        Some((index, name)) => match index.parse::<usize>() {
            Ok(index) => (Some(index), name),
            Err(_) => refuse("--case takes <name> or <file index>:<name>"),
        },
        None => (None, wanted),
    };
    // The channel and the case's word, before any list of the designed files is made.
    let mut channel = options.told.map(sys::end);
    let mut word = [0u8; WORD];
    if let Some(channel) = channel.as_mut() {
        if channel.read_exact(&mut word).is_err() {
            eprintln!("nanolize runner: --told is this program's own option");
            return 2;
        }
    }
    let found = (0..shell().files.len())
        .filter(|index| file.map_or(true, |wanted| wanted == *index))
        .flat_map(designed)
        .find(|(case, _)| *case == name || report_name(case) == name);
    let (listed, run) = match found {
        Some(found) => found,
        None => {
            eprintln!("nanolize runner: there is no case {}", wanted);
            return 2;
        }
    };
    let mut tell = |mark: u8, text: &str| -> bool {
        let mut data = word.to_vec();
        data.push(mark);
        data.extend_from_slice(text.as_bytes());
        match channel.as_mut() {
            Some(channel) => channel.write_all(&data).is_ok(),
            None => true,
        }
    };
    let (mark, outcome) = match run {
        Run::Test(run) => {
            // A test's panic is said by the program's own words, with its place: a designer reads them.
            ARMED.store(1, Ordering::SeqCst);
            let outcome = catch_unwind(run);
            ARMED.store(0, Ordering::SeqCst);
            (b'R', outcome.map(|_| String::new()).map_err(|payload| payload_text(&*payload)))
        }
        Run::Scenario(run) => {
            // A scenario's panic is said without its place: a rewrite of the project has other lines, and
            // what a scenario shows is compared word for word.
            std::panic::set_hook(Box::new(|info| {
                let _ = writeln!(std::io::stderr(), "panic: {}", payload_text(info.payload()));
            }));
            ARMED.store(1, Ordering::SeqCst);
            let outcome = catch_unwind(run);
            ARMED.store(0, Ordering::SeqCst);
            if let (Ok(text), None) = (&outcome, options.told) {
                println!("{}", text); // for a person who runs one case
            }
            (b'R', outcome.map_err(|payload| payload_text(&*payload)))
        }
        Run::Bench(mut run) => {
            // A workload's panic is told with its place; while it runs, nothing it prints goes anywhere.
            std::panic::set_hook(Box::new(|info| {
                let place = info.location().map(|place| format!(" at {}:{}", place.file(), place.line())).unwrap_or_default();
                let words = format!("panicked{}: {}", place, payload_text(info.payload()));
                PANICS.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push(words);
            }));
            let name = report_name(listed);
            let given = options.calls.iter().find(|(wanted, _)| *wanted == name).map(|(_, calls)| *calls);
            let outcome = catch_unwind(AssertUnwindSafe(|| timed(&mut run, given, options)));
            (b'T', outcome.map_err(|_| PANICS.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).join("\n")))
        }
    };
    flush();
    let (told, code) = match outcome {
        Ok(text) => (tell(mark, &text), 0),
        Err(words) => (tell(b'P', &words), 101),
    };
    if told {
        code
    } else {
        2
    }
}

// ---- test

fn xml(text: &str, attribute: bool) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\n' | '\t' if !attribute => out.push(character),
            '\n' | '\t' | '\r' => out.push_str(&format!("&#{};", character as u32)),
            '\u{0}'..='\u{1f}' | '\u{7f}' | '\u{fffe}' | '\u{ffff}' => {
                out.push_str(&format!("\\x{:02x}", character as u32))
            }
            _ => out.push(character),
        }
    }
    out
}

/// One case of a JUnit file. `outcome`: the element of a case that did not pass ("failure" or "error"),
/// the type of how it ended, the message and the text.
fn testcase(file: &str, name: &str, seconds: f64, outcome: &Option<(&'static str, String, String, String)>) -> String {
    let head =
        format!("  <testcase classname=\"{}\" name=\"{}\" time=\"{:.3}\"", xml(file, true), xml(name, true), seconds);
    match outcome {
        None => format!("{}/>\n", head),
        Some((tag, kind, message, text)) => format!(
            "{}><{} type=\"{}\" message=\"{}\">{}</{}></testcase>\n",
            head,
            tag,
            xml(kind, true),
            xml(message, true),
            xml(text, false),
            tag
        ),
    }
}

fn write_junit(report: &str, cases: &[String], failures: usize, errors: usize) {
    write_report(
        report,
        &format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuite name=\"nanolize\" tests=\"{}\" failures=\"{}\" \
             errors=\"{}\">\n{}</testsuite>\n",
            cases.len(),
            failures,
            errors,
            cases.concat()
        ),
    );
}

fn tests(options: &Options, report: &str) -> i32 {
    let (cases, wrong) = load();
    let roots = roots();
    let files = shell().files;
    let (mut written, mut failures, mut errors) = (Vec::new(), 0, 0);
    for (file, word, sentence) in &wrong {
        // A file whose list is no list of cases is one case that did not run, and none of its cases does.
        errors += 1;
        let outcome = Some(("error", word.to_string(), sentence.clone(), String::new()));
        written.push(testcase(files[*file], "tests()", 0.0, &outcome));
    }
    write_junit(report, &written, failures, errors);
    for case in cases.iter().filter(|case| selected(case, &options.only)) {
        let (seconds, outcome) = match started(case, options) {
            Err(why) => (0.0, Some(("error", "runner".to_string(), why, String::new()))),
            Ok(ended) => {
                let outcome = match how(&ended, options) {
                    // Only a case whose own process said that its function returned has passed.
                    How::Returned(_) => None,
                    How::Raised(kind, message) => {
                        let shown = rooted(String::from_utf8_lossy(&ended.errors).into_owned(), &roots);
                        let lines: Vec<&str> = shown.lines().collect();
                        let text = lines[lines.len().saturating_sub(SHOWN_LINES)..].join("\n");
                        // In a program without knocked files the status is a status like any other.
                        let knocked = shell().knocked
                            && kind == "exit"
                            && ended.status.and_then(|status| status.code()) == Some(KNOCKED);
                        let message = if knocked { "entered knocked-out code".to_string() } else { message };
                        let message: String = rooted(message, &roots).chars().take(MAX_MESSAGE).collect();
                        Some(("failure", kind.to_string(), message, text))
                    }
                };
                (ended.seconds, outcome)
            }
        };
        match &outcome {
            Some(("error", ..)) => errors += 1,
            Some(_) => failures += 1,
            None => {}
        }
        written.push(testcase(files[case.file], &report_name(case.name), seconds, &outcome));
        write_junit(report, &written, failures, errors); // after every case: a run that is stopped leaves what it reached
    }
    if written.is_empty() {
        // A run that held no case passed nothing: the files register none, or --only names none of them.
        eprintln!("nanolize: no test was run: the designed files register none, or --only names none of them");
        return 1;
    }
    if failures + errors > 0 {
        1
    } else {
        0
    }
}

// ---- scenario

fn raised(kind: &str, message: &str) -> String {
    format!("\"raised\": {{\"type\": {}, \"message\": {}}}", quoted(kind), message)
}

fn scenarios(options: &Options, report: &str) -> i32 {
    write_report(report, &document(false, &[], ""));
    let (cases, wrong) = load();
    if let Some((_, word, _)) = wrong.first() {
        write_report(report, &document(false, &[], &load_error(word)));
        return 1;
    }
    let roots = roots();
    let mut written = Vec::new();
    for case in cases.iter().filter(|case| selected(case, &options.only)) {
        let observed = match started(case, options) {
            Err(why) => {
                format!("{{{}, \"stdout\": \"\", \"stderr\": \"\", \"warnings\": []}}", raised("runner", &quoted(&why)))
            }
            Ok(ended) => {
                let ending = match how(&ended, options) {
                    How::Returned(text) => format!("\"returned\": {}", recorded(text, &roots)),
                    How::Raised(kind, message) => raised(kind, &recorded(message.as_bytes(), &roots)),
                };
                format!(
                    "{{{}, \"stdout\": {}, \"stderr\": {}, \"warnings\": []}}",
                    ending,
                    recorded(&ended.output, &roots),
                    recorded(&ended.errors, &roots)
                )
            }
        };
        written.push(format!(
            "{{\"name\": {}, \"observed\": {}, \"importing\": false}}",
            quoted(&report_name(case.name)),
            observed
        ));
        write_report(report, &document(true, &written, "")); // after every case
    }
    write_report(report, &document(true, &written, ", \"complete\": true"));
    0
}

/// The program: what a build's `main` calls with what it was built from. It does not return.
pub fn main(built: Shell) -> ! {
    sys::no_core_files(); // before anything of the tree runs; a case's process takes the limit over
    let _ = SHELL.set(built);
    let options = options();
    if let Some(factor) = shell().factor {
        slowdown(factor);
    }
    let code = match &options.case {
        Some(case) => child(case, &options),
        None => {
            let report = match &options.report {
                Some(report) => report.clone(),
                None => refuse("--report <path> is required"),
            };
            sys::limit_processes();
            match shell().kind {
                "benchmark" => benchmark(&options, &report),
                "test" => tests(&options, &report),
                _ => scenarios(&options, &report),
            }
        }
    };
    flush();
    sys::end_now(code) // no exit function of the tree runs after the last report
}
