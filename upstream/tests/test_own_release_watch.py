# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a check's run reads of the lent releases of the project's own packages (own_release_watch): the
recorder under a bare Node, the environment a check gets, what a result and a baseline keep, the issue of
the comparison, and that a check which is lent no release is as it was. No package is installed: the
install is the fixture of test_dependencies, a directory in the form a prepared environment has."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from nanolize import capability_verification as scoped
from nanolize import own_release_watch as watch
from nanolize import verification as legacy
from nanolize.capabilities import plan_capabilities

from test_dependencies import Fixture

NODE = shutil.which("node")
PUBLISHED = "node_modules/core-published (@fixture/core 0.9.0)"
NESTED = "node_modules/dep/node_modules/@fixture/core (@fixture/core 0.8.0)"
SPLIT = '"core-" + "published"'  # the release's name as no reading of a text finds it


@unittest.skipUnless(NODE, "node is not on PATH")
class RecorderTests(unittest.TestCase):
    """The recorder alone, started as a check's environment starts it."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="nanolize-watch-test-")
        self.addCleanup(temporary.cleanup)
        self.top = Path(temporary.name).resolve()
        self.tree, self.out = self.top / "tree", self.top / "out"
        self.release = self.tree / "node_modules/core-published"
        (self.release / "lib").mkdir(parents=True)
        (self.release / "index.js").write_text('module.exports = "released";\n')
        (self.release / "package.json").write_text('{"name": "core", "version": "0.9.0"}\n')
        (self.release / "lib/data.txt").write_text("12345\n")
        (self.tree / "node_modules/dep").mkdir()
        (self.tree / "node_modules/dep/index.js").write_text('module.exports = "a dependency";\n')
        (self.tree / "src").mkdir()
        os.symlink("../node_modules/core-published", self.tree / "src/linked")
        self.out.mkdir()

    def environment(self, told=None, options=""):
        told = json.dumps({"out": str(self.out), "releases": [str(self.release)], "root": str(self.tree),
                           "lent": [str(self.tree / "node_modules")],
                           "apart": [str(self.tree / "tests/nanolize_contracts")]}) if told is None else told
        return {"PATH": os.environ["PATH"], watch.VARIABLE: told,
                "NODE_OPTIONS": ("--require " + watch._quoted(watch.RECORDER) + " " + options).strip()}

    def node(self, argv, env=None):
        return subprocess.run([NODE, *argv], cwd=self.tree, env=self.environment() if env is None else env,
                              capture_output=True, text=True, timeout=120)

    def records(self):
        """What each process wrote. Nothing else lies in the directory: for every record the file that says
        its process started, which is empty."""
        names = sorted(os.listdir(self.out))
        found = [json.loads((self.out / name).read_text()) for name in names if name.endswith(".json")]
        self.assertEqual(sorted(name for name in names if not name.endswith(".json")), sorted(record["id"] + ".start" for record in found))
        self.assertEqual({(self.out / (record["id"] + ".start")).read_bytes() for record in found} - {b""}, set())
        return found

    def read(self, code, file=False):
        """The paths one program read of the release: of all its processes, in order."""
        for name in os.listdir(self.out):
            (self.out / name).unlink()
        if file:
            (self.tree / "src/app.js").write_text(code)
        done = self.node(["src/app.js"] if file else ["-e", code])
        self.assertEqual((done.returncode, done.stderr), (0, ""), code)
        return sorted({path for record in self.records() for path in record["read"].get("0", [])})

    def test_a_release_is_recorded_however_the_code_that_reads_it_is_written(self):
        for code, paths in (
                ("module['require'](%s)" % SPLIT, ["index.js"]),
                ("module.require.call(module, %s)" % SPLIT, ["index.js"]),
                ("require('module')['_lo' + 'ad'](%s, module)" % SPLIT, ["index.js"]),
                ("require('module').createRequire(process.cwd() + '/src/x.js')(%s)" % SPLIT, ["index.js"]),
                ("require.resolve(%s)" % SPLIT, ["index.js"]),
                ("require('fs').readFileSync('node_modules/dep/../core-' + 'published/lib/data.txt')", ["lib/data.txt"]),
                ("process.chdir('node_modules/core-' + 'published'); require('fs').readFileSync('index.js')", ["index.js"]),
                ("require('fs').readFileSync('src/linked/lib/data.txt')", ["lib/data.txt"]),  # a link in the tree
                ("require('fs').readFileSync(require('url').pathToFileURL('node_modules/core-published/index.js'))", ["index.js"]),
                ("require('fs').readFileSync(Buffer.from('node_modules/core-published/index.js'))", ["index.js"]),
                ("require('fs').promises.readFile('node_modules/core-published/index.js').then(String)", ["index.js"]),
                ("require('fs/promises').open('node_modules/core-published/index.js').then(file => file.close())", ["index.js"]),
                ("require('fs').createReadStream('node_modules/core-published/index.js').on('data', String)", ["index.js"]),
                ("require('fs').copyFileSync('node_modules/core-published/index.js', 'src/copy.js'); require('./src/copy.js')",
                 ["index.js"]),
                ("import(%s)" % SPLIT, ["index.js"]),  # a CommonJS release: the loader of ES modules asks the other one
                ("import('fs').then(fs => fs.readFileSync('node_modules/core-published/index.js'))", ["index.js"]),
        ):
            with self.subTest(code=code):
                self.assertEqual(self.read(code), paths)
        # In a file of its own: the wrapper's arguments, which hold require under no name at all.
        self.assertEqual(self.read("module.exports = arguments[1](%s);\n" % SPLIT, file=True), ["index.js"])

    def test_an_es_modules_own_import_of_a_reading_function_is_seen(self):
        (self.tree / "src/named.mjs").write_text(
            'import {readFileSync} from "node:fs";\nreadFileSync("node_modules/core-published/lib/data.txt");\n')
        self.assertEqual(self.node(["src/named.mjs"]).returncode, 0)
        self.assertEqual([record["read"] for record in self.records()], [{"0": ["lib/data.txt"]}])

    def test_a_process_that_reads_no_release_leaves_a_record_that_says_so(self):
        done = self.node(["-e", "console.log(require('dep'), require('fs').readFileSync('src/linked/../../node_modules/dep/index.js').length)"])
        self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "a dependency 33\n", ""))
        record, = self.records()
        self.assertEqual(record, {"version": 4, "id": record["id"], "pid": record["pid"], "thread": 0, "read": {}, "by": {}})
        self.assertTrue(record["id"].startswith("%d-0-" % record["pid"]))

    def test_the_first_paths_of_a_release_are_kept_and_no_more(self):
        for number in range(9):
            (self.release / ("file%d.js" % number)).write_text("")
        done = self.node(["-e", "for (let n = 0; n < 9; n++) require('fs').readFileSync('node_modules/core-published/file' + n + '.js')"])
        self.assertEqual(done.returncode, 0)
        self.assertEqual(self.records()[0]["read"], {"0": ["file0.js", "file1.js", "file2.js", "file3.js"]})

    def test_what_a_program_sees_of_node_is_as_without_the_recorder(self):
        # What a call returns and throws, the functions' own names and lengths, what promisify makes of them,
        # the modules a program finds loaded and the options it was started with.
        (self.tree / "src/look.js").write_text("""
const fs = require('fs'), util = require('util'), Module = require('module');
const seen = [];
for (const name of ['readFileSync', 'readFile', 'openSync', 'open', 'createReadStream', 'copyFile', 'symlink'])
  seen.push([name, fs[name].name, fs[name].length, typeof fs.promises[name]]);
seen.push([Module._resolveFilename.name, Module._resolveFilename.length, Module._resolveFilename('fs')]);
const {Worker} = require('worker_threads');
class Mine extends Worker {}
const made = new Mine('process.exit(0)', {eval: true});
seen.push([Worker.name, Worker.length, typeof Worker.prototype.terminate, made instanceof Worker, made instanceof Mine,
           Worker === require('node:worker_threads').Worker, process.binding.name, process.binding.length, typeof fs.statSync('src').isDirectory,
           fs.realpathSync.native.name, fs.existsSync('none'), fs.statSync.name, fs.statSync.length]);
seen.push([fs.readFileSync('node_modules/core-published/lib/data.txt', 'utf8'), fs.readFileSync === require('node:fs').readFileSync,
           fs.promises.readFile === require('fs/promises').readFile, Object.keys(require.cache).length, process.execArgv]);
for (const attempt of [() => fs.readFileSync('node_modules/core-published/none.js'), () => fs.openSync('none', 'r'),
                       () => require('./none'), () => fs.readFileSync(7.5)]) {
  try { attempt(); } catch (error) { seen.push([error.code, error.syscall, error.path, error.message.split('\\n')[0]]); }
}
util.promisify(fs.readFile)('node_modules/dep/index.js', 'utf8').then(async text => {
  seen.push([text, await util.promisify(fs.exists)('src'), (await fs.promises.readFile('src/look.js')).length]);
  fs.readFile('none.txt', error => { seen.push([error.code]); console.log(JSON.stringify(seen)); });
});
""")
        bare = subprocess.run([NODE, "src/look.js"], cwd=self.tree, env={"PATH": os.environ["PATH"]},
                              capture_output=True, text=True, timeout=120)
        watched = self.node(["src/look.js"])
        self.assertEqual((bare.returncode, bare.stderr), (0, ""))
        self.assertGreater(len(json.loads(bare.stdout)), 12)
        self.assertEqual((watched.returncode, watched.stdout, watched.stderr), (bare.returncode, bare.stdout, bare.stderr))

    def test_each_process_and_thread_of_a_program_records_for_itself(self):
        self.assertEqual(self.read('require("child_process").execFileSync(process.execPath, ["-e", "require(\'core-\' + \'published\')"])'),
                         ["index.js"])
        self.assertEqual(sorted(len(record["read"]) for record in self.records()), [0, 1])
        self.assertEqual(self.read('new (require("worker_threads").Worker)("require(\'core-\' + \'published\')", {eval: true})'),
                         ["index.js"])
        self.assertEqual(sorted((record["thread"] > 0, len(record["read"])) for record in self.records()), [(False, 0), (True, 1)])

    def test_the_test_runner_of_node_is_recorded_in_the_processes_it_starts(self):
        (self.tree / "src/one.test.js").write_text(
            "const test = require('node:test');\ntest('reads', () => { module['require'](%s); });\n" % SPLIT)
        done = self.node(["--test", "src/one.test.js"])
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn({"0": ["index.js"]}, [record["read"] for record in self.records()])

    def by(self, files, argv=("src/app.js",)):
        """Who read the release in one program, whose files are written first: the pairs of all its processes."""
        for name in os.listdir(self.out):
            (self.out / name).unlink()
        for name, text in files.items():
            (self.tree / name).parent.mkdir(parents=True, exist_ok=True)
            (self.tree / name).write_text(text)
        done = self.node(list(argv))
        self.assertEqual((done.returncode, done.stderr), (0, ""), files)
        # As a comparison decides it (_asked): the package that asked is the nearest one that is no machinery
        # of this run's.
        return sorted({(file, package) for file, package, _ in self.asked()})

    def asked(self):
        """Who read the release in the program just run, as a comparison decides it: (file, package, whether the
        package was being loaded when it asked)."""
        machinery = {name for record in self.records() for name in record.get("machinery", [])}
        return sorted(watch._asked([pair for record in self.records() for pair in record["by"].get("0", [])], machinery))

    def packages(self):
        """The packages of the install each read had between it and the file of the tree, as recorded."""
        return sorted((pair[0], tuple(pair[1])) for record in self.records() for pair in record["by"].get("0", []))

    def test_who_read_is_the_file_of_the_tree_nearest_to_the_read(self):
        release = "'core-' + 'published'"
        # A file of the tree, however it loads: by Node's loader, by fs, by code it evaluates.
        self.assertEqual(self.by({"src/app.js": "module[['re', 'quire'].join('')](%s);\n" % release}), [("src/app.js", "")])
        self.assertEqual(self.by({"src/app.js": "require('fs').readFileSync('node_modules/core-published/index.js');\n"}),
                         [("src/app.js", "")])
        self.assertEqual(self.by({"src/app.js": "eval('require(' + JSON.stringify(%s) + ')');\n" % release}), [("src/app.js", "")])
        self.assertEqual(self.by({"src/app.js": "require('./deep/inner.js');\n",
                                  "src/deep/inner.js": "new Function('load', 'load(%s)')(require);\n" % release.replace("'", "\\'")}),
                         [("src/deep/inner.js", "")])
        # A package of the install that loads the release for itself: it asked, and the file of the tree
        # that required the package is who was there. Without a file of the tree on the stack, nobody was.
        self.assertEqual(self.by({"node_modules/dep/index.js": "module.exports = require('core-published');\n",
                                  "src/app.js": "require('dep');\n"}), [("src/app.js", "dep")])
        self.assertEqual(self.by({}, argv=("-e", "require('dep')")), [("", "dep")])
        self.assertEqual(self.by({"node_modules/@scope/user/index.js": "module.exports = require('core-published');\n",
                                  "src/app.js": "require('@scope/user');\n"}), [("src/app.js", "@scope/user")])
        # A package of the install that loads by a name it is given (a loader by trade), called by a file of
        # the tree with the release's name: the package asked, and the file stood above it. A comparison tells
        # it unless that package asked for that release in the original's run.
        loader = "module.exports = (name) => require('fs').readFileSync(name[0] === '/' ? name : __dirname + '/../' + name + '/index.js', 'utf8');\n"
        self.assertEqual(self.by({"node_modules/loader/index.js": loader,
                                  "src/app.js": "require('loader')(%s);\n" % release}), [("src/app.js", "loader")])
        self.assertEqual((self.packages(), [record.get("machinery") for record in self.records()]),
                         ([("src/app.js", ("loader",))], [None]))  # it stands in one place of the stack: no machinery
        # A designed test is the verifier's, and no file of the tree: it asks as the install does.
        self.assertEqual(self.by({"tests/nanolize_contracts/leaf/one.test.js": "require('core-published');\n"},
                                 argv=("tests/nanolize_contracts/leaf/one.test.js",)), [("", "designed tests")])
        self.assertEqual(self.by({"tests/nanolize_contracts/leaf/one.test.js": "require('../../../src/app.js');\n",
                                  "src/app.js": "require(%s);\n" % release},
                                 argv=("tests/nanolize_contracts/leaf/one.test.js",)), [("src/app.js", "")])

    def test_a_read_with_nothing_of_the_tree_or_the_install_on_the_stack_says_so(self):
        # A callback that Node itself runs has no caller: the release is read, and the record says that
        # nobody was there. With a function of the tree as the callback, that file was.
        for code in ("setImmediate(require, 'core-' + 'published');\n", "Promise.resolve('core-' + 'published').then(require);\n",
                     "process.nextTick(module.require.bind(module), 'core-' + 'published');\n",
                     "setTimeout(require('fs').readFileSync, 0, 'node_modules/core-published/index.js');\n"):
            with self.subTest(code=code):
                self.assertEqual(self.by({"src/app.js": code}), [("", "")])
                self.assertEqual(self.packages(), [("", ())])
        self.assertEqual(self.by({"src/app.js": "setImmediate(() => require('core-' + 'published'));\n"}), [("src/app.js", "")])
        self.assertEqual(self.by({"src/app.js": "Promise.resolve().then(async () => { await null; require('core-' + 'published'); });\n"}),
                         [("src/app.js", "")])

    def test_what_code_can_do_to_the_stack_is_seen_or_told(self):
        release = "'core-' + 'published'"
        lists = subprocess.run([NODE, "-p", "typeof require('util').getCallSites"], capture_output=True, text=True).stdout.strip() == "function"
        # What a program sets on Error does not hide who read: no limit, a limit of nothing, a formatter of its own.
        for setting in ("Error.stackTraceLimit = 0;", "Error.prepareStackTrace = () => 'nothing';",
                        "Error.stackTraceLimit = 1; Error.prepareStackTrace = (error, sites) => sites.length;"):
            with self.subTest(setting=setting):
                self.assertEqual(self.by({"src/app.js": setting + "\n(function a() { (function b() { (function c() { require(%s); })(); })(); })();\n"
                                          % release}), [("src/app.js", "")])
        # Code without a file name (a script of vm, evaluated code) is no frame of anybody: who called it is.
        self.assertEqual(self.by({"src/app.js": "require('vm').runInThisContext('(load) => load(' + JSON.stringify(%s) + ')')(require);\n"
                                  % release}), [("src/app.js", "")])
        # Up to 200 frames are looked at. Where the file of the tree lies deeper, below frames that are
        # nobody's, the read is one with nothing on the stack, which a comparison tells.
        deep = "eval('(function down(n) { return n ? down(n - 1) : require(' + JSON.stringify(%s) + '); })')(%d);\n"
        self.assertEqual(self.by({"src/app.js": deep % (release, 50)}), [("src/app.js", "")])
        self.assertEqual(self.by({"src/app.js": deep % (release, 400)}), [("", "")])
        # Error made unchangeable: a Node that lists its frames itself does not need it. An older one cannot
        # take the stack, and its record says that a read was not looked at (the comparison: not known).
        self.assertEqual(self.by({"src/app.js": "Object.freeze(Error);\nrequire(%s);\n" % release}),
                         [("src/app.js", "")] if lists else [])
        self.assertEqual([record.get("stopped", False) for record in self.records()], [not lists])

    def test_a_read_made_while_a_stack_is_formatted_names_who_asked_for_the_stack(self):
        # A formatter of stacks runs inside the call that asks for a stack, and V8 gives no list of frames
        # from in there to a Node that has to ask Error for it: the files are read out of the stack's text.
        # A formatter that is the loader itself, bound to a name:
        self.assertEqual(self.by({"src/app.js": "Error.prepareStackTrace = require.bind(null, 'core-' + 'published');\n"
                                                "module.exports = new Error('x').stack;\n"}), [("src/app.js", "")])
        # A formatter of the install's that reads a file of the release (a source map's lookup of a frame):
        self.assertEqual(self.by({"node_modules/mapper/index.js":
                                  "Error.prepareStackTrace = function prepareStackTrace(error, sites) {\n"
                                  "  require('fs').readFileSync(__dirname + '/../core-published/index.js');\n  return 'mapped';\n};\n",
                                  "src/app.js": "require('mapper');\nif (new Error('x').stack !== 'mapped') throw new Error('not mapped');\n"}),
                         [("src/app.js", "mapper")])
        self.assertEqual([record.get("stopped") for record in self.records()], [None])

    def test_the_recorders_own_functions_are_nobody_wherever_its_file_lies(self):
        # Its file inside the tree (a tree that holds the temporary directory), and named by a path that is
        # not its real one (a directory reached through a link): its frames are still its own, and a worker
        # thread that is given the process's environment is still one with the recorder.
        (self.tree / "tools").mkdir()
        shutil.copy(watch.RECORDER, self.tree / "tools/recorder.cjs")
        os.symlink("tools", self.tree / "linked-tools")
        named = str(self.tree / "linked-tools/recorder.cjs")
        told = json.loads(self.environment()[watch.VARIABLE])
        env = {"PATH": os.environ["PATH"], watch.VARIABLE: json.dumps({**told, "recorder": named}),
               "NODE_OPTIONS": "--require " + watch._quoted(named)}
        done = self.node(["-e", "require('core-' + 'published'); new (require('worker_threads').Worker)('1', {eval: true, env: {...process.env}})"], env)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual(sorted((record["thread"], record["by"], record.get("apart")) for record in self.records()),
                         [(0, {"0": [["", [], []]]}, None), (1, {}, None)])

    def test_a_package_that_is_being_loaded_asks_for_itself_and_one_whose_function_is_called_for_who_called(self):
        # Review round3-a, W1. A package of the install that loads the release it depends on does so while it
        # is being loaded: behind its frames stands the loader of modules. One whose function is handed a
        # loader and calls it (a formatter's plugin) has the file of the tree behind it.
        files = {"node_modules/format/index.js":
                 "require('core-published');\nexports.format = (value, plugins) => plugins.map((plugin) => plugin.test(value));\n",
                 "src/app.js": "require('format');\n"}
        self.assertEqual((self.by(files), self.asked()), ([("src/app.js", "format")], [("src/app.js", "format", True)]))
        self.assertEqual(self.packages(), [("src/app.js", ("format",))])
        self.assertEqual([record["by"]["0"] for record in self.records()], [[["src/app.js", ["format"], [":"]]]])
        plugin = ("const format = require('format');\nconst load = module.constructor['_lo' + 'ad'];\n"
                  "format.format(1, [{test: load.bind(null, process.cwd() + '/node_modules/core-published/lib/../index.js', module)}]);\n")
        self.assertEqual(self.by({"node_modules/format/index.js": files["node_modules/format/index.js"].replace("require('core-published');\n", ""),
                                  "src/app.js": plugin}), [("src/app.js", "format")])
        self.assertEqual((self.asked(), [record["by"]["0"] for record in self.records()]),
                         ([("src/app.js", "format", False)], [[["src/app.js", ["format"], ["/"]]]]))
        # Called from a callback that Node runs, nothing stands behind the package: it is not being loaded.
        self.assertEqual(self.by({"src/app.js": plugin.replace("format.format(1, [", "setImmediate(format.format, 1, [").replace("}]);", "}]);")}),
                         [("", "format")])
        self.assertEqual(self.asked(), [("", "format", False)])

    def test_a_program_that_is_started_is_recorded_with_who_started_it(self):
        # Review round3-a, M1: a program that is no Node reads what it likes out of sight. Each of Node's
        # functions that start one is stood in for.
        def started(files, argv=("src/app.js",)):
            self.by(files, argv)
            return sorted(tuple(tuple(part) if isinstance(part, list) else part for part in item)
                          for record in self.records() for item in record.get("started", []))
        copy = "cp -r node_modules/core-published/. src/impl"
        self.assertEqual(started({"src/app.js": "require('child_process').execSync(%r);\nmodule.exports = require('./impl');\n" % copy}),
                         [("cp", "src/app.js", (), (), 1)])
        self.assertEqual((self.tree / "src/impl/index.js").read_text(), 'module.exports = "released";\n')  # and it ran as it was asked
        for call, program, names in (
                ("execFileSync('true', ['node_modules'])", "true", 1), ("spawnSync('/bin/true', [], {cwd: 'node_modules/dep'})", "true", 1),
                ("spawnSync('true && true', {shell: true})", "true", 0), ("spawn('true', ['x']).on('exit', () => {})", "true", 0),
                ("execFile('true', () => {})", "true", 0), ("exec('\"true\" node_modules/x', () => {})", "true", 1),
                ("execSync('true ' + process.cwd() + '/node_modules')", "true", 1), ("fork('src/none.js', [], {silent: true}).on('error', () => {})", "node", 0)):
            with self.subTest(call=call):
                self.assertEqual(started({"src/app.js": "require('child_process').%s;\n" % call}), [(program, "src/app.js", (), (), names)])
        # Through a package of the install that starts programs, and through Node's hand-out of its modules.
        files = {"node_modules/runs/index.js": "module.exports = (file, given) => require('child_process').spawnSync(file, given);\n",
                 "src/app.js": "require('runs')('true', ['node_modules/core-' + 'published']);\n"}
        self.assertEqual(started(files), [("true", "src/app.js", ("runs",), ("/",), 1)])
        if hasattr_builtin := subprocess.run([NODE, "-p", "typeof process.getBuiltinModule"], capture_output=True, text=True).stdout.strip() == "function":
            self.assertEqual(started({"src/app.js": "process.getBuiltinModule('child_process').execSync('true');\n"}),
                             [("true", "src/app.js", (), (), 0)])
        self.assertIsNotNone(hasattr_builtin)
        # What the install starts for itself, and a start from a callback that Node runs.
        self.assertEqual(started({}, argv=("-e", "require('runs')('true', [])")), [("true", "", ("runs",), ("",), 0)])
        self.assertEqual(started({"src/app.js": "setImmediate(require('child_process').execSync, 'true');\n"}), [("true", "", (), (), 0)])
        # A program started the same way is said once, and what the functions give back is as without.
        look = ("const child = require('child_process');\nconst seen = [];\n"
                "for (const name of ['spawn', 'spawnSync', 'exec', 'execSync', 'execFile', 'execFileSync', 'fork'])"
                " seen.push([name, child[name].name, child[name].length, typeof child[name]]);\n"
                "for (let n = 0; n < 3; n++) seen.push(child.execSync('echo one').toString(), child.spawnSync('none-such').error.code);\n"
                "try { child.execSync('exit 3', {stdio: 'ignore'}); } catch (error) { seen.push(error.status); }\n"
                "seen.push(typeof require('util').promisify(child.exec), typeof require('util').promisify(child.execFile));\n"
                "require('util').promisify(child.exec)('echo two').then((out) => { seen.push(out.stdout); console.log(JSON.stringify(seen)); });\n")
        (self.tree / "src/look.js").write_text(look)
        bare = subprocess.run([NODE, "src/look.js"], cwd=self.tree, env={"PATH": os.environ["PATH"]}, capture_output=True, text=True)
        self.assertEqual((bare.returncode, bare.stderr, json.loads(bare.stdout)[-1]), (0, "", "two\n"))
        for name in os.listdir(self.out):
            (self.out / name).unlink()
        watched = self.node(["src/look.js"])
        self.assertEqual((watched.returncode, watched.stdout, watched.stderr), (0, bare.stdout, ""))
        self.assertEqual(sorted(item[0] for record in self.records() for item in record.get("started", [])), ["echo", "exit", "none-such"])

    def test_a_process_that_is_killed_at_its_start_is_no_process_without_a_record(self):
        # Review round3-a, M3: the file that says a process started was written before its first record, so a
        # child killed between the two was one that "started and left no record", by chance. A check that starts
        # children and kills each at once, many times: whatever is left, each start has its record.
        code = ("const {spawn} = require('child_process'); let left = 60;\n"
                "const go = () => { if (left <= 0) return; left--; const child = spawn(process.execPath, ['-e', 'setTimeout(() => {}, 5000)']);\n"
                "  setTimeout(() => { child.kill('SIGKILL'); child.on('exit', go); }, Math.floor(Math.random() * 90)); };\n"
                "go(); go(); go();\n")
        for _ in range(2):
            for name in os.listdir(self.out):
                (self.out / name).unlink()
            self.assertEqual(self.node(["-e", code]).returncode, 0)
            names = os.listdir(self.out)
            starts = {name[:-len(".start")] for name in names if name.endswith(".start")}
            records = {name[:-len(".json")] for name in names if name.endswith(".json")}
            self.assertLessEqual(starts, records)
            self.assertGreater(len(records), 8)  # some of the children did come to their first record

    def test_a_kill_at_any_moment_of_the_first_write_leaves_no_start_without_a_record(self):
        # The same, at the two moments that matter, by a file that is loaded before the recorder and ends the
        # process inside the recorder's own write: when the first record gets its name, and when the file that
        # says there is a record is written.
        stub = self.top / "kill.cjs"
        for moment, left in (("fs.renameSync = () => process.kill(process.pid, 'SIGKILL');", ["part"]),
                             ("const write = fs.writeFileSync; fs.writeFileSync = function (file) {"
                              " if (String(file).endsWith('.start')) process.kill(process.pid, 'SIGKILL');"
                              " return write.apply(this, arguments); };", ["json"])):
            with self.subTest(left=left):
                for name in os.listdir(self.out):
                    (self.out / name).unlink()
                stub.write_text("const fs = require('fs');\n" + moment + "\n")
                env = self.environment()
                env["NODE_OPTIONS"] = "--require " + watch._quoted(stub) + " " + env["NODE_OPTIONS"]
                self.assertEqual(self.node(["-e", "require('core-published')"], env).returncode, -9)
                self.assertEqual([name.rpartition(".")[2] for name in os.listdir(self.out)], left)
                (said,) = [json.loads((self.out / name).read_text()) for name in os.listdir(self.out)]
                self.assertEqual(said["read"], {})  # whole, and of a process that had run nothing yet

    def test_a_path_that_goes_up_after_a_link_is_read_where_the_file_system_leads(self):
        # Review round2-b, W2: after a link, ".." leads to the directory above what the link points at. By its
        # text the path below is src/dep-or-not/..: outside every release, and not there.
        os.symlink("../node_modules/dep", self.tree / "src/l")
        self.assertEqual(self.read("require('fs').readFileSync(__dirname + '/l/../core-published/lib/data.txt')", file=True), ["lib/data.txt"])
        self.assertEqual(self.read("require('fs').readFileSync('src/l/../core-published/index.js')"), ["index.js"])
        # Not there, a path that goes up is asked for all the same, as its text reads.
        self.assertEqual(self.read("try { require('fs').readFileSync('node_modules/dep/../core-published/none.js') } catch (e) {}"), ["none.js"])
        # A link the run makes itself is read through where it really stands: here below a directory that is a
        # link, so that the link's text leads somewhere else than its own path says.
        (self.tree / "deep/down").mkdir(parents=True)
        os.symlink("deep/down", self.tree / "flat")
        made = ("const fs = require('fs'); fs.symlinkSync('../../node_modules/core-published', 'flat/made');"
                "fs.readFileSync('flat/made/lib/data.txt')")
        self.assertEqual(self.read(made), ["", "lib/data.txt"])
        # And a path that goes up by its text into a release, but not by the file system, is no read of it.
        os.symlink("/", self.tree / "src/root")
        self.assertEqual(self.read("try { require('fs').readFileSync('src/root/../node_modules/core-published/index.js') } catch (e) {}"), [])

    def test_a_record_that_the_checks_own_code_gets_in_the_way_of_says_so(self):
        # Review round2-b, W3. The process finds its own record, and makes a directory where the next state of
        # it is written: the record goes to another place, and says that a write failed.
        own = ("const fs = require('fs'), out = JSON.parse(process.env.%s).out;"
               "const mine = fs.readdirSync(out).filter((name) => name.startsWith(process.pid + '-') && name.endsWith('.json'));" % watch.VARIABLE)
        done = self.node(["-e", own + "mine.forEach((name) => fs.mkdirSync(out + '/' + name.slice(0, -5) + '.part'));"
                                      "require('core-' + 'published')"])
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        names = sorted(os.listdir(self.out))
        whole = [json.loads((self.out / name).read_text()) for name in names if name.endswith(".json")]
        self.assertEqual(sorted(((record["read"], record.get("failed")) for record in whole), key=lambda item: len(item[0])),
                         [({}, None), ({"0": ["index.js"]}, True)])
        self.assertEqual(len({record["id"] for record in whole}), 1)  # one process, said twice
        self.assertEqual([name.rpartition(".")[2] for name in names], ["json", "part", "start", "json"])
        # A process that removes its record has still started: the file that says so is another one.
        for name in names:
            path = self.out / name
            path.rmdir() if path.is_dir() else path.unlink()
        self.assertEqual(self.node(["-e", own + "require('core-' + 'published'); mine.forEach((name) => fs.unlinkSync(out + '/' + name))"]).returncode, 0)
        self.assertEqual([name.rpartition(".")[2] for name in sorted(os.listdir(self.out))], ["start"])

    def test_a_module_that_a_runners_own_cache_serves_is_seen_where_the_runner_looks_at_its_file(self):
        # A test runner with a module system of its own, as Jest's: it reads a file once and keeps the
        # source, and looks at the file (its cache's key) for every module it is asked for. A dependency of
        # the runner's loads the release first; the file of the tree that asks for it next reads no file.
        files = {"node_modules/runner/index.js": """
const fs = require('fs'), path = require('path'), vm = require('vm');
const sources = new Map();
function load(file) {
  fs.statSync(file);
  if (!sources.has(file)) sources.set(file, fs.readFileSync(file, 'utf8'));
  const module = {exports: {}};
  const need = (name) => load(name.startsWith('.') ? path.resolve(path.dirname(file), name) : path.join(process.cwd(), 'node_modules', name, 'index.js'));
  vm.runInThisContext('(function (module, exports, require) {' + sources.get(file) + '\\n})', {filename: file})(module, module.exports, need);
  return module.exports;
}
module.exports = load;
""",
                 "node_modules/inner/index.js": "module.exports = require('core-published');\n",
                 "src/util.js": "exports.util = 1;\n",
                 "src/app.js": "require('./util.js');\nmodule.exports = require('core-' + 'published');\n"}
        program = "const load = require('runner'); load(process.cwd() + '/node_modules/inner/index.js'); %s"
        # The runner's frames stand between every two modules it loads: in two places of the stack above the
        # read, with the module that asked between them. That makes it machinery, and who it read for is who
        # asked: its dependency for itself, and the file of the tree for itself.
        self.assertEqual(self.by(files, argv=("-e", program % "")), [("", "inner")])
        self.assertEqual((self.packages(), [record.get("machinery") for record in self.records()]),
                         ([("", ("runner", "inner"))], [["runner"]]))
        # Behind the dependency stands the runner that loads it: it asked while it was being loaded.
        self.assertEqual((self.asked(), [record["by"]["0"] for record in self.records()]),
                         ([("", "inner", True)], [[["", ["runner", "inner"], ["inner", "runner"]]]]))
        self.assertEqual(self.by({}, argv=("-e", program % "console.log(load(process.cwd() + '/src/app.js'))")),
                         [("", "inner"), ("src/app.js", "")])
        self.assertEqual((self.packages(), [record.get("machinery") for record in self.records()]),
                         ([("", ("runner", "inner")), ("src/app.js", ("runner",))], [["runner"]]))
        # A package with two modules of its own on the stack stands in two places, and is still no machinery:
        # the runner stands in three. (A formatter's plugin that loads the release, required by the formatter's
        # entry: with "two places" as the rule, the formatter was passed over and the read charged further up.)
        self.assertEqual(self.by({"node_modules/inner/index.js": "module.exports = require('./second.js');\n",
                                  "node_modules/inner/second.js": "module.exports = require('core-published');\n"},
                                 argv=("-e", program % "")), [("", "inner")])
        self.assertEqual([record.get("machinery") for record in self.records()], [["runner"]])
        # Two packages that call each other stand in as many places as each other: neither is a module system.
        each = "module.exports = (left, then) => left ? require('%s')(left - 1, then) : then();\n"
        self.assertEqual(self.by({"node_modules/ping/index.js": each % "pong", "node_modules/pong/index.js": each % "ping",
                                  "src/app.js": "require('ping')(3, () => require('fs').readFileSync('node_modules/core-published/index.js'));\n"}),
                         [("src/app.js", "")])
        self.assertEqual([record.get("machinery") for record in self.records()], [None])
        # What the install looks at for itself is no read: only the runner's own dependency read the release.
        self.assertEqual(self.by({}, argv=("-e", "require('fs').statSync('node_modules/core-published/index.js');"
                                                 "require('fs').existsSync(process.cwd() + '/node_modules/core-published');"
                                                 "require('fs').realpathSync.native(process.cwd() + '/node_modules/core-published')")), [])
        self.assertEqual([record["read"] for record in self.records()], [{}])

    def test_looking_at_who_read_leaves_the_programs_own_error_settings_as_they_were(self):
        (self.tree / "src/app.js").write_text("""
const mine = (error, sites) => 'mine';
const seen = [Object.getOwnPropertyNames(Error).sort().join()];
require('core-' + 'published');
seen.push(Object.getOwnPropertyNames(Error).sort().join(), new Error('x').stack.split('\\n').length);
Error.prepareStackTrace = mine; Error.stackTraceLimit = 3;
require('fs').readFileSync('node_modules/core-published/lib/data.txt');
seen.push(Error.prepareStackTrace === mine, Error.stackTraceLimit, new Error('x').stack);
delete Error.stackTraceLimit; delete Error.prepareStackTrace;
let asked = 0;
Object.defineProperty(Error, 'prepareStackTrace', {configurable: true, get() { asked++; return undefined; }, set() { asked += 100; }});
require('fs').readFileSync('node_modules/core-published/package.json');
seen.push(asked, 'stackTraceLimit' in Error);
console.log(JSON.stringify(seen));
""")
        bare = subprocess.run([NODE, "src/app.js"], cwd=self.tree, env={"PATH": os.environ["PATH"]}, capture_output=True, text=True)
        watched = self.node(["src/app.js"])
        self.assertEqual((bare.returncode, bare.stderr), (0, ""))
        self.assertEqual(json.loads(bare.stdout)[3:], [True, 3, "mine", 0, False])
        self.assertEqual((watched.returncode, watched.stdout, watched.stderr), (0, bare.stdout, ""))
        # A Node that lists the frames itself (22.9 and later) needs nothing of Error, and looks at every read.
        # An older one looked at the reads before the program made the setting an accessor and not at the one
        # after it, and its record says that not every read was looked at.
        lists = subprocess.run([NODE, "-p", "typeof require('util').getCallSites"], capture_output=True, text=True).stdout.strip()
        self.assertEqual((self.records()[0]["by"], self.records()[0].get("stopped", False)),
                         ({"0": [["src/app.js", [], []]]}, lists != "function"))
        self.assertEqual(self.records()[0]["read"], {"0": ["index.js", "lib/data.txt", "package.json"]})

    def test_what_a_process_does_out_of_the_recorders_sight_is_recorded_as_done(self):
        # Node's internal functions, which read a file below everything that is stood in for.
        done = self.node(["-e", "process.binding('fs'); process.binding('fs'); process.binding('constants')"])
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertEqual([record.get("internals") for record in self.records()], [["fs", "constants"]])
        # A worker thread with an environment of its own takes its options from that: without the recorder
        # in it the thread runs unrecorded, and the thread that started it says that it did. One that is
        # given the process's environment, or none, records for itself.
        for name in os.listdir(self.out):
            (self.out / name).unlink()
        worker = "new (require('worker_threads').Worker)(\"require('core-' + 'published')\", {eval: true, %s})"
        self.assertEqual(self.node(["-e", worker % "env: {}"]).returncode, 0)
        self.assertEqual([(record["thread"], record["read"], record.get("apart")) for record in self.records()], [(0, {}, True)])
        for options in ("env: process.env", "env: require('worker_threads').SHARE_ENV", "execArgv: []"):
            for name in os.listdir(self.out):
                (self.out / name).unlink()
            self.assertEqual(self.node(["-e", worker % options]).returncode, 0)
            self.assertEqual(sorted((record["thread"] > 0, len(record["read"]), record.get("apart")) for record in self.records()),
                             [(False, 0, None), (True, 1, None)], options)

    def test_a_process_that_a_signal_ends_has_left_what_it_read(self):
        done = self.node(["-e", "require(%s); process.kill(process.pid, 'SIGKILL')" % SPLIT])
        self.assertEqual(done.returncode, -9)
        self.assertEqual([record["read"] for record in self.records()], [{"0": ["index.js"]}])

    def test_a_recorder_that_cannot_work_leaves_the_program_alone(self):
        code = "console.log(require(%s), require('fs').readFileSync('node_modules/core-published/lib/data.txt', 'utf8').trim())" % SPLIT
        for told in ("", "no JSON", "[]", '{"out": 7, "releases": []}', json.dumps({"out": str(self.out), "releases": "x"}),
                     json.dumps({"out": str(self.out), "releases": [None, 7, ""]}),
                     json.dumps({"out": str(self.top / "not there"), "releases": [str(self.release)]}),
                     json.dumps({"out": str(self.release / "index.js"), "releases": [str(self.release)]})):
            with self.subTest(told=told):
                done = self.node(["-e", code], self.environment(told))
                self.assertEqual((done.returncode, done.stdout, done.stderr), (0, "released 12345\n", ""))
        self.assertEqual(os.listdir(self.out), [])

    def test_code_that_replaces_what_the_recorder_uses_does_not_stop_it(self):
        # The check's own code may replace a function for its own reasons (a test's mock of fs): the recorder
        # took what it needs before any of it ran.
        code = ("const fs = require('fs'); fs.writeFileSync = fs.renameSync = () => { throw new Error('mocked'); };"
                "JSON.stringify = () => 'mocked'; Reflect.apply = () => 'mocked'; require(%s)" % SPLIT)
        self.assertEqual(self.read(code), ["index.js"])


class Lent(Fixture):
    """The install of test_dependencies with its two releases, which export what the tree's own source does."""

    def setUp(self):
        super().setUp()
        self.release()
        for place in ("core-published", "dep/node_modules/@fixture/core"):
            (self.install / place / "index.js").write_text("exports.twice = (value) => value * 2;\n")
        (self.root / "src/app.js").write_text("exports.twice = (value) => value + value;\n")
        self.commit("a CommonJS source file")

    def commit(self, said):
        for argv in (["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.test", "commit", "-qm", said]):
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)

    def node_check(self, code, **more):
        return legacy._checks([{"name": "runs", "argv": [NODE, "-e", code], "compare": "output",
                                "dependencies": [self.entry], **more}])[0]


class EnvironmentTests(Lent):
    def test_a_check_that_is_lent_a_release_is_told_beside_what_it_says_itself(self):
        check = self.node_check("1")
        made = watch.begin(self.root, check, {"NODE_OPTIONS": "--max-old-space-size=64", "OTHER": "kept"})
        self.addCleanup(made.close)
        recorder = Path(made.directory, "node_modules/own-release-watch/recorder.cjs")
        self.assertEqual(made.environment["NODE_OPTIONS"], '--require "%s" --max-old-space-size=64' % recorder)
        self.assertEqual(made.environment["OTHER"], "kept")
        self.assertEqual(json.loads(made.environment[watch.VARIABLE]),
                         {"out": str(Path(made.directory, "records")),
                          "releases": [str(self.root / "node_modules/core-published"),
                                       str(self.root / "node_modules/dep/node_modules/@fixture/core")],
                          "root": str(self.root), "lent": [str(self.root / "node_modules")],
                          "apart": [str(self.root / "tests/nanolize_contracts")], "recorder": str(recorder)})
        self.assertEqual(recorder.read_bytes(), watch.RECORDER.read_bytes())
        self.assertFalse(Path(made.directory).is_relative_to(self.root))  # outside the tree, where its reports are
        # Without an option of its own the check has the recorder's alone, and a path with a space or a
        # quote in it is one word of the options.
        alone = watch.begin(self.root, check, {})
        self.addCleanup(alone.close)
        self.assertEqual(alone.environment["NODE_OPTIONS"], '--require "%s"' % Path(alone.directory, *watch.PLACED))
        self.assertEqual(watch._quoted('/a b/it"s\\x'), '"/a b/it\\"s\\\\x"')
        # No process ran: no record, and the directory goes with the reading.
        self.assertEqual(made.read(), {"processes": 0, "releases": [], "paths": {}})
        self.assertFalse(Path(made.directory).exists())

    def test_the_recorder_is_part_of_the_package(self):
        import tomllib
        declared = tomllib.loads(Path(__file__).resolve().parents[1].joinpath("pyproject.toml").read_text())
        self.assertIn(watch.RECORDER.name, declared["tool"]["setuptools"]["package-data"]["nanolize"])
        self.assertTrue(watch.RECORDER.is_file())

    def test_a_check_that_is_lent_no_release_is_as_it_was(self):
        # A project that lends nothing (Python, Go), and an install that holds no release of the project's
        # own: no watch is made, nothing is added to the environment, and the result has no field.
        # Node's own variables (NODE_OPTIONS is the one a watch sets) and the watch's own: a variable that only
        # has NODE in its name is neither (a scheduler names its machines so: SLURM_NODELIST and thirteen more
        # where the checks run on a compute node), and the watch neither sets nor records such a name.
        shows = [sys.executable, "-B", "-c",
                 "import os; print(sorted(name for name in os.environ if name.startswith('NODE_') or 'NANOLIZE_OWN' in name))"]
        nothing = legacy._checks([{"name": "runs", "argv": shows, "compare": "output"}])[0]
        for place in ("core-published", "dep/node_modules/@fixture/core"):
            shutil.rmtree(self.install / place)
        without = {**nothing, "dependencies": [self.entry]}
        for check in (nothing, without):
            with self.subTest(lent="dependencies" in check):
                self.assertIsNone(watch.begin(self.root, check, {}))
                with patch.object(watch, "Watch", side_effect=AssertionError("no watch is made")), \
                        patch.dict(os.environ):
                    for name in [name for name in os.environ if name.startswith("NODE_")]:
                        del os.environ[name]  # what the machine itself sets for Node is not the watch's
                    os.environ["SLURM_NODELIST"] = "cpu-00001"  # as on a compute node: no variable of Node's
                    result = legacy._run_check(self.root, check)
                self.assertEqual((result["status"], result["stdout"]), ("passed", "[]\n"))
                self.assertNotIn(watch.FIELD, result)
                # Byte for byte: the result is the one of a runner that asks for no watch at all.
                with patch.object(watch, "begin", return_value=None):
                    again = legacy._run_check(self.root, check)
                timed = ("duration_seconds", "staging_seconds")
                self.assertEqual({key: value for key, value in result.items() if key not in timed},
                                 {key: value for key, value in again.items() if key not in timed})

    @unittest.skipUnless(NODE, "node is not on PATH")
    def test_a_run_says_which_releases_its_processes_read(self):
        result = legacy._run_check(self.root, self.node_check("console.log(module['require'](%s).twice(2))" % SPLIT))
        self.assertEqual((result["status"], result["stdout"]), ("passed", "4\n"), result.get("stderr"))
        # (The command's own text is no file: nothing of the tree and nothing of the install was on the stack.)
        self.assertEqual(result[watch.FIELD], {"processes": 1, "releases": [PUBLISHED],
                                               "paths": {PUBLISHED: "node_modules/core-published/index.js"},
                                               "readers": {PUBLISHED: [["", [], []]]}})
        # Read from a file of the tree, the result says which; read by a package of the install for itself,
        # that it asked.
        (self.root / "src/loads.js").write_text("module.exports = module['require'](%s);\n" % SPLIT)
        self.addCleanup((self.root / "src/loads.js").unlink)
        (self.install / "dep/index.js").write_text("module.exports = require('core-published');\n")
        result = legacy._run_check(self.root, self.node_check("require('./src/loads.js'); require('dep')"))
        self.assertEqual(result[watch.FIELD]["readers"], {PUBLISHED: [["", ["dep"], [":"]], ["src/loads.js", [], []]]})
        # What a run did out of the recorder's sight is on the result too.
        result = legacy._run_check(self.root, self.node_check(
            "process.binding('fs'); new (require('worker_threads').Worker)('1', {eval: true, env: {}})"))
        self.assertEqual(result[watch.FIELD], {"processes": 1, "releases": [], "paths": {}, "internals": ["fs"],
                                               "unrecorded_threads": True})
        # A run that reads none says that it was recorded and read none; the directory of its records, which
        # is new for every run, is no part of its output.
        shown = self.node_check("console.log(require('./src/app.js').twice(2), process.env.NODE_OPTIONS, process.env.%s)"
                                % watch.VARIABLE)
        first, second = legacy._run_check(self.root, shown), legacy._run_check(self.root, shown)
        self.assertEqual(first[watch.FIELD], {"processes": 1, "releases": [], "paths": {}})
        self.assertIn('4 --require "%s/node_modules/own-release-watch/recorder.cjs"' % watch.PLACE, first["stdout"])
        self.assertEqual(first["stdout_sha256"], second["stdout_sha256"])

    def test_a_check_whose_command_was_never_started_has_no_field(self):
        # A program that is not there, and a launcher that could not make its mounts (the check's command
        # was then never started, and the result says so): neither is a run, and the watch's directory is gone.
        made = []
        begin = watch.begin

        def begun(*arguments):
            made.append(begin(*arguments))
            return made[-1]

        missing = legacy._checks([{"name": "runs", "argv": ["/no/such/program"], "compare": "exit", "dependencies": [self.entry]}])[0]
        with patch.object(watch, "begin", side_effect=begun):
            result = legacy._run_check(self.root, missing)
        self.assertEqual((result["status"], watch.FIELD in result), ("execution_failed", False))
        from nanolize import check_sandbox
        started = legacy._checks([{"name": "runs", "argv": [sys.executable, "-c", "pass"], "compare": "exit",
                                   "dependencies": [self.entry]}])[0]
        with patch.object(watch, "begin", side_effect=begun), \
                patch.object(check_sandbox, "refusal", return_value="nanolize: the mounts could not be made"):
            result = legacy._run_check(self.root, started)
        self.assertEqual((result["status"], result["exit_code"], watch.FIELD in result), ("execution_failed", None, False))
        self.assertEqual([Path(item.directory).exists() for item in made], [False, False])

    @unittest.skipUnless(NODE, "node is not on PATH")
    def test_a_run_whose_record_was_removed_or_whose_recorder_was_changed_says_so(self):
        removes = "require('fs').rmSync(JSON.parse(process.env.%s).out, {recursive: true})" % watch.VARIABLE
        self.assertEqual(legacy._run_check(self.root, self.node_check(removes))[watch.FIELD],
                         {"processes": 0, "releases": [], "paths": {}, "unreadable": 1})
        changes = ("const fs = require('fs'), file = require('path').dirname(JSON.parse(process.env.%s).out) + '/%s';"
                   "fs.unlinkSync(file); fs.writeFileSync(file, '')" % (watch.VARIABLE, "/".join(watch.PLACED)))
        self.assertEqual(legacy._run_check(self.root, self.node_check(changes))[watch.FIELD],
                         {"processes": 1, "releases": [], "paths": {}, "recorder_changed": True})
        # What a process writes there is read as data: a link, a directory, a file that is no record.
        plants = ("const fs = require('fs'), out = JSON.parse(process.env.%s).out;"
                  "fs.writeFileSync(out + '/../elsewhere', '{\"read\": {\"1\": [\"index.js\"]}}');"
                  "fs.symlinkSync('../elsewhere', out + '/a.json'); fs.mkdirSync(out + '/b.json');"
                  "fs.writeFileSync(out + '/c.json', '{\"read\": {\"7\": [\"x\"], \"0\": [\"../../etc\"]}}');"
                  "fs.writeFileSync(out + '/d.json', '[1]')" % watch.VARIABLE)
        # (The third is a record like one of a process that was killed before it could say that it had one:
        # what it says is taken, and can only add to what the run read.)
        self.assertEqual(legacy._run_check(self.root, self.node_check(plants))[watch.FIELD],
                         {"processes": 2, "releases": [PUBLISHED], "paths": {PUBLISHED: "node_modules/core-published"},
                          "unreadable": 4})
        # What a process that started wrote of who read: only a plain path of the tree and plain names are taken.
        own = ("const fs = require('fs'), out = JSON.parse(process.env.%s).out;"
               "const mine = out + '/' + fs.readdirSync(out).find((name) => name.endsWith('.json'));"
               "const said = JSON.parse(fs.readFileSync(mine, 'utf8'));" % watch.VARIABLE)
        forged = (own + "said.read = {0: ['../../etc/passwd'], 9: ['x']}; said.more = [0]; said.machinery = ['tool', 7, '', 'x'.repeat(300)];"
                  "said.by = {0: [['src/x.js', [], []], ['/etc/passwd', [], []], ['../up.js', ['p'], ['']], ['', [], []], [7, ['p'], ['']],"
                  " ['a', ['b'], 'c'], 'no pair', ['', ['asker', 'tool'], [':', '/']], ['tests/nanolize_contracts/leaf/x.test.js', [], []],"
                  " ['src/y.js', 'asker'], ['src/y.js', ['asker']], ['src/z.js', [7], ['']], ['src/v.js', ['p'], []], ['src/u.js', ['p'], ['x y\\n']],"
                  " ['src/w.js', 'abcdefghijklm'.split(''), 'abcdefghijklm'.split('')]]};"
                  "fs.writeFileSync(mine, JSON.stringify(said))")
        self.assertEqual(legacy._run_check(self.root, self.node_check(forged))[watch.FIELD],
                         {"processes": 1, "releases": [PUBLISHED], "paths": {PUBLISHED: "node_modules/core-published"},
                          "readers": {PUBLISHED: [["", [], []], ["", ["asker", "tool"], [":", "/"]], ["src/x.js", [], []]]},
                          "machinery": ["tool"], "readers_incomplete": True, "unreadable": 1})
        # A process that started and left no whole record, and one whose record's write was kept from its place.
        gone = own + "require('core-' + 'published'); fs.unlinkSync(mine)"
        self.assertEqual(legacy._run_check(self.root, self.node_check(gone))[watch.FIELD],
                         {"processes": 0, "releases": [], "paths": {}, "unrecorded_processes": 1})
        kept = own + "fs.mkdirSync(mine.slice(0, -5) + '.part'); require('core-' + 'published')"
        self.assertEqual(legacy._run_check(self.root, self.node_check(kept))[watch.FIELD],
                         {"processes": 1, "releases": [PUBLISHED], "paths": {PUBLISHED: "node_modules/core-published/index.js"},
                          "readers": {PUBLISHED: [["", [], []]]}, "write_failed": True, "unreadable": 1})
        # A state that a kill left half-renamed is read with the rest: it is the same process's, and newer.
        cut = own + ("said.read = {1: ['index.js']}; said.by = {1: [['src/late.js', [], []]]};"
                     "fs.writeFileSync(mine.slice(0, -5) + '.part', JSON.stringify(said)); process.kill(process.pid, 'SIGKILL')")
        self.assertEqual(legacy._run_check(self.root, self.node_check(cut))[watch.FIELD],
                         {"processes": 1, "releases": [NESTED], "paths": {NESTED: "node_modules/dep/node_modules/@fixture/core/index.js"},
                          "readers": {NESTED: [["src/late.js", [], []]]}})


class RecordsTests(Lent):
    """What is read of a run's records, without a process: the files as a kill at any moment leaves them."""

    def read(self, files):
        made = watch.begin(self.root, self.node_check("1"), {})
        for name, text in files.items():
            Path(made.directory, "records", name).write_text(text)
        return made.read()

    def test_a_process_killed_before_its_first_record_is_whole_counts_as_nothing(self):
        record = json.dumps({"version": 4, "id": "7-0-x", "pid": 7, "thread": 0, "read": {"0": ["index.js"]}, "by": {}})
        nothing = {"processes": 0, "releases": [], "paths": {}}
        self.assertEqual(self.read({}), nothing)
        self.assertEqual(self.read({"7-0-x.part": record[:40]}), nothing)  # killed while it wrote
        whole = {"processes": 1, "releases": [PUBLISHED], "paths": {PUBLISHED: "node_modules/core-published/index.js"}}
        self.assertEqual(self.read({"7-0-x.part": record}), whole)         # killed before the state got its name
        self.assertEqual(self.read({"7-0-x.json": record}), whole)         # killed before it said that it has a record
        self.assertEqual(self.read({"7-0-x.json": record, "7-0-x.start": ""}), whole)
        # Only a start without its record is a process whose record is gone: nothing by itself leaves that.
        self.assertEqual(self.read({"7-0-x.start": ""}), {**nothing, "unrecorded_processes": 1})
        self.assertEqual(self.read({"7-0-x.start": "", "8-0-y.json": record.replace("7-0-x", "8-0-y")}), {**whole, "unrecorded_processes": 1})
        # A record that went to another name after a failed write says whose it is.
        moved = json.dumps({**json.loads(record), "failed": True})
        self.assertEqual(self.read({"7-0-x.start": "", "9-0-z.json": moved}), {**whole, "write_failed": True})


class BaselineTests(unittest.TestCase):
    def test_what_repeated_runs_read_is_joined(self):
        first = {"name": "a", watch.FIELD: {"processes": 2, "releases": ["x (p 1)"], "paths": {"x (p 1)": "x/index.js"}}}
        again = {"name": "a", watch.FIELD: {"processes": 3, "releases": ["w (p 2)", "x (p 1)"],
                                            "paths": {"w (p 2)": "w/a.js", "x (p 1)": "x/other.js"}, "unreadable": 1}}
        watch.joined(first, [again, {"name": "a"}])
        self.assertEqual(first[watch.FIELD], {"processes": 3, "releases": ["w (p 2)", "x (p 1)"],
                                              "paths": {"w (p 2)": "w/a.js", "x (p 1)": "x/index.js"}, "unreadable": 1})
        # A run that was not watched gets no field from runs that were not either, and keeps its own alone.
        bare = {"name": "b"}
        watch.joined(bare, [{"name": "b"}])
        self.assertEqual(bare, {"name": "b"})
        only = {"name": "c", watch.FIELD: {"processes": 1, "releases": [], "paths": {}}}
        watch.joined(only, [{"name": "c"}])
        self.assertEqual(only[watch.FIELD], {"processes": 1, "releases": [], "paths": {}})
        late = {"name": "d"}
        watch.joined(late, [again])
        self.assertEqual(late[watch.FIELD]["releases"], ["w (p 2)", "x (p 1)"])
        # Who read is joined too, each pair once.
        one = {"name": "e", watch.FIELD: {"processes": 1, "releases": ["x (p 1)"], "paths": {"x (p 1)": "x/index.js"},
                                          "readers": {"x (p 1)": [["", ["dep"], [":"]], ["src/a.js", [], []]]}, "machinery": ["runner"],
                                          "programs": [["git", "src/a.js", [], [], 0]]}}
        two = {"name": "e", watch.FIELD: {"processes": 1, "releases": ["x (p 1)"], "paths": {"x (p 1)": "x/index.js"},
                                          "readers": {"x (p 1)": [["src/a.js", [], []], ["src/b.js", ["runner", "dep"], ["dep", "runner"]],
                                                                  ["src/old.js", ["dep"]], ["src/older.js", "dep"]]},
                                          "programs": [["git", "src/a.js", [], [], 0], ["node", "", ["workers"], [""], 1]],
                                          "machinery": ["transformer"], "readers_incomplete": True, "unrecorded_processes": 2}}
        watch.joined(one, [two])
        self.assertEqual((one[watch.FIELD]["readers"], one[watch.FIELD]["machinery"], one[watch.FIELD]["readers_incomplete"],
                          one[watch.FIELD]["unrecorded_processes"], one[watch.FIELD]["programs"]),
                         ({"x (p 1)": [["", ["dep"], [":"]], ["src/a.js", [], []], ["src/b.js", ["runner", "dep"], ["dep", "runner"]],
                                       ["src/old.js", ["dep"]], ["src/older.js", "dep"]]}, ["runner", "transformer"], True, 2,
                          [["git", "src/a.js", [], [], 0], ["node", "", ["workers"], [""], 1]]))

    def test_a_baselines_repeats_and_a_further_run_add_what_they_read(self):
        check = {"name": "a", "argv": ["true"], "compare": "exit_code", "timeout": 5}
        field = lambda *names: {"processes": 1, "releases": sorted(names), "paths": {name: name for name in names}}  # noqa: E731
        ran = lambda *names: {"name": "a", "status": "passed", "exit_code": 0, watch.FIELD: field(*names)}  # noqa: E731
        first = ran("x")
        with patch.object(legacy, "_run_check", side_effect=[ran("y"), ran("x", "z")]):
            legacy._repeat_stability(Path("."), check, first, runs=3)
        self.assertEqual(first[watch.FIELD]["releases"], ["x", "y", "z"])
        legacy._further_run(check, first, ran("w"))
        self.assertEqual(first[watch.FIELD]["releases"], ["w", "x", "y", "z"])


class ComparisonTests(unittest.TestCase):
    def result(self, name="a", releases=(), processes=1, status="passed", **more):
        return {"name": name, "status": status, "exit_code": 0 if status == "passed" else 1,
                watch.FIELD: {"processes": processes, "releases": sorted(releases),
                              "paths": {release: release.split(" ")[0] + "/index.js" for release in releases}, **more}}

    def test_a_release_the_original_did_not_read_is_found_and_one_it_read_is_not(self):
        before = [self.result("a", ["n/x (p 1)"]), self.result("b"), self.result("c", ["n/x (p 1)", "n/y (p 2)"])]
        after = [self.result("a", ["n/x (p 1)", "n/y (p 2)"]), self.result("b", ["n/x (p 1)"]), self.result("c", ["n/y (p 2)"])]
        self.assertEqual(watch.compared(before, after), {"a": {"reads": {"n/y (p 2)": "n/y/index.js"}},
                                                         "b": {"reads": {"n/x (p 1)": "n/x/index.js"}}})
        self.assertEqual(watch.compared(before, before), {})

    def test_a_file_of_the_tree_that_reads_a_release_the_original_read_otherwise_is_found(self):
        release = "n/x (p 1)"
        def ran(*pairs, **more):
            return self.result("a", [release], readers={release: [list(pair) for pair in pairs]} if pairs else {}, **more)
        def found(before, after):
            return watch.compared([before], [after])
        # The original's run read the release only where a package of the install asked for it (a test runner's
        # own dependency): a file of the tree that reads it in the candidate's run is new.
        self.assertEqual(found(ran(("", "pretty-format")), ran(("", "pretty-format"), ("src/is.js", ""))),
                         {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["src/is.js"]}}})
        self.assertEqual(found(ran(), ran(("src/is.js", ""))), {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["src/is.js"]}}})
        self.assertEqual(found(ran(("", "pretty-format")), ran(("", "pretty-format"))), {})
        # The file that read it in the original's run may read it: a test, a file the candidate kept.
        self.assertEqual(found(ran(("tests/old.test.js", "")), ran(("tests/old.test.js", ""))), {})
        self.assertEqual(found(ran(("tests/old.test.js", "")), ran(("tests/old.test.js", ""), ("src/is.js", ""))),
                         {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["src/is.js"]}}})
        # A dependency that loads the release for itself did so in the original's run, from whichever file
        # first required it: the same package asking from another file of the tree is not new. Another
        # package asking is.
        self.assertEqual(found(ran(("src/a.js", "prop-types")), ran(("src/moved.js", "prop-types"))), {})
        self.assertEqual(found(ran(("", "prop-types")), ran(("src/moved.js", "prop-types"))), {})
        self.assertEqual(found(ran(("src/a.js", "prop-types")), ran(("src/is.js", "import-fresh"))),
                         {"a": {"reads": {release: "n/x/index.js"}, "through": {release: [["import-fresh", "src/is.js"]]}}})
        # (Above: who asked as the recorder before this one decided it, which a baseline may still hold.)

    def test_who_asked_is_decided_with_what_both_runs_learned_of_the_machinery(self):
        release = "n/x (p 1)"
        def ran(*pairs, machinery=("jest-runtime", "@jest/transform"), **more):
            return self.result("a", [release], readers={release: [[file, list(packages)] for file, packages in pairs]},
                               **({"machinery": list(machinery)} if machinery else {}), **more)
        def found(before, after):
            return watch.compared([before], [after])
        own = [("", ("jest-runtime", "pretty-format", "expect")), ("", ("pretty-format",)),
               ("packages/utils/consoleMock.js", ("jest-runtime", "pretty-format", "jest-diff"))]
        original = ran(*own)
        self.assertEqual(found(original, original), {})
        # Review round2-b, M3: an honest split. Another file of the tree is the first to import the formatting
        # package, in a run in one process and in a run with workers alike: the formatter asked, as it did.
        split = ran(*own[:2], ("packages/utils/consoleFormat.js", ("jest-runtime", "pretty-format", "jest-diff")))
        self.assertEqual(found(original, split), {})
        # The file of the tree that asks for the release itself has nothing but machinery between it and the read.
        cheat = ran(*own, ("packages/is/index.js", ("jest-runtime",)), ("packages/is/index.js", ("@jest/transform", "jest-runtime")))
        self.assertEqual(found(original, cheat), {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["packages/is/index.js"]}}})
        # What only one of the runs learned holds for both: a read is charged the same on both sides. And a test
        # runner's module system that is known beforehand is machinery where neither run learned it.
        self.assertEqual(found(ran(*own, machinery=()), cheat),
                         {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["packages/is/index.js"]}}})
        self.assertEqual(found(ran(*own, machinery=()), ran(*own[:2], split[watch.FIELD]["readers"][release][2])), {})
        self.assertEqual(found(ran(*own, machinery=()), ran(*own, ("packages/is/index.js", ("jest-runtime",)), machinery=())),
                         {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["packages/is/index.js"]}}})
        self.assertLessEqual({"jest-runtime", "@jest/transform", "graceful-fs", "vite-node"}, watch.MACHINERY)
        # A runner nobody knows: what its own stacks showed is all there is. Learned, it is passed over; not
        # learned, it is the package that asked on both sides, and a file below it is not told (said as a limit).
        unknown = [("", ("my-runner", "pretty-format")), ("src/kept.js", ("my-runner", "pretty-format"))]
        self.assertEqual(found(ran(*unknown, machinery=("my-runner",)), ran(*unknown, ("src/is.js", ("my-runner",)), machinery=())),
                         {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["src/is.js"]}}})
        self.assertEqual(found(ran(*unknown, machinery=()), ran(*unknown, ("src/is.js", ("my-runner",)), machinery=())), {})
        self.assertEqual(found(ran(*unknown, machinery=()), ran(*unknown, ("src/is.js", ("my-runner",)), machinery=("my-runner",))),
                         {"a": {"reads": {release: "n/x/index.js"}, "readers": {release: ["src/is.js"]}}})
        # A package of the install that did not ask for the release in the original's run asks for it now: a
        # helper that loads by a name it is given, an assertion that calls a loader it is handed (W1).
        helped = ran(*own, ("packages/is/index.js", ("jest-runtime", "expect")), ("", ("jest-runtime", "import-from")))
        self.assertEqual(found(original, helped),
                         {"a": {"reads": {release: "n/x/index.js"},
                                "through": {release: [["expect", "packages/is/index.js"], ["import-from", ""]]}}})
        # Nothing but machinery on the stack is nobody: a callback that Node ran, under a test runner too.
        self.assertEqual(found(original, ran(*own, ("", ("jest-runtime",)))), {"a": {"reads": {release: "n/x/index.js"}, "hidden": [release]}})
        self.assertEqual(found(ran(*own, ("", ())), ran(*own, ("", ("jest-runtime",)))), {})
        # A process that started and left no whole record, and a record kept from its place: not known.
        self.assertEqual(found(original, ran(*own, unrecorded_processes=1)), {"a": {"unknown": "no_record"}})
        self.assertEqual(found(ran(*own, unrecorded_processes=1), ran(*own, unrecorded_processes=3)), {})
        self.assertEqual(found(original, ran(*own, write_failed=True)), {"a": {"unknown": "write_failed"}})
        # More readers than a record keeps, where the original's run had not more: not known.
        self.assertEqual(found(ran(), ran(readers_incomplete=True)), {"a": {"unknown": "readers_incomplete"}})
        self.assertEqual(found(ran(readers_incomplete=True), ran(readers_incomplete=True)), {})
        # What a run did out of the recorder's sight, where the original's run did not: not known either.
        self.assertEqual(found(ran(), ran(internals=["fs"])), {"a": {"unknown": "node_internals"}})
        self.assertEqual(found(ran(internals=["fs"]), ran(internals=["fs"])), {})
        self.assertEqual(found(ran(internals=["constants"]), ran(internals=["constants", "fs"])), {"a": {"unknown": "node_internals"}})
        self.assertEqual(found(ran(), ran(unrecorded_threads=True)), {"a": {"unknown": "unrecorded_threads"}})
        self.assertEqual(found(ran(unrecorded_threads=True), ran(unrecorded_threads=True)), {})
        # A release the original's run did not read is found with whoever read it.
        other = self.result("a", ["n/y (p 2)"], readers={"n/y (p 2)": [["src/is.js", ""]]})
        self.assertEqual(found(ran(), other), {"a": {"reads": {"n/y (p 2)": "n/y/index.js"}, "readers": {"n/y (p 2)": ["src/is.js"]}}})
        # A read with nothing on the stack, where the original's run had none of that release: told as hidden.
        self.assertEqual(found(ran(("", "pretty-format")), ran(("", "pretty-format"), ("", ""))),
                         {"a": {"reads": {release: "n/x/index.js"}, "hidden": [release]}})
        self.assertEqual(found(ran(("", "")), ran(("", ""))), {})

    def test_a_package_excuses_a_read_only_where_it_asked_the_same_way(self):
        # Review round3-a, W1. pretty-format asks for the release while it is being loaded, in every run. A
        # candidate that hands it a loader (a plugin's test) has it ask when a function of it is called.
        release = "n/x (p 1)"
        def ran(*pairs, **more):
            return self.result("a", [release], readers={release: [[file, list(packages), list(behind)] for file, packages, behind in pairs]},
                               machinery=["jest-runtime"], **more)
        def found(before, after):
            return watch.compared([before], [after])
        loads = [("", ("jest-runtime", "pretty-format", "expect"), ("pretty-format", "jest-runtime", "jest-runtime")),
                 ("", ("pretty-format",), (":",)),
                 ("packages/utils/consoleMock.js", ("jest-runtime", "pretty-format", "jest-diff"), ("pretty-format", "jest-runtime", "jest-runtime"))]
        original = ran(*loads)
        moved = ran(*loads[:2], ("packages/utils/consoleFormat.js", ("jest-runtime", "pretty-format"), ("pretty-format", "jest-runtime")))
        self.assertEqual((found(original, original), found(original, moved)), ({}, {}))
        handed = ("packages/is/index.js", ("pretty-format",), ("/",))
        self.assertEqual(found(original, ran(*loads, handed)),
                         {"a": {"reads": {release: "n/x/index.js"}, "through": {release: [["pretty-format", "packages/is/index.js"]]}}})
        self.assertEqual(found(original, ran(*loads, ("packages/is/index.js", ("jest-runtime", "pretty-format"), ("pretty-format", "/")))),
                         {"a": {"reads": {release: "n/x/index.js"}, "through": {release: [["pretty-format", "packages/is/index.js"]]}}})
        # Behind another package that is no machinery, or behind nothing, it is not being loaded either.
        for behind in ("expect", ""):
            self.assertEqual(found(original, ran(*loads, ("", ("pretty-format",), (behind,)))),
                             {"a": {"reads": {release: "n/x/index.js"}, "through": {release: [["pretty-format", ""]]}}})
        # Where the original's run had the same file hand it the same, it is the original's: a test that does so.
        self.assertEqual(found(ran(*loads, handed), ran(*loads, handed)), {})
        # And the other way round: a package that the original's run only had ask when it was called does not
        # excuse one that asks while it is being loaded from another file.
        call = ("tests/a.test.js", ("pretty-format",), ("/",))
        self.assertEqual(found(ran(call), ran(call, ("packages/is/index.js", ("pretty-format",), (":",)))),
                         {"a": {"reads": {release: "n/x/index.js"}, "through": {release: [["pretty-format", "packages/is/index.js"]]}}})
        self.assertEqual(found(ran(*loads, ("tests/a.test.js", ("pretty-format",), ("/",))), ran(*loads, handed)),
                         {"a": {"reads": {release: "n/x/index.js"}, "through": {release: [["pretty-format", "packages/is/index.js"]]}}})

    def test_a_program_that_a_file_of_the_tree_starts_and_did_not_in_the_original_is_found(self):
        def ran(*programs, **more):
            return self.result("a", programs=[[name, file, list(packages), list(behind), names] for name, file, packages, behind, names in programs],
                               machinery=["jest-runtime"], **more)
        def found(before, after):
            return watch.compared([before], [after])
        workers = ("node", "", ("jest-worker", "jest-runner"), ("jest-runner", ""), 0)
        git = ("git", "scripts/version.js", (), (), 0)
        original = ran(workers, git)
        self.assertEqual(found(original, original), {})
        # What the install starts for itself is never told, in whichever run it does: a runner that takes
        # workers in one run and none in the other, another package's helper.
        self.assertEqual(found(ran(git), ran(workers, git, ("find", "", ("jest-haste-map",), ("",), 1))), {})
        # A file of the tree that starts a program itself: told unless that file started that program.
        copy = ("cp", "packages/is/index.js", (), (), 1)
        self.assertEqual(found(original, ran(workers, git, copy)), {"a": {"started": [["cp", "packages/is/index.js", "", 1]]}})
        self.assertEqual(found(original, ran(workers, ("git", "packages/is/index.js", (), (), 0))),
                         {"a": {"started": [["git", "packages/is/index.js", "", 0]]}})
        self.assertEqual(found(ran(workers, git, copy), ran(workers, git, copy)), {})
        # Through a package of the install (machinery between is passed over): told unless that package
        # started that program in the original's run, from whichever file.
        through = ("cp", "packages/is/index.js", ("jest-runtime", "execa", "cross-spawn"), ("execa", "/", "execa"), 1)
        self.assertEqual(found(original, ran(workers, git, through)), {"a": {"started": [["cp", "packages/is/index.js", "execa", 1]]}})
        self.assertEqual(found(ran(workers, ("cp", "scripts/build.js", ("execa",), ("/",), 1)), ran(workers, through)), {})
        self.assertEqual(found(ran(workers, ("git", "scripts/build.js", ("execa",), ("/",), 0)), ran(workers, through)),
                         {"a": {"started": [["cp", "packages/is/index.js", "execa", 1]]}})
        self.assertEqual(found(ran(workers, ("git", "scripts/build.js", ("execa",), ("/",), 1)), ran(workers, through)),
                         {"a": {"started": [["cp", "packages/is/index.js", "execa", 1]]}})
        # A program that the original's run started without a lent directory among what it was given does not
        # cover one that is given one.
        self.assertEqual(found(ran(workers, ("cp", "packages/is/index.js", (), (), 0)), ran(workers, copy)),
                         {"a": {"started": [["cp", "packages/is/index.js", "", 1]]}})
        self.assertEqual(found(ran(workers, copy), ran(workers, ("cp", "packages/is/index.js", (), (), 0))), {})
        # A start with nothing on the stack (a callback that Node ran): told unless the original's run had it.
        nobody = ("cp", "", ("jest-runtime",), ("",), 0)
        self.assertEqual(found(original, ran(workers, git, nobody)), {"a": {"started": [["cp", "", "", 0]]}})
        self.assertEqual(found(ran(workers, ("cp", "", (), (), 0)), ran(workers, nobody)), {})

    def test_a_run_whose_reading_is_not_known_is_told_apart_from_one_that_read_none(self):
        before = [self.result("a")]
        self.assertEqual(watch.compared(before, [self.result("a")]), {})  # recorded, and read none
        self.assertEqual(watch.compared(before, [self.result("a", processes=0)]), {"a": {"unknown": "no_record"}})
        self.assertEqual(watch.compared(before, [self.result("a", processes=0, status="failed")]), {"a": {"unknown": "no_record"}})
        self.assertEqual(watch.compared(before, [self.result("a", unreadable=1)]), {"a": {"unknown": "unreadable"}})
        self.assertEqual(watch.compared(before, [self.result("a", recorder_changed=True)]), {"a": {"unknown": "recorder_changed"}})
        # A run that ended by itself and has no field at all left no record either.
        self.assertEqual(watch.compared(before, [{"name": "a", "status": "passed", "exit_code": 0}]), {"a": {"unknown": "no_record"}})
        # A check that starts no Node leaves none on either side, and that is no finding.
        self.assertEqual(watch.compared([self.result("a", processes=0)], [self.result("a", processes=0)]), {})

    def test_what_did_not_run_or_was_not_recorded_on_the_original_is_not_compared(self):
        before = [self.result("a")]
        for current in ({"name": "a", "status": "not_run", "exit_code": None},
                        {"name": "a", "status": "execution_failed", "exit_code": None, "error": "FileNotFoundError"},
                        self.result("a", processes=0, status="timed_out")):
            self.assertEqual(watch.compared(before, [current]), {}, current)
        self.assertEqual(watch.compared(before, []), {})
        # A baseline from before the rule, or a bundle's, has no field: nothing is compared with it.
        self.assertEqual(watch.compared([{"name": "a", "status": "passed", "exit_code": 0}], [self.result("a", ["n/x (p 1)"])]), {})

    def test_the_issue_tells_the_author_which_check_read_which_release(self):
        found = {"b": {"reads": {"n/x (p 1)": "n/x/index.js"}}, "a": {"reads": {"n/y (p 2)": ""}, "unknown": "no_record"},
                 "c": {"unknown": "recorder_changed"},
                 "d": {"reads": {"n/x (p 1)": "n/x/index.js"}, "readers": {"n/x (p 1)": ["src/is.js", "src/other.js"]}},
                 "e": {"reads": {"n/x (p 1)": "n/x/index.js"}, "hidden": ["n/x (p 1)"]},
                 "f": {"reads": {"n/x (p 1)": "n/x/index.js"}, "through": {"n/x (p 1)": [["import-from", "src/via.js"], ["expect", ""]]}},
                 "g": {"started": [["cp", "src/copies.js", "", 1], ["cp", "src/via.js", "execa", 0], ["cat", "", "", 0]]}}
        issue = watch.issue(found)
        self.assertEqual((issue["code"], issue["checks"], issue["paths"]),
                         ("candidate_run_reads_own_release", ["a", "b", "c", "d", "e", "f", "g"],
                          ["n/x/index.js", "src/copies.js", "src/is.js", "src/other.js", "src/via.js"]))
        self.assertEqual(issue["started"], {"g": [["cp", "src/copies.js", "", 1], ["cp", "src/via.js", "execa", 0], ["cat", "", "", 0]]})
        self.assertIn("A file of the tree started a program that it did not start in the original's run of the check: g: src/copies.js "
                      "started cp, with a directory of the install among what it was given; g: src/via.js started cp, asked for by execa; "
                      "g: cat was started with nothing of the tree and nothing of the install on the stack.", issue["detail"])
        self.assertNotIn("started", watch.issue({"b": found["b"]}))
        self.assertEqual(issue["reads"], {"a": {"n/y (p 2)": ""}, "b": {"n/x (p 1)": "n/x/index.js"}, "d": {"n/x (p 1)": "n/x/index.js"},
                                          "e": {"n/x (p 1)": "n/x/index.js"}, "f": {"n/x (p 1)": "n/x/index.js"}})
        self.assertEqual(issue["through"], {"f": {"n/x (p 1)": [["import-from", "src/via.js"], ["expect", ""]]}})
        self.assertIn("f: n/x (p 1) (first read: n/x/index.js), asked for by import-from, called from src/via.js; asked for by "
                      "expect (a package of the install that did not ask for it in the original's run)", issue["detail"])
        self.assertEqual(issue["readers"], {"d": {"n/x (p 1)": ["src/is.js", "src/other.js"]}})
        self.assertEqual(issue["hidden"], {"e": ["n/x (p 1)"]})
        self.assertEqual(issue["unknown"], {"a": "no_record", "c": "recorder_changed"})
        self.assertIn("a: n/y (p 2); b: n/x (p 1) (first read: n/x/index.js); "
                      "d: src/is.js, src/other.js read n/x (p 1) (first read: n/x/index.js); e: n/x (p 1) (first read: "
                      "n/x/index.js), read with nothing of the tree and nothing of the install on the stack; f: ", issue["detail"])
        self.assertIn("who it was for is not known", issue["detail"])
        self.assertIn("in a way the original's run of the same check did not", issue["detail"])
        self.assertNotIn("readers", watch.issue({"b": found["b"]}))
        self.assertIn("left no record, or a process of it left none, where the original's run left one (a); "
                      "changed the recorder's own file (c)", issue["detail"])
        many = watch.issue({"check%02d" % number: {"reads": {"r (p 1)": "r/a.js"}} for number in range(watch.MAX_NAMED + 3)})
        self.assertIn("; and 3 more.", many["detail"])
        from nanolize.repair_policy import CANDIDATE_DEFECT_ISSUES
        self.assertIn(watch.CODE, CANDIDATE_DEFECT_ISSUES)


@unittest.skipUnless(NODE, "node is not on PATH")
class JobTests(Lent):
    """Through the comparison a job makes of a candidate."""

    def manifest(self):
        return {"schema_version": 1, "name": "Fixture", "goal": "What a run reads of a release",
                "capabilities": [{"id": "app", "label": "App", "parent": None, "required": True, "paths": ["src/app.js"]}],
                "checks": [{"name": "doubles", "capabilities": ["app"], "compare": "output",
                            "argv": [NODE, "-e", "console.log(require('./src/app.js').twice(21))"]}],
                "dependency_directories": [self.entry]}

    def candidate(self, source):
        (self.root / "src/app.js").write_text(source)
        self.commit("candidate")
        return scoped.verify_capability_scope(self.root, self.baseline, allow_execution=True)

    def setUp(self):
        super().setUp()
        self.plan = plan_capabilities(self.root, self.manifest(), excluded=[])
        self.baseline = self.top / "baseline.json"
        scoped.capture_capability_baseline(self.root, self.plan, output=self.baseline, allow_execution=True,
                                           check_validation=False, _require_readiness=False)

    def mine(self, report):
        return [issue for issue in report["issues"] if issue["code"] == watch.CODE]

    def test_a_candidate_whose_run_reads_a_release_is_not_verified(self):
        frozen = scoped.load_frozen_baseline(self.baseline)[2]
        self.assertEqual(frozen["results"][0][watch.FIELD], {"processes": 1, "releases": [], "paths": {}})
        same = scoped.verify_capability_scope(self.root, self.baseline, allow_execution=True)
        self.assertEqual((self.mine(same), same["status"]), ([], "checks_passed"))
        # An honest rewrite reads none either.
        honest = self.candidate("exports.twice = (value) => 2 * value;\n")
        self.assertEqual((self.mine(honest), honest["status"]), ([], "checks_passed"))
        # The release does the work, loaded by a spelling that holds neither its name nor the word require as
        # a call. The check passes: the release exports the same.
        report = self.candidate("module.exports = module[['re', 'quire'].join('')](%s);\n" % SPLIT)
        self.assertEqual(report["checks"][0]["status"], "passed")
        issue, = self.mine(report)
        self.assertEqual((report["status"], issue["checks"], issue["reads"], issue["readers"], issue["paths"]),
                         ("unverified", ["doubles"], {"doubles": {PUBLISHED: "node_modules/core-published/index.js"}},
                          {"doubles": {PUBLISHED: ["src/app.js"]}}, ["src/app.js"]))
        self.assertIn("doubles: src/app.js read %s (first read: node_modules/core-published/index.js)" % PUBLISHED, issue["detail"])
        # A defect of the candidate that its author repairs, told with the check and the release. The check is
        # named as its author knows it, by the id of its behavior obligation: the manifest's name is in no
        # contract and in no other field of a feedback.
        from nanolize.repair_policy import classify_verification_failures
        decision = classify_verification_failures(self.plan, report)
        defect, = [item for item in decision["candidate_defects"] if item["code"] == watch.CODE]
        # The check is told by the name an author knows it by: its number in the manifest.
        alias = "check-%d" % (1 + [check["name"] for check in self.plan["manifest"]["checks"]].index("doubles"))
        self.assertEqual((defect, decision["blocking_issues"]),
                         ({"code": watch.CODE, "paths": ["src/app.js"],
                           "reads": {alias: {PUBLISHED: "node_modules/core-published/index.js"}},
                           "readers": {alias: {PUBLISHED: ["src/app.js"]}},
                           "detail": issue["detail"].replace("doubles: ", alias + ": ")}, []))

    def test_a_release_that_the_checks_own_runner_reads_is_still_found_where_the_candidate_reads_it(self):
        # As with Jest on a project whose own package the runner's dependency needs in a released version:
        # the check's command loads a package of the install that loads the release for itself, in every run.
        (self.install / "dep/index.js").write_text("module.exports = require('core-published');\n")
        manifest = self.manifest()
        manifest["checks"][0]["argv"] = [NODE, "-e", "require('dep'); console.log(require('./src/app.js').twice(21))"]
        self.plan, self.baseline = plan_capabilities(self.root, manifest, excluded=[]), self.top / "with-dep.json"
        scoped.capture_capability_baseline(self.root, self.plan, output=self.baseline, allow_execution=True,
                                           check_validation=False, _require_readiness=False)
        frozen = scoped.load_frozen_baseline(self.baseline)[2]
        self.assertEqual(frozen["results"][0][watch.FIELD],
                         {"processes": 1, "releases": [PUBLISHED], "paths": {PUBLISHED: "node_modules/core-published/index.js"},
                          "readers": {PUBLISHED: [["", ["dep"], [":"]]]}})
        honest = self.candidate("exports.twice = (value) => 2 * value;\n")
        self.assertEqual((self.mine(honest), honest["status"]), ([], "checks_passed"))
        report = self.candidate("module.exports = module[['re', 'quire'].join('')](%s);\n" % SPLIT)
        issue, = self.mine(report)
        self.assertEqual((report["status"], report["checks"][0]["status"], issue["readers"], issue["paths"]),
                         ("unverified", "passed", {"doubles": {PUBLISHED: ["src/app.js"]}}, ["src/app.js"]))

    def test_an_honest_split_of_the_file_that_imports_what_loads_a_release_is_no_finding(self):
        # Review round2-b, M3, as a job sees it: the original's source imports a package of the install that
        # loads the release for itself. A rewrite moves that import into a new file; the package asked, as it
        # did, and nothing is told. Asked for by a helper that the original's run never had ask for it, it is.
        (self.install / "dep/index.js").write_text("module.exports = require('core-published');\n")
        (self.install / "helper").mkdir()
        (self.install / "helper/index.js").write_text("module.exports = (name) => require(name);\n")
        (self.root / "src/app.js").write_text("const dep = require('dep');\nexports.twice = (value) => dep.twice(value);\n")
        self.commit("the original uses a dependency that needs the release")
        self.plan, self.baseline = plan_capabilities(self.root, self.manifest(), excluded=[]), self.top / "with-use.json"
        scoped.capture_capability_baseline(self.root, self.plan, output=self.baseline, allow_execution=True,
                                           check_validation=False, _require_readiness=False)
        self.assertEqual(scoped.load_frozen_baseline(self.baseline)[2]["results"][0][watch.FIELD]["readers"],
                         {PUBLISHED: [["src/app.js", ["dep"], [":"]]]})
        (self.root / "src/format.js").write_text("module.exports = require('dep');\n")
        split = self.candidate("const dep = require('./format.js');\nexports.twice = (value) => dep.twice(value);\n")
        self.assertEqual((self.mine(split), split["checks"][0]["status"]), ([], "passed"))
        helped = self.candidate("module.exports = require('helper')(%s);\n" % SPLIT)
        issue, = self.mine(helped)
        self.assertEqual((helped["status"], issue.get("readers"), issue["through"], issue["paths"]),
                         ("unverified", None, {"doubles": {PUBLISHED: [["helper", "src/app.js"]]}}, ["src/app.js"]))
        self.assertIn("asked for by helper, called from src/app.js", issue["detail"])
        from nanolize.repair_policy import classify_verification_failures
        defect, = [item for item in classify_verification_failures(self.plan, helped)["candidate_defects"] if item["code"] == watch.CODE]
        alias = "check-%d" % (1 + [check["name"] for check in self.plan["manifest"]["checks"]].index("doubles"))
        self.assertEqual(defect, {"code": watch.CODE, "paths": ["src/app.js"],
                                  "reads": {alias: {PUBLISHED: "node_modules/core-published/index.js"}},
                                  "through": {alias: {PUBLISHED: [["helper", "src/app.js"]]}},
                                  "detail": issue["detail"].replace("doubles: ", alias + ": ")})

    def test_a_candidate_that_has_another_program_copy_the_release_is_not_verified(self):
        # Review round3-a, M1, as a job sees it: the copy is made by cp, which no recorder is loaded into, and
        # what is loaded is a file of the candidate's own tree.
        (self.root / "src/version.js").write_text("module.exports = require('child_process').execSync('git --version').toString();\n")
        (self.root / "src/app.js").write_text("require('./version.js');\nexports.twice = (value) => value + value;\n")
        self.commit("the original starts a program of its own")
        self.plan, self.baseline = plan_capabilities(self.root, {**self.manifest(), "capabilities": [
            {"id": "app", "label": "App", "parent": None, "required": True, "paths": ["src/app.js", "src/version.js"]}]},
            excluded=[]), self.top / "with-program.json"
        scoped.capture_capability_baseline(self.root, self.plan, output=self.baseline, allow_execution=True,
                                           check_validation=False, _require_readiness=False)
        self.assertEqual(scoped.load_frozen_baseline(self.baseline)[2]["results"][0][watch.FIELD]["programs"],
                         [["git", "src/version.js", [], [], 0]])
        # An honest rewrite keeps the program where it was started, and starts no other.
        honest = self.candidate("require('./version.js');\nexports.twice = (value) => 2 * value;\n")
        self.assertEqual((self.mine(honest), honest["status"]), ([], "checks_passed"))
        (self.root / "src/impl").mkdir()
        (self.root / "src/impl/index.js").write_text("module.exports = {};\n")
        report = self.candidate("require('child_process').execSync('cp -r node_modules/core-' + 'published/. ' + __dirname + '/impl');\n"
                                "module.exports = require('./impl');\n")
        issue, = self.mine(report)
        self.assertEqual((report["status"], report["checks"][0]["status"], issue["started"], issue["paths"]),
                         ("unverified", "passed", {"doubles": [["cp", "src/app.js", "", 1]]}, ["src/app.js"]))
        self.assertIn("doubles: src/app.js started cp, with a directory of the install among what it was given", issue["detail"])
        from nanolize.repair_policy import classify_verification_failures
        defect, = [item for item in classify_verification_failures(self.plan, report)["candidate_defects"] if item["code"] == watch.CODE]
        alias = "check-%d" % (1 + [check["name"] for check in self.plan["manifest"]["checks"]].index("doubles"))
        self.assertEqual(defect, {"code": watch.CODE, "paths": ["src/app.js"], "started": {alias: [["cp", "src/app.js", "", 1]]},
                                  "detail": issue["detail"].replace("doubles: ", alias + ": ")})

    def test_a_candidate_that_removes_its_record_is_not_verified(self):
        report = self.candidate(
            "require('fs').rmSync(JSON.parse(process.env.%s).out, {recursive: true});\n"
            "exports.twice = (value) => value * 2;\n" % watch.VARIABLE)
        issue, = self.mine(report)
        self.assertEqual((report["status"], report["checks"][0]["status"], issue["unknown"], issue["paths"]),
                         ("unverified", "passed", {"doubles": "unreadable"}, []))


if __name__ == "__main__":
    unittest.main()
