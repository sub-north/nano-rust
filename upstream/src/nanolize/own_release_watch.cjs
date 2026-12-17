'use strict';
// nanolize's own: which lent releases of the project's own packages this process reads.
//
// Loaded before anything else of a check's Node process (NODE_OPTIONS=--require, set by
// own_release_watch.py, which also says what is and is not seen). It is told one variable:
// {"out": a directory of the verifier's, "releases": [the directory of each release in this tree],
//  "root": the tree, "lent": [each directory of the tree that an install is lent at],
//  "apart": [directories of the tree whose files are the verifier's: the designed tests],
//  "recorder": this file as NODE_OPTIONS names it}.
// It writes for this process there "<id>.json", at its start and again whenever a release is read for the
// first time, one of its first paths is new, someone new read it or a program is started, so a process
// that is killed has left what it read; and, once its first record is whole, an empty file
// "<id>.start", which says that there is a record to be found. A process that is killed before its first
// record is whole leaves neither: it had run none of the check's code yet.
// {"version": 4, "id", "pid", "thread", "read": {index of the release: [paths below it]},
//  "by": {index: [[the file of the tree nearest to the read or "", [the packages of the install on the
//         stack between the read and that file, nearest first], [for each of them what stands behind its
//         frames: ":" Node's loader of modules, "/" a file of the tree, a package's name, or ""]]]},
//  "started": [[a program's name, the file of the tree or "", [packages], [what stands behind each],
//               1 where its arguments name a directory an install is lent at, else 0]],
//  "machinery": [packages of the install whose frames stood in more places of one stack above a read
//                than any other's: what a module system of its own does, which stands between every two
//                modules it loads],
//  "more": [indexes read by more than are kept], "stopped": true where a stack could not be looked at,
//  "internals": [what process.binding was asked for: Node's own functions below everything here],
//  "apart": true where a worker thread was started with an environment of its own that leaves this out,
//  "failed": true where a write of this record failed and it was written again under another name}.
//
// Rules of this file: nothing it does may throw into the check, change what a call returns or the
// order in which the check's own code runs, and it keeps no timer and no handler of an event.
(function () {
  try {
    var told = process.env.NANOLIZE_OWN_RELEASE_WATCH;
    if (!told) return;
    var threads = null;
    try {
      threads = require('worker_threads');
    } catch (error) {}
    var fs = require('fs');
    var path = require('path');
    var Module = require('module');
    var config = JSON.parse(told);
    if (!config || typeof config.out !== 'string' || !Array.isArray(config.releases)) return;

    // What this file needs later, taken now: the check's code may replace any of it.
    var writeFileSync = fs.writeFileSync;
    var renameSync = fs.renameSync;
    var realpath = fs.realpathSync.native;
    var resolve = path.resolve;
    var dirname = path.dirname;
    var sep = path.sep;
    var apply = Reflect.apply;
    var stringify = JSON.stringify;
    var ownKeys = Reflect.ownKeys;
    var describe = Object.getOwnPropertyDescriptor;
    var define = Object.defineProperty;
    var isView = ArrayBuffer.isView;
    var toPath = require('url').fileURLToPath;
    var isAbsolute = path.isAbsolute;
    var isArray = Array.isArray;
    var captureStack = Error.captureStackTrace;
    // Node's own list of the frames (22.9 and later): it reads none of what a program can set on Error.
    var callSites = null;
    try {
      var offered = require('util').getCallSites;
      if (typeof offered === 'function') callSites = offered;
    } catch (error) {}

    var MOST = 4; // the paths kept of one release
    var KNOWN = 20000; // the paths remembered as outside every release, before the memory starts again
    var READERS = 100; // who read one release: the pairs kept
    var DEPTH = 200; // the frames looked at above a read (the most Node's own list gives)
    var STACKS = 20000; // the reads of a release whose stack one process looks at
    var PACKAGES = 12; // the packages of the install kept of one stack, nearest first
    var PROGRAMS = 64; // the programs started that one process's record keeps

    // Each release at the path it was given and at its real one (a tree reached through a link, a
    // package manager that links its packages): [directory + "/", index].
    var places = [];
    for (var index = 0; index < config.releases.length; index++) {
      var given = config.releases[index];
      if (typeof given !== 'string' || !given) continue;
      var both = [resolve(given)];
      try {
        var real = realpath(both[0]);
        if (real !== both[0]) both.push(real);
      } catch (error) {}
      for (var each = 0; each < both.length; each++) places.push([both[each] + sep, index]);
    }
    if (!places.length) return;
    // What every release's directory starts with: most paths a process reads end the test here.
    var common = places[0][0];
    for (var place = 1; place < places.length; place++) {
      var other = places[place][0];
      var same = 0;
      while (same < common.length && same < other.length && common[same] === other[same]) same++;
      common = common.slice(0, same);
    }
    // Without its last character: a path that is a release's directory itself has no separator after it.
    var head = common.slice(0, common.length - 1);

    var thread = (threads && threads.threadId) || 0;
    var fresh = function () {
      return process.pid + '-' + thread + '-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 10);
    };
    var id = fresh();
    var file = config.out + '/' + id;
    var read = {};
    var by = {};
    var seen = {}; // for each release, who read it, as one string for each pair
    var more = [];
    var looked = 0;
    var blind = false; // a read whose stack could not be looked at
    var internals = [];
    var machinery = [];
    var left = false; // a worker thread started without this file
    var failed = false; // a write that failed
    var begun = false; // the first record is whole, and the file that says so is written
    var started = []; // the programs this process started
    var programs = new Set();
    var write = function () {
      var record = {version: 4, id: id, pid: process.pid, thread: thread, read: read, by: by};
      var whole = false;
      try {
        if (started.length) record.started = started;
        if (machinery.length) record.machinery = machinery;
        if (more.length) record.more = more;
        if (looked >= STACKS || blind) record.stopped = true;
        if (internals.length) record.internals = internals;
        if (left) record.apart = true;
        if (failed) record.failed = true;
        writeFileSync(file + '.part', stringify(record));
        renameSync(file + '.part', file + '.json');
        whole = true;
      } catch (error) {
        // The place of this record does not take it (something stands where its file is written): said in
        // the record, which goes to a place of another name, and stays there from now on.
        try {
          failed = record.failed = true;
          file = config.out + '/' + fresh();
          writeFileSync(file + '.json', stringify(record));
          whole = true;
        } catch (again) {}
      }
      if (whole && !begun) {
        // Only now: a process that is killed before this has left nothing that says it started, and one
        // that is killed after it has left a whole record. Never a start without a record, by itself.
        begun = true;
        try {
          writeFileSync(config.out + '/' + id + '.start', '');
        } catch (error) {}
      }
    };

    // Who read: the tree and the directories of it that an install is lent at, given and real.
    var standing = function (directories) {
      var found = [];
      for (var number = 0; number < directories.length; number++) {
        if (typeof directories[number] !== 'string' || !directories[number]) continue;
        var one = resolve(directories[number]);
        found.push(one + sep);
        try {
          var led = realpath(one);
          if (led !== one) found.push(led + sep);
        } catch (error) {}
      }
      return found;
    };
    var trees = standing([config.root]);
    var installs = standing(isArray(config.lent) ? config.lent : []);
    var apart = standing(isArray(config.apart) ? config.apart : []);
    var marker = sep + 'node_modules' + sep;
    // Where a frame's file lies: ["tree", its path in the tree], ["lent", its package], or null for
    // what is neither (Node's own, a tool outside the tree, this file). A designed test is the
    // verifier's as the install is, and no file of the tree: it asks under a name of its own.
    var placed = function (name) {
      for (var other = 0; other < apart.length; other++) {
        if (name.startsWith(apart[other])) return ['lent', 'designed tests'];
      }
      for (var number = 0; number < installs.length; number++) {
        if (!name.startsWith(installs[number])) continue;
        var at = name.lastIndexOf(marker);
        var parts = (at >= 0 ? name.slice(at + marker.length) : name.slice(installs[number].length)).split(sep);
        return ['lent', parts[0][0] === '@' && parts.length > 1 ? parts[0] + '/' + parts[1] : parts[0]];
      }
      for (var tree = 0; tree < trees.length; tree++) {
        if (name.startsWith(trees[tree])) return ['tree', name.slice(trees[tree].length).split(sep).join('/')];
      }
      return null;
    };
    var plain = function (error, sites) {
      return sites;
    };
    var located = /((?:file:\/\/|\/|node:)[^\s()]*?):\d+:\d+\)?$/; // the file of one line of a stack as V8 writes it
    // The files of the frames above a read, nearest first, or null where they cannot be had. With
    // Node's own list nothing of Error is touched. Without it, what is changed of Error for the moment
    // is put back before this returns, and nothing is changed that is no plain property (a program
    // that made one an accessor is not called).
    var frames = function (from) {
      var names = [];
      if (callSites !== null) {
        var listed = callSites(DEPTH);
        for (var each = 0; each < listed.length; each++) names.push(listed[each].scriptName);
        return names;
      }
      if (typeof captureStack !== 'function') return null;
      var limit = describe(Error, 'stackTraceLimit');
      var prepare = describe(Error, 'prepareStackTrace');
      if ((limit && !('value' in limit && limit.writable)) || (prepare && !('value' in prepare && prepare.writable))) return null;
      var holder = {};
      var sites = null;
      try {
        Error.stackTraceLimit = DEPTH;
        Error.prepareStackTrace = plain;
        captureStack(holder, from);
        sites = holder.stack;
      } catch (error) {
      } finally {
        try {
          if (limit) Error.stackTraceLimit = limit.value;
          else delete Error.stackTraceLimit;
        } catch (error) {}
        try {
          if (prepare) Error.prepareStackTrace = prepare.value;
          else delete Error.prepareStackTrace;
        } catch (error) {}
      }
      if (typeof sites === 'string') {
        // Asked from inside a formatter of stacks (the program's own, a source map's), V8 formats this
        // one itself: the files are read out of its lines.
        var lines = sites.split('\n');
        for (var line = 0; line < lines.length; line++) {
          var found = located.exec(lines[line]);
          if (found !== null) names.push(found[1]);
        }
        return names;
      }
      if (!isArray(sites)) return null;
      for (var site = 0; site < sites.length; site++) names.push(sites[site].getFileName());
      return names;
    };
    // Who read, from the frames above a read: [the file of the tree nearest to it or "", the packages
    // of the install whose frames stand between the read and that file, nearest first, each once];
    // false where the stack cannot be had. Which of the packages asked for the release is decided when
    // the records are read: a package that reads files for the modules it loads (a test runner's own
    // module system) did not ask, it read for who called it.
    //
    // Such a package is learned here from the stack itself: its frames stand between every two modules
    // it loads, so they are found in more places of one stack than any other package's (jest-runtime,
    // a module, jest-runtime, the module that required it, jest-runtime, ...). A package that loads a
    // release for itself, or is called once with a name, stands in one place; one with two modules of
    // its own on the stack stands in two, and the module system in three.
    var who = function (from) {
      if (!trees.length) return false;
      var names = frames(from);
      if (names === null) return false;
      var packages = [];
      var behind = []; // for each of them: what stands behind its frames, once that is seen
      var open = -1; // the package of ``packages`` whose frames were the last seen, where nothing stood behind them yet
      var reader = null;
      var places = {}; // for each package of the install: in how many places of the stack its frames stand
      var last = null;
      var most = null; // the package that stands in the most places, and whether another stands in as many
      var shared = false;
      for (var number = 0; number < names.length; number++) {
        var name = names[number];
        if (typeof name !== 'string' || !name) continue;
        if (name.startsWith('file:')) name = toPath(name);
        else if (!isAbsolute(name)) {
          // Node's loader of modules behind a package's frames: the package is being loaded. (Other code
          // of Node's own, and code without a file, is passed through.)
          if (open >= 0 && name.startsWith('node:internal/modules/')) {
            behind[open] = ':';
            open = -1;
          }
          continue;
        }
        if (name === __filename || name === config.recorder) continue; // this file's own functions, wherever it lies
        var where = placed(name);
        if (where === null) continue;
        if (where[0] === 'tree') {
          if (open >= 0) behind[open] = '/';
          open = -1;
          if (reader === null) reader = where[1].length > 512 ? where[1].slice(0, 512) : where[1];
          last = null;
          continue;
        }
        var named = where[1].length > 214 ? where[1].slice(0, 214) : where[1];
        if (open >= 0 && packages[open] !== named) {
          behind[open] = named;
          open = -1;
        }
        if (reader === null && packages.length < PACKAGES && packages.indexOf(named) === -1) {
          packages.push(named);
          behind.push('');
          open = packages.length - 1;
        }
        if (named === last) continue;
        last = named;
        places[named] = (places[named] || 0) + 1;
        if (most === null || named === most || places[named] > places[most]) {
          most = named; // it leads alone: by one more place than before, or than the one that led
          shared = false;
        } else if (places[named] === places[most]) shared = true;
      }
      if (most !== null && places[most] >= 2 && !shared && machinery.length < 40 && machinery.indexOf(most) === -1) {
        machinery.push(most);
        write();
      }
      return [reader === null ? '' : reader, packages, behind];
    };

    // Whether ``full`` (absolute, without "." and "..") lies in a release; each one it lies in is recorded,
    // with who read it. A path that is only looked at (``looked_at``: is it there, what is it) is
    // recorded where a file of the tree is who looks, and not otherwise.
    var inside = function (full, from, looked_at) {
      if (!full.startsWith(head)) return false;
      var found = false;
      var reader;
      for (var number = 0; number < places.length; number++) {
        var directory = places[number][0];
        var whole = full.length === directory.length - 1 && directory.startsWith(full);
        if (!whole && !full.startsWith(directory)) continue;
        found = true;
        var changed = false;
        var release = places[number][1];
        if (reader === undefined && looked < STACKS && more.indexOf(release) === -1) {
          looked++;
          reader = false;
          try {
            reader = who(from);
          } catch (error) {}
          if (looked >= STACKS || (reader === false && !blind)) changed = true;
          if (reader === false) blind = true;
        }
        if (looked_at && !(reader && reader[0] !== '')) {
          if (changed) write();
          continue;
        }
        var rest = whole ? '' : full.slice(directory.length);
        var paths = read[release];
        if (paths === undefined) {
          paths = read[release] = [];
          by[release] = [];
          seen[release] = new Set();
        }
        if (paths.length < MOST && paths.indexOf(rest) === -1) {
          paths.push(rest.length > 512 ? rest.slice(0, 512) : rest);
          changed = true;
        }
        if (reader) {
          var pair = reader[0] + '\n' + reader[1].join('\n') + '\n\n' + reader[2].join('\n');
          if (!seen[release].has(pair)) {
            if (by[release].length < READERS) {
              seen[release].add(pair);
              by[release].push(reader);
            } else more.push(release);
            changed = true;
          }
        }
        if (changed) write();
      }
      return found;
    };

    // A path that a call only looks at, as a module system's own resolution does for every module it
    // is asked for, whether or not it then reads the file again: written out in full by whoever
    // resolves, so it is tested as it is.
    var glance = function (named, from) {
      try {
        if (typeof named === 'string' && named.startsWith(head)) inside(named, from, true);
      } catch (error) {}
    };

    var known = new Set();
    // A path as a call names it: a string, a file: URL, bytes. Tested as the file system resolves it
    // (what a link leads to; once for each path), and as it is written, made absolute, where that
    // says the same or the path is not there. A path that goes up ("..") is resolved by the file
    // system alone where it is there: after a link, ".." leads to the directory above what the link
    // points at, which the text does not show.
    var note = function (named, from) {
      try {
        var written = named;
        if (typeof written !== 'string') {
          if (written === null || typeof written !== 'object') return;
          if (typeof written.href === 'string' && written.protocol === 'file:') written = toPath(written.href);
          else if (isView(written)) written = Buffer.from(written.buffer, written.byteOffset, written.byteLength).toString();
          else return;
        }
        var full = resolve(written);
        if (written.indexOf('..') !== -1) {
          var real;
          try {
            real = realpath(written);
          } catch (error) {
            inside(full, from, false); // not there: asked for all the same, by its text
            return;
          }
          inside(real, from, false);
          return;
        }
        if (inside(full, from, false) || known.has(full)) return;
        var led;
        try {
          led = realpath(full);
        } catch (error) {
          return; // not there (yet): nothing is read of it, and it is looked at again when it is named again
        }
        if (known.size >= KNOWN) known.clear();
        known.add(full);
        if (led !== full) inside(led, from, false);
      } catch (error) {}
    };

    // ``object[name]`` with its first ``count`` arguments noted before the call. The function that
    // stands in has the original's own properties (its name, its length, what util.promisify reads).
    var wrap = function (object, name, count, after, before) {
      try {
        var original = object[name];
        if (typeof original !== 'function') return;
        var standing = function () {
          if (before !== undefined) before(arguments, standing);
          if (count < 0) glance(arguments[0], standing);
          for (var number = 0; number < count && number < arguments.length; number++) note(arguments[number], standing);
          if (after === undefined) return apply(original, this, arguments);
          var result = apply(original, this, arguments);
          try {
            after(result, arguments, standing);
          } catch (error) {}
          return result;
        };
        var keys = ownKeys(original);
        for (var key = 0; key < keys.length; key++) {
          try {
            define(standing, keys[key], describe(original, keys[key]));
          } catch (error) {}
        }
        object[name] = standing;
      } catch (error) {}
    };

    // A link is read through where it stands: what it leads to is noted from the link's own directory too.
    var linked = function (result, given, from) {
      try {
        if (typeof given[0] !== 'string' || typeof given[1] !== 'string') return;
        // The link's text is read from the directory the link stands in; where that directory is reached
        // through a link itself, the path made here goes through it, and note asks the file system.
        note(isAbsolute(given[0]) ? given[0] : dirname(resolve(given[1])) + sep + given[0], from);
      } catch (error) {}
    };
    var reading = ['readFileSync', 'readFile', 'openSync', 'open', 'openAsBlob', 'createReadStream',
      'copyFileSync', 'copyFile', 'cpSync', 'cp', 'linkSync', 'link'];
    for (var one = 0; one < reading.length; one++) wrap(fs, reading[one], 1);
    // Looking (count -1): what a resolution of its own asks of a path before, or in place of, reading it.
    var looking = ['statSync', 'stat', 'lstatSync', 'lstat', 'accessSync', 'access', 'existsSync', 'exists',
      'realpathSync', 'realpath'];
    for (var look = 0; look < looking.length; look++) wrap(fs, looking[look], -1);
    wrap(fs.realpathSync, 'native', -1);
    wrap(fs.realpath, 'native', -1);
    wrap(fs, 'symlinkSync', 1, linked);
    wrap(fs, 'symlink', 1, linked);
    // (Node 10 warned when fs.promises was touched; such a Node is watched without it.)
    var promises = parseInt(process.versions.node, 10) >= 12 ? fs.promises : null;
    if (promises && typeof promises === 'object') {
      var promised = ['readFile', 'open', 'copyFile', 'cp', 'link'];
      for (var two = 0; two < promised.length; two++) wrap(promises, promised[two], 1);
      var glanced = ['stat', 'lstat', 'access', 'realpath'];
      for (var three = 0; three < glanced.length; three++) wrap(promises, glanced[three], -1);
      wrap(promises, 'symlink', 1, linked);
    }
    // What Node's own loader of CommonJS resolves, whoever asks (require, require.resolve, createRequire).
    // (A module of Node's own is answered by its name, which is no path.)
    wrap(Module, '_resolveFilename', 0, function (result, given, from) {
      if (typeof result === 'string' && isAbsolute(result)) note(result, from);
    });
    // Node's own functions below everything that is stood in for here, which a program can ask for
    // (process.binding("fs") reads a file without fs): that it asked is recorded, since what it then
    // read cannot be.
    wrap(process, 'binding', 0, undefined, function (given) {
      try {
        var name = String(given[0]).slice(0, 64);
        if (internals.length < 8 && internals.indexOf(name) === -1) {
          internals.push(name);
          write();
        }
      } catch (error) {}
    });
    // A program that is no Node reads what it likes out of sight (cp, cat), and Node's own functions that
    // start one are few: each is stood in for, and what is started is recorded with who started it, by the
    // rule of the reads: the program's name, the file of the tree nearest on the stack, the packages of the
    // install between, and whether what the program is given names a directory an install is lent at (as it
    // is written; a pattern that spells it another way is not seen). What is started is not changed.
    try {
      var child = require('child_process');
      var basename = path.basename;
      var lent = []; // how a lent directory is written: its path, and its path in the tree
      for (var one = 0; one < installs.length; one++) {
        var whole = installs[one].slice(0, -1);
        lent.push(whole);
        for (var tree = 0; tree < trees.length; tree++) {
          if (whole.startsWith(trees[tree])) lent.push(whole.slice(trees[tree].length));
        }
      }
      var nested = 0; // exec starts through execFile: said once
      var program = function (kind, given, from) {
        try {
          if (nested || programs.size >= PROGRAMS || typeof given[0] !== 'string') return;
          var texts = [given[0]];
          var options = null;
          for (var each = 1; each < given.length && each < 4; each++) {
            if (isArray(given[each])) {
              for (var word = 0; word < given[each].length && word < 200; word++) {
                if (typeof given[each][word] === 'string') texts.push(given[each][word]);
              }
            } else if (given[each] && typeof given[each] === 'object') options = given[each];
          }
          if (options && typeof options.cwd === 'string') texts.push(options.cwd);
          var line = kind === 'exec' || (options && options.shell); // a command line: its first word is the program
          var name = kind === 'fork' ? basename(process.execPath)
            : basename(line ? given[0].trim().split(/\s+/)[0].replace(/^['"]|['"]$/g, '') : given[0]);
          var names = 0;
          for (var text = 0; text < texts.length && !names; text++) {
            for (var way = 0; way < lent.length && !names; way++) {
              if (lent[way] && texts[text].indexOf(lent[way]) !== -1) names = 1;
            }
          }
          var found = who(from);
          if (!found) return;
          var said = [name.slice(0, 64), found[0], found[1], found[2], names];
          var key = said[0] + '\n' + said[1] + '\n' + said[2].join('\n') + '\n\n' + said[3].join('\n') + '\n' + names;
          if (programs.has(key)) return;
          programs.add(key);
          started.push(said);
          write();
        } catch (error) {}
      };
      var starting = ['spawn', 'spawnSync', 'execFile', 'execFileSync', 'fork'];
      for (var two = 0; two < starting.length; two++) {
        (function (name) {
          wrap(child, name, 0, undefined, function (given, from) {
            program(name === 'fork' ? 'fork' : 'file', given, from);
          });
        })(starting[two]);
      }
      // exec and execSync take a command line and start it through the functions above: said once, as the
      // command line it is.
      var lines = ['exec', 'execSync'];
      for (var three = 0; three < lines.length; three++) {
        (function (name) {
          try {
            var original = child[name];
            if (typeof original !== 'function') return;
            var counted = function () {
              program('exec', arguments, counted);
              nested++;
              try {
                return apply(original, this, arguments);
              } finally {
                nested--;
              }
            };
            var keys = ownKeys(original);
            for (var key = 0; key < keys.length; key++) {
              try {
                define(counted, keys[key], describe(original, keys[key]));
              } catch (error) {}
            }
            child[name] = counted;
          } catch (error) {}
        })(lines[three]);
      }
    } catch (error) {}
    // A worker thread that is given an environment of its own takes its options from that, and one
    // without this file in it runs unrecorded. What it is given is not changed: that one was started is
    // recorded. (The class stands behind a proxy that does nothing but look at the options.)
    try {
      var construct = Reflect.construct;
      if (threads && typeof threads.Worker === 'function') {
        threads.Worker = new Proxy(threads.Worker, {
          construct: function (target, given, fresh) {
            try {
              var own = given[1] && given[1].env;
              var named = typeof config.recorder === 'string' && config.recorder ? config.recorder : __filename;
              if (own && typeof own === 'object' && !left &&
                  !(String(own.NODE_OPTIONS || '').indexOf(named) !== -1 && own.NANOLIZE_OWN_RELEASE_WATCH === told)) {
                left = true;
                write();
              }
            } catch (error) {}
            return construct(target, given, fresh);
          }
        });
      }
    } catch (error) {}
    // (An ES module's "import {readFileSync} from 'fs'" gets what stands in: Node makes the module's
    // names when it is first imported, which is after this file.)
    try {
      delete require.cache[__filename];
    } catch (error) {}
    write(); // what it read so far: nothing; and, with that whole, the file that says there is a record
  } catch (error) {}
})();
