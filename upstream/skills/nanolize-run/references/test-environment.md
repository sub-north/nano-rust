# The test environment: repairs, and an interpreter the user supplied

Reference for step 0 of stage 01 of [nanolize-run](../SKILL.md). The step itself says how
the environment is proposed, created and used; this page has what follows when it is not
enough, and what stays the host's when the user supplied the interpreter.

## When the environment is not enough

Three things say so: a module that does not import, a test that fails for a missing
package, and tests that skip for want of a package or of a GPU build of one. They show
in the original test command and, for every selected capability, in the trial of step
11. Repair the environment before the review, without asking, attended or not:

- *A missing package*: `prepare_test_environment(path, <working root>/test-env,
  [<what is missing>], allow_execution=True, mode="add")`. The environment is kept,
  pip resolves the addition together with what the earlier rounds installed (a build
  you asked for stays), its isolation is checked again, and the receipt records the
  step. An environment takes three additions, which are the three rounds of repair a
  run has. It takes none after a creation whose install step failed (pip installed
  nothing then: a mistyped name is corrected in a new environment, not in an
  addition) and none after an installation that was cut off (by its time, or by
  `stop_nanolize_processes`, which ends a running installation too: `failed`,
  `preparation_interrupted`): make a new one then, in a new directory with the whole
  list, and name that directory wherever `test-env` is meant. An addition is also
  refused when fewer than two minutes of the 60 are left: go on with the environment
  as it is. Never install into an environment with a shell: its lock file and its
  receipt would no longer say what it holds.
- *A GPU build*: a build that lives on another package index (the CUDA builds of
  torch) is installed with `index_url` or `extra_index_urls`, at the creation or in an
  addition. Any index is yours to name without asking, as long as its URL is `https`
  and holds no credentials, no query and no `$`, backslash or quote (the URL of a
  direct reference, `name @ https://...`, holds no credentials and no query either).
  The receipt names each install step's index (`indexes`: the one you named, else the
  server's `PIP_INDEX_URL`, else pip's default; one that only a pip configuration
  file names is not read). Its `accelerators` says which build of torch, tensorflow,
  jax or cupy is installed (`cuda_tag`; null says that the distribution states no
  build, as NVIDIA's own builds and builds from source do not either: it is not
  "without CUDA"), never that a device is usable. Which build fits the GPUs is seen
  where the checks run: `nvidia-smi` on this machine, the trial of step 11 on a compute
  node.
- *A compiled extension or generated files*: code that imports a module the commit
  does not hold (C, C++, Cython or CUDA sources that a build compiles, generated
  modules) needs a preparation recipe, always: write it now, as stage 02 says for
  `prepare_checks`. Nothing else builds it for the checks, on the original or on a
  candidate.
- *A device*: tests that skip only because this machine has no GPU need nothing
  installed: their checks declare `gpus`, as above.

When tests start Python from another directory or run the project's console script, add
what they need to the environment, never to the repository: for example a `.pth` file in
`test-env` that makes the entries of `PYTHONPATH` absolute as an interpreter starts, and
a script in `test-env/bin` that calls the entry point with that interpreter; say what
you added.

## A Node environment

A Node environment (step 0, `ecosystem="node"`) takes no addition: what it holds is what the
project's lock file names. When it is not enough:

- **`status: "failed"`**. `reason` and `log_tail` say why. `fetch_node_failed`: no Node on
  `PATH` satisfies the project and the official build could not be fetched (no network, no
  build for this machine): name a Node with `node=`. `package_manager_missing`: the project
  is installed with pnpm or yarn and neither that program nor corepack is there.
  `install_dependencies_failed`: the package manager's own error is in `log_tail`; a lock
  file that does not match `package.json` is the project's to correct. Create the next
  environment in a new directory.
- **A refusal before anything is made** (a dependency from Git, a path that leaves the
  repository, a `package.json` that does not parse): tell the user what the message names.
  `git_dependencies=true` needs their word.
- **A test that fails on the original for a package in `install_scripts.packages`**: its
  install script did not run (a native add-on is not built). That check is no criterion;
  say so. No preparation recipe installs dependencies: the lent directory is read-only.
- **Cases skipped without a reason**: usually the project's own `it.skip` and `it.todo`,
  nothing the environment lacks.
- **A check that cannot write below `node_modules`** (a read-only file system, in the
  runner's own error): vite and vitest write their caches there, and a check gets a
  directory of its own only over one the installation holds. An environment made by an
  earlier version lacks the newer names (`.vite-temp`, `.vitest-cache`): prepare it again
  in a new directory. Every such directory is empty for each check.

## A test interpreter the user supplied

The preparation of stage 01, step 0 is skipped, and what it returns is found another
way. `propose_test_environment(path)` only reads the repository: its
`project.import_names` are the modules that `prepare_test_environment` would have
returned as `isolation.target_modules`. Declare the checks' runtime audits for them, and
with `agent=claude`, `agent=agy` or `agent=pi` name the supplied environment where the adapters' settings name
`test-env`.

Nothing has checked the supplied environment, so run its interpreter once from an empty
directory:

    <python> -I -c "import importlib.util, sys; print([n for n in sys.argv[1:] if importlib.util.find_spec(n)])" <modules>

It prints `[]` where the environment does not hold the target. A name it prints is
installed there (an editable installation too), and a check could import that copy
instead of the tree it runs in. (Where the copy lies in the folder the user works in, a
check on a candidate fails with "No module named ..." instead: that folder is out of
every check's and every author's sight.) Attended: tell the user which names, and go on
when they have taken the target out of that environment or agreed to an environment of
step 0.
Unattended: prepare the environment of step 0 instead, with the supplied interpreter as
its `python` and, as its requirements, what the supplied environment holds
(`<python> -m pip freeze`, without the target; a build with a tag such as `+cu124` with
its index), and say in `issues.md` what was taken over. Where a package that the
capabilities import cannot be installed so (a local path, a build made by hand), end the
run at stage 01 with that as the reason.
