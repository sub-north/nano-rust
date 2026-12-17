# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A designed task supplies every input file it names.

Field report (python-dotenv): the examiner's final answer listed one placeholder fixture (path
"unused") while the task's prompt and its hidden acceptance needed
.task-effort/inputs/editor_development.env. The design was accepted, the suite was sealed, and the
first independent acceptance of the original was blocked ("required
.task-effort/inputs/editor_development.env was missing"): the baseline stayed unverified after a
design, a solver and a judge were paid.
"""
from pathlib import Path
import unittest
import warnings

import test_effort as fixture
from nanolize import effort, effort_runner, effort_schema, prompts
from nanolize.effort_schema import design_schema, task_suite

PLACEHOLDER = [{"path": "unused", "content": "\x1ewill never be used"}]
SUPPLIED = "a task supplies every input file it names as a fixture with its content, since nothing else is there"
SOLVER = ("names an input under .task-effort/inputs that is none of its fixtures, in text its solver reads "
          "(its prompt or a fixture); " + SUPPLIED)
JUDGE = "names an input under .task-effort/inputs that is no fixture of the task, in its rubric or a check; " + SUPPLIED
# How a check of an earlier job found its input: a name bound once, joined to the inputs' directory.
JOINED = ('import os\nROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))\n'
          'FIXTURE_NAME = "%s"\npath = os.path.join(ROOT, ".task-effort", "inputs", FIXTURE_NAME)\n'
          'assert os.path.isfile(path), "required input was missing"\n')


def files(*pairs):
    return [{"path": path, "content": content} for path, content in pairs]


def design(**changed):
    """One modify task as an agent designs it, with ``changed`` fields of it replaced."""
    return fixture.suite(**changed)


def reported():
    """The reported design: the task's prompt and its check name an input, and its fixtures are a placeholder."""
    return design(prompt="Keep comments when a key is edited. A sample file is provided at "
                         "`.task-effort/inputs/editor_development.env`; work on a copy of it.",
                  fixtures=PLACEHOLDER, checks=files(("accept.py", JOINED % "editor_development.env")))


def completed():
    """The reported design with the input it names among its fixtures."""
    return design(**{**reported()["tasks"][0], "fixtures": files(("editor_development.env", "# comment\nKEY=1\n"))})


class NamedInputTests(unittest.TestCase):
    def refused(self, tasks):
        with self.assertRaises(ValueError) as raised:
            task_suite(tasks, designed=True)
        return str(raised.exception)

    def accepted(self, tasks):
        return task_suite(tasks, designed=True)

    def test_the_reported_design_is_refused_and_the_same_design_with_its_inputs_is_valid(self):
        # Before: accepted (and sealed, and the original's first acceptance was blocked for the missing file).
        self.assertEqual(self.refused(reported()), "Task modify " + SOLVER)
        self.assertEqual(self.accepted(completed()), completed())

    def test_a_prompt_or_a_fixture_names_fixtures_of_its_task(self):
        named = "Read `.task-effort/inputs/%s` first."
        for prompt in (named % "sample.env", "Read .task-effort/inputs/sample.env.", "Copy .task-effort/inputs/data/",
                       "See (.task-effort/inputs/sample.env), then go on.", "读取 .task-effort/inputs/sample.env。"):
            with self.subTest(prompt=prompt):
                self.assertEqual(self.refused(design(prompt=prompt)), "Task modify " + SOLVER)
        index = files(("index.txt", "cases: .task-effort/inputs/cases/first.json\n"))
        self.assertEqual(self.refused(design(fixtures=index)), "Task modify " + SOLVER)

    def test_a_rubric_or_a_check_names_a_fixture_of_the_task(self):
        for changed in ({"rubric": "The solver left .task-effort/inputs/sample.env as it was."},
                        {"checks": files(("accept.py", 'assert open(".task-effort/inputs/sample.env").read()\n'))},
                        {"checks": files(("accept.py", JOINED % "sample.env"))},
                        {"checks": files(("accept.py", 'from pathlib import Path\nINPUTS = Path(__file__).resolve()'
                                          '.parents[2] / ".task-effort" / "inputs"\n'
                                          'assert (INPUTS / "cases" / "first.json").read_text()\n'))},
                        {"checks": files(("accept.py", 'from pathlib import Path\nassert Path(".task-effort", '
                                          '"inputs").joinpath("sample.env").exists()\n'))}):
            with self.subTest(changed=changed):
                self.assertEqual(self.refused(design(**changed)), "Task modify " + JUDGE)

    def test_inputs_a_design_supplies_are_named_in_every_spelling(self):
        supplied = files(("sample.env", "A=1\n"), ("cases/first.json", "{}\n"), ("my notes.txt", "n\n"),
                         (".task-effort/inputs/prefixed.env", "B=2\n"))
        prompt = ("A sample file is provided at `.task-effort/inputs/sample.env` (read-only). Read "
                  ".task-effort/inputs/sample.env. Then **.task-effort/inputs/cases/first.json**, everything under "
                  ".task-effort/inputs/cases/ and .task-effort/inputs/cases, .task-effort/inputs/my notes.txt, "
                  "/workspace/.task-effort/inputs/prefixed.env: and 读取.task-effort/inputs/sample.env文件。")
        check = (JOINED % "sample.env" + 'from pathlib import Path\nINPUTS = Path(ROOT) / ".task-effort" / "inputs"\n'
                 'CASE: str = "first.json"\nassert (INPUTS / "cases" / CASE).is_file()\n'
                 'assert str(INPUTS.joinpath("prefixed.env").resolve())\n')
        valid = design(prompt=prompt, fixtures=supplied, checks=files(("accept.py", check)),
                       rubric="Reads .task-effort/inputs/sample.env and leaves it unchanged.")
        self.assertEqual(self.accepted(valid)["tasks"][0]["prompt"], prompt)

    def test_what_names_no_certain_file_is_not_refused(self):
        # The directory alone, patterns and templates of names, and paths a check computes: nothing says which file.
        prompt = ("Never write under .task-effort/inputs/ or .task-effort/inputs. Inputs match "
                  ".task-effort/inputs/*.env, .task-effort/inputs/{name}.json or .task-effort/inputs/<case>; "
                  "see .task-effort/inputs/../scratch for your probes. The file sample.env is described below.")
        check = ('import glob, os\nfrom pathlib import Path\n'
                 'def read(name):\n    return open(os.path.join(".task-effort", "inputs", name)).read()\n'
                 'for case in ("a.json", "b.json"):\n    path = Path(".task-effort/inputs") / case\n'
                 'found = glob.glob(os.path.join(".task-effort", "inputs", "**", "sample.env"), recursive=True)\n'
                 'NEAR = Path(__file__).resolve().parents[1] / "inputs" / "sample.env"\n'
                 'text = f".task-effort/inputs/{case}"\nlisted = ", ".join([".task-effort", "inputs", "sample.env"])\n'
                 'CHOSEN = "one.env"\nCHOSEN = "two.env"\nlater = os.path.join(".task-effort", "inputs", CHOSEN)\n'
                 'assert True\n')
        valid = design(prompt=prompt, fixtures=[], checks=files(("accept.py", check)))
        self.assertEqual(self.accepted(valid), valid)
        unreadable = design(checks=files(("accept.py", "def broken(:\n")))  # no Python: the judge's finding
        self.assertEqual(self.accepted(unreadable), unreadable)

    def test_a_path_a_check_does_not_say_it_needs_is_not_refused(self):
        # Review: each was refused ("names an input ... that is no fixture of the task"), although the check
        # reads a fixture that is there, or goes on without the file it names.
        inputs = "from pathlib import Path\nimport os\nINPUTS = Path('.task-effort') / 'inputs'\n"
        for check, supplied in (
                # The beginning of a name, which the script goes on with.
                ("import os\nstem = os.path.join('.task-effort', 'inputs', 'editor')\n"
                 "assert open(stem + '_development.env').read()\n", "editor_development.env"),
                ("from pathlib import Path\nassert (Path('.task-effort') / 'inputs' / 'a').with_suffix('.env')"
                 ".read_text()\n", "a.env"),
                ("assert open('.task-effort/inputs/editor' + '_development.env').read()\n", "editor_development.env"),
                (inputs + "stem = INPUTS / 'editor'\nassert Path(str(stem) + '_development.env').read_text()\n",
                 "editor_development.env"),
                # A file the script only asks about, and reads where it is there.
                (inputs + "if (INPUTS / 'optional.env').exists():\n    assert (INPUTS / 'optional.env').read_text()\n",
                 "input.txt"),
                (inputs + "path = INPUTS / 'optional.env'\ntext = path.read_text() if path.is_file() else 'A=1'\n"
                 "assert text\n", "input.txt"),
                ("import os\nif os.path.exists('.task-effort/inputs/optional.env'):\n"
                 "    assert open('.task-effort/inputs/optional.env').read()\n", "input.txt"),
                (inputs + "path = INPUTS / 'optional.env'\nif not path.is_file():\n    path = None\n"
                 "assert path is None or path.read_text()\n", "input.txt"),
                (inputs + "assert not (INPUTS / 'absent.env').exists()\n", "input.txt"),  # it must not be there
                # A comment is no code, and a slash written twice is one.
                ("# The input may also be given as .task-effort/inputs/example.json.\nassert True\n", "input.txt"),
                ("assert open('.task-effort/inputs//input.txt').read()\n", "input.txt")):
            with self.subTest(check=check):
                valid = design(fixtures=files((supplied, "A=1\n")), checks=files(("accept.py", check)))
                self.assertEqual(self.accepted(valid), valid)

    def test_a_path_a_check_says_it_needs_stays_refused(self):
        inputs = "from pathlib import Path\nimport os, sys\nINPUTS = Path('.task-effort') / 'inputs'\n"
        for check in (
                inputs + "assert (INPUTS / 'required.env').exists()\n",
                inputs + "path = INPUTS / 'required.env'\nif not path.exists():\n"
                         "    raise SystemExit('required input was missing')\nassert path.read_text()\n",
                inputs + "path = os.path.join(os.getcwd(), '.task-effort', 'inputs', 'required.env')\n"
                         "if not os.path.isfile(path):\n    sys.exit('required input was missing')\n",
                inputs + "assert (INPUTS / 'cases' / 'first.json').read_text()\n",
                # The message of the reported check, alone and in a longer string.
                "import sys\nsys.exit('required .task-effort/inputs/editor_development.env was missing')\n",
                "why = 'x'\nprint(f'required .task-effort/inputs/editor_development.env was missing: {why}')\n",
                "why = 'x'\nprint('required .task-effort/inputs/editor_development.env was missing: ' + why)\n",
                "def broken(:\n    open('.task-effort/inputs/required.env')\n"):  # no Python: read as it is written
            with self.subTest(check=check):
                self.assertEqual(self.refused(design(checks=files(("accept.py", check)))), "Task modify " + JUDGE)

    def test_a_path_that_a_text_says_is_not_there_is_no_input_to_supply(self):
        # Review: "There is no `.task-effort/inputs/config.json`; build it yourself" was refused.
        for text in ("There is no `.task-effort/inputs/config.json`; build it yourself under `.task-effort/scratch`.",
                     "`.task-effort/inputs/absent.env` does not exist, and the command must then exit 2.",
                     "The tool exits 2 when `.task-effort/inputs/absent.env` is missing.",
                     "Run it without the file .task-effort/inputs/absent.env and expect exit 2.",
                     "Read `.task-effort/inputs//input.txt` first."):
            with self.subTest(text=text):
                valid = design(prompt="Change VALUE to 2. " + text, rubric=text + " The change is in core.py.")
                self.assertEqual(self.accepted(valid), valid)
        # Only what is said right beside the path is read; the other words say nothing of the file.
        for text in ("A sample is at `.task-effort/inputs/sample.env` (read-only input; do not modify it, work on copies).",
                     "There is no need to edit `.task-effort/inputs/sample.env`.",
                     "Read `.task-effort/inputs/sample.env`. It is missing a newline.",
                     "The file `.task-effort/inputs/sample.env` shows keys with missing values.",
                     # A solver that adds a file to its inputs fails its run (task_inputs_changed).
                     "Create `.task-effort/inputs/config.json` yourself.",
                     # Still refused, although the file is meant to be absent: nothing beside the path says so.
                     "`tool -f .task-effort/inputs/absent.env` must exit 2."):
            with self.subTest(text=text):
                self.assertEqual(self.refused(design(prompt="Change VALUE to 2. " + text)), "Task modify " + SOLVER)

    def test_reading_a_check_passes_on_none_of_the_compilers_warnings(self):
        # Review: parsing a model-written check wrote "SyntaxWarning: invalid escape sequence '\\d'" to the
        # stderr of the process that validates the design (a DeprecationWarning before Python 3.12).
        check = "import re\nassert re.match('\\d', '1')\n"
        self.assertIn("'\\d'", check)  # the script's own text: a backslash and a d in a plain string
        valid = design(checks=files(("accept.py", check)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(self.accepted(valid), valid)
        self.assertEqual([str(warning.message) for warning in caught], [])

    def test_an_owners_own_suite_and_a_frozen_suite_keep_the_validity_they_had(self):
        # A study reads its frozen suite again at every measurement; only an agent's new design is held to this.
        self.assertEqual(task_suite(reported()), reported())

    def test_the_refusal_names_the_task_and_the_rule_and_no_task_text(self):
        reason = self.refused(reported())
        for private in ("editor_development.env", "Keep comments", "accept.py", "unused"):
            self.assertNotIn(private, reason)

    def test_the_examiner_and_the_schema_of_its_answer_say_the_rule(self):
        text = prompts.text("examiner.prompt")
        for said in ("Supply every input file a task names as one of its fixtures, with its real content",
                     ".task-effort/inputs holds a task's fixtures and nothing else",
                     "such a design is rejected", "never list a placeholder fixture"):
            self.assertIn(said, text)
        schema = design_schema(["modify"], 1)
        fixtures = schema["properties"]["tasks"]["items"]["properties"]["fixtures"]
        self.assertEqual(fixtures["description"], prompts.text("examiner.schema.inputs_rule"))
        self.assertIn("never a placeholder", fixtures["description"])
        effort_runner._validate(design(), schema)  # a description is vocabulary a runner checks a result by

    def test_reading_a_check_is_bounded_whatever_it_joins(self):
        doubling = "\n".join(["N0 = '.task-effort/inputs/sample.env'"]
                             + ["N%d = N%d / N%d" % (index, index - 1, index - 1) for index in range(1, 60)])
        looping = "A = B\nB = A\nimport os\npath = os.path.join(A, '.task-effort', 'inputs', 'sample.env')\n"
        chain = "path = ROOT" + " / 'deep'" * 300 + " / '.task-effort' / 'inputs' / 'sample.env'\n"
        # A path handed from name to name three thousand times, and one name used by many others.
        handed = ("import os\nN0 = os.path.join('.task-effort', 'inputs', 'sample.env')\n"
                  + "".join("N%d = N%d\n" % (index, index - 1) for index in range(1, 3000)) + "open(N2999)\n")
        shared = ("import os\nA = os.path.join('.task-effort', 'inputs', 'sample.env')\n"
                  + "".join("B%d = A\nC%d = B%d\nD%d = B%d\n" % ((index,) * 5) for index in range(600)))
        for source in (doubling, looping, chain, handed, shared):
            self.assertLessEqual(effort_schema._joined_inputs(source), {"sample.env"})


class DesignedInputTests(fixture.EffortScenario):
    """A measurement whose examiner's design names its inputs."""

    def test_a_design_without_an_input_it_names_is_refused_before_it_is_frozen_or_any_solver_is_paid(self):
        with self.designing(reported()):
            result = self.measure(tasks=None, runs=1)
        # Before: the suite was sealed and a solver and a judge ran.
        self.assertEqual([call["role"] for call in self.calls], ["examiner"])
        self.assertEqual((result["status"], [stop["reason"] for stop in result["stops"]]),
                         ("incomplete", ["invalid_task_design"]))
        self.assertIn("Task modify " + SOLVER, result["stops"][0]["detail"])
        self.assertFalse((self.study / "suite.json").exists())

    def test_the_same_design_with_its_inputs_is_measured_on_them(self):
        seen = []

        def look(call):
            seen.append((call["role"], sorted(path.name for path in (Path(call["workspace"]) / ".task-effort/inputs").iterdir())))
        self.solve = self.judge = look
        with self.designing(completed()):
            result = self.measure(tasks=None, runs=1)
        self.assertEqual((result["status"], result["stops"]), ("measured", []))
        self.assertEqual(seen, [("solver", ["editor_development.env"]), ("judge", ["editor_development.env"])])
        self.assertEqual(effort._read(self.study / "suite.json"), completed())


if __name__ == "__main__":
    unittest.main()
