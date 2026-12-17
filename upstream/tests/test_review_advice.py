# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The review's agent on kept code, and its advice: a few whole selections, each for a use it names.

Before: the agent on a review's page read the capability map and returned what to pin and what to
leave out. It knew nothing of code that is kept as the original's, and a person who did not know a
repository had to work out a scope alone. Now the map says what of each capability is kept and can
be (review_chat._capabilities), a selection names what its owner keeps so (``carried``), and the
agent can be asked for advice (review_chat.advise; the service's /api/advice): two to four whole
selections, each planned here as a submission would plan it, so that a page offers only what its
Submit takes. No model runs here: the agent's run is stood in for.
"""
import http.cookiejar
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, Request, build_opener

from nanolize import effort_runner, prompts, review_chat
from nanolize.execution import ExecutionController
from nanolize.execution_server import ADVICE_ROUTE, ReviewServer


def option(title, excluded=(), carried=(), locked=()):
    return {"title": title, "when": "When " + title.lower() + " is what you want.", "summary": "It does " + title.lower() + ".",
            "selection": {"locked": list(locked), "excluded": list(excluded), "carried": list(carried)}}


ADVICE = {"status": "completed", "result": {"options": [
    option("Core only", excluded=["extra", "kernel"]), option("Everything, kernel as it is", carried=["kernel"]),
    option("Drops a foundation", excluded=["core"]), option("Names nothing known", carried=["nowhere"])]}}


class Fixture(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="nanolize-advice-")))
        self.root = base / "repo"
        self.root.mkdir()
        (self.root / "core.py").write_text("def answer():\n    return 42\n")
        (self.root / "extra.py").write_text("def optional():\n    return True\n" + "# more\n" * 20)
        (self.root / "kernel.py").write_text("def fast(x):\n    return x * 2\n" + "# kernel\n" * 40)
        (self.root / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        for argv in [["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = {"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "description": "Optional helper", "paths": ["extra.py"]},
            {"id": "kernel", "label": "Kernel", "description": "The fast path", "paths": ["kernel.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"], "inputs": ["test_core.py"], "compare": "output"}]}
        self.state = base / "state"
        self.directory = base / "review"
        self.directory.mkdir()
        self.selection = {"locked": [], "excluded": []}
        self.candidates = [{"paths": ["kernel.py"], "files": 1, "tokens": 90, "kind": "processor_kernel", "by_rule": False,
                            "capabilities": ["kernel"], "hint": "numba kernels"}]

    def controller(self, **manifest):
        return ExecutionController(self.root, {**self.manifest, **manifest}, self.state / "jobs", runner_argv=[sys.executable, "-c", "pass"],
                                   allow_execution=True, strategy="fixed")

    def asked(self, run, **options):
        """What one call of the review's agent was asked: (the instructions, the context, the schema)."""
        calls = []
        with patch.object(effort_runner, "run_agent", side_effect=lambda *args, **kwargs: calls.append(args) or ANSWER_OR(run)):
            result = options.pop("call")()
        [(role, _, prompt, schema, _)] = calls
        self.assertEqual(role, "review_chat")
        return result, prompt.rsplit("\n", 1)[0], json.loads(prompt.splitlines()[-1]), schema


def ANSWER_OR(run):
    return run


class ContextTests(Fixture):
    def test_the_agent_reads_what_of_each_capability_is_kept_and_can_be_and_a_selection_names_what_its_owner_keeps(self):
        controller = self.controller(carry=["kernel.py"], carry_reasons={"kernel.py": "kept_by_rule"},
                                     carried_capabilities=[{"capability": "kernel", "reason": "kept_by_rule"}])
        chat = {"status": "completed", "result": {"reply": "Kept.", "selection": {"locked": [], "excluded": [], "carried": ["extra"]}, "view": None}}
        result, _, context, schema = self.asked(chat, call=lambda: review_chat.reply(
            controller, [{"role": "user", "text": "Keep the extra as it is"}], {**self.selection, "carried": []}, candidates=self.candidates))
        self.assertEqual(result["selection"], {"locked": [], "excluded": [], "carried": ["extra"]})
        by_id = {node["id"]: node for node in context["capabilities"]}
        self.assertEqual(by_id["kernel"]["kept"], {"state": "whole", "reason": "kept_by_rule"})
        self.assertEqual([by_id[name]["can_keep"] for name in ("core", "extra", "kernel")], [True, True, False])
        self.assertNotIn("kept", by_id["extra"])
        self.assertEqual(context["selection"], {"locked": [], "excluded": [], "carried": []})
        # What else could be kept, as the page lists it: kinds, capabilities and sizes, and no path.
        self.assertEqual(context["kept_candidates"], [{"kind": "processor_kernel", "capabilities": ["kernel"], "files": 1, "tokens": 90,
                                                       "hint": "numba kernels", "by_rule": False}])
        self.assertNotIn("kernel.py", json.dumps(context["kept_candidates"]))
        # The answer's selection names all three lists.
        self.assertEqual(schema["properties"]["selection"]["anyOf"][1]["required"], ["locked", "excluded", "carried"])
        # A page that says nothing of kept code keeps none, and one that names another field is refused.
        _, _, bare, _ = self.asked(chat, call=lambda: review_chat.reply(controller, [{"role": "user", "text": "hi"}], self.selection))
        self.assertEqual((bare["selection"]["carried"], bare["kept_candidates"]), ([], []))
        with self.assertRaisesRegex(ValueError, "selection"):
            review_chat.reply(controller, [{"role": "user", "text": "hi"}], {**self.selection, "kept": []})

    def test_the_chat_s_instructions_say_what_carried_is_and_when_to_offer_it(self):
        text = prompts.text("review_chat.prompt")
        for sentence in ("`carried` are the capabilities the person keeps as the original's code",
                         "a group has no code of its own, so list the capabilities under it",
                         "return the complete new selection in `selection`: all three lists in full",
                         "do not keep ordinary code so only because it is large",
                         "- `kept_candidates`: what else of the original could be kept as it is"):
            self.assertIn(sentence, text)


class AdviceTests(Fixture):
    def test_each_option_is_planned_as_a_submission_would_plan_it_and_what_cannot_be_taken_is_left_out(self):
        controller = self.controller()
        result, instructions, context, schema = self.asked(ADVICE, call=lambda: review_chat.advise(
            controller, self.selection, language="zh-CN", candidates=self.candidates))
        self.assertEqual(schema, review_chat.ADVICE_SCHEMA)
        self.assertEqual(instructions, prompts.text("review_chat.advice") + "\n\n" + prompts.text("review_chat.kept_names"))
        self.assertTrue(instructions.startswith("You are the assistant on a nanolize capability review page, asked for advice"))
        self.assertEqual((context["language"], context["selection"]), ("Simplified Chinese", {"locked": [], "excluded": [], "carried": []}))
        self.assertNotIn("conversation", context)
        self.assertEqual([node["can_keep"] for node in context["capabilities"]], [True, True, True])
        # Two of the four can be taken: one leaves a foundation out, one names a capability the plan has not.
        self.assertEqual(result["dropped"], 2)
        first, second = result["options"]
        self.assertEqual((first["title"], first["selection"]), ("Core only", {"locked": [], "excluded": ["extra", "kernel"], "carried": []}))
        self.assertEqual((first["kept"], first["of"], first["held"]), (1, 3, 0))
        self.assertEqual(second["selection"], {"locked": [], "excluded": [], "carried": ["kernel"]})
        self.assertEqual((second["kept"], second["held"], second["share"]), (3, 1, 100))
        self.assertTrue(0 < first["share"] < second["held_share"] < 100, (first, second))
        # What is kept so of a capability the option leaves out is not kept: it is not in the edition.
        gone = {"status": "completed", "result": {"options": [option("Kernel kept, and left out", excluded=["kernel"], carried=["kernel"])]}}
        result, _, _, _ = self.asked(gone, call=lambda: review_chat.advise(controller, self.selection))
        self.assertEqual(result["options"][0]["selection"], {"locked": [], "excluded": ["kernel"], "carried": []})

    def test_an_answer_with_nothing_to_take_and_a_run_without_an_answer_are_said(self):
        controller = self.controller()
        none = {"status": "completed", "result": {"options": [option("Drops a foundation", excluded=["core"])]}}
        result, _, _, _ = self.asked(none, call=lambda: review_chat.advise(controller, self.selection))
        self.assertEqual(result, {"error": "The agent proposed no selection this review can take. Please try again."})
        result, _, _, _ = self.asked({"status": "timed_out"}, call=lambda: review_chat.advise(controller, self.selection))
        self.assertIn("The agent did not answer (timed_out).", result["error"])
        with self.assertRaisesRegex(ValueError, "language"):
            review_chat.advise(controller, self.selection, language="fr")

    def test_the_advice_s_instructions_ask_for_uses_and_for_what_stays_as_the_original_s(self):
        text = prompts.text("review_chat.advice")
        for sentence in ("Two to four options that differ in what they are for, the most useful first.",
                         "Name each option by its use, not by its size.",
                         "In every option, decide what stays as the original's code.",
                         "never only because it is large",
                         "- `language`: the language to write `title`, `when` and `summary` in."):
            self.assertIn(sentence, text)


class ServiceTests(Fixture):
    def serve(self):
        self.served = self.controller()
        server = ReviewServer(self.served, auth_token="private-test-token-" + "A" * 48, document=b"<html>Review</html>",
                              directory=self.directory, candidates=self.candidates)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.opener = build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.opener.open(server.page_url, timeout=10).read()
        return server

    def ask(self, server, body=None, opener=None, origin=True):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json", **({"Origin": server.url} if origin else {})} if data else {}
        try:
            response = (opener or self.opener).open(Request(server.url + ADVICE_ROUTE, data=data, headers=headers), timeout=20)
        except HTTPError as error:
            response = error
        with response:
            return response.status, json.loads(response.read() or b"{}")

    def test_the_page_asks_once_reads_the_answer_again_without_a_run_and_asks_again_when_it_says_so(self):
        server = self.serve()
        self.assertEqual(self.ask(server), (200, {"status": "none"}))
        body = {"selection": self.selection, "language": "en"}
        self.assertEqual(self.ask(server, body, build_opener())[0], 401)  # no page cookie
        self.assertEqual(self.ask(server, body, origin=False)[0], 401)  # no same-origin header
        with patch.object(effort_runner, "run_agent", return_value=ADVICE) as run:
            status, answer = self.ask(server, body)
            self.assertEqual((status, answer["status"], answer["language"], len(answer["options"])), (200, "done", "en", 2))
            self.assertEqual(json.loads((self.directory / review_chat.ADVICE_RECORD).read_text()), answer)
            # What it answered is the review's advice: read again, by a request and by a reader, with no run.
            self.assertEqual(self.ask(server, body), (200, answer))
            self.assertEqual(self.ask(server), (200, answer))
            self.assertEqual(run.call_count, 1)
            # Asked again, or in another language, the agent runs.
            self.assertEqual(self.ask(server, {**body, "again": True})[1]["status"], "done")
            self.assertEqual(self.ask(server, {**body, "language": "zh-CN"})[1]["language"], "zh-CN")
            self.assertEqual(run.call_count, 3)
        # The agent was told what else could be kept, as the review holds it.
        self.assertEqual(json.loads(run.call_args.args[2].splitlines()[-1])["kept_candidates"][0]["kind"], "processor_kernel")
        # A run without an answer is said, and takes nothing away from what the review has.
        with patch.object(effort_runner, "run_agent", return_value={"status": "failed"}):
            status, failed = self.ask(server, {**body, "again": True})
        self.assertEqual((status, failed["status"]), (200, "failed"))
        self.assertEqual(self.ask(server)[1]["language"], "zh-CN")
        # A service that is started again finds the advice of its review.
        again = ReviewServer(self.served, auth_token="private-test-token-" + "B" * 48, document=b"<html>Review</html>", directory=self.directory)
        self.addCleanup(again.server_close)
        self.assertEqual(again.advice["status"], "done")
        self.assertFalse((self.state / "jobs" / "jobs").exists())  # it starts no job

    def test_what_is_no_request_for_advice_is_refused_before_any_run_and_a_busy_agent_says_so(self):
        server = self.serve()
        with patch.object(effort_runner, "run_agent", return_value=ADVICE) as run:
            for wrong in ({}, {"selection": {"locked": []}}, {"selection": self.selection, "language": "fr"},
                          {"selection": self.selection, "again": "yes"}, {"selection": self.selection, "more": 1}):
                self.assertEqual(self.ask(server, wrong)[0], 400, wrong)
            # The review's agent answers a few requests at once (its chat's bound): one more is asked to wait.
            for _ in range(2):
                server.chat_slots.acquire()
            self.assertEqual(self.ask(server, {"selection": self.selection})[0], 429)
            for _ in range(2):
                server.chat_slots.release()
            run.assert_not_called()
            self.assertEqual(self.ask(server, {"selection": self.selection})[1]["status"], "done")


if __name__ == "__main__":
    unittest.main()
