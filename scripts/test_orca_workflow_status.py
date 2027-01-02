#!/usr/bin/env python3
"""Host-only tests for Orca workflow status/reap planning helpers."""

import contextlib
import io
import json
import pathlib
import sys
import tempfile
import unittest

SCRIPTS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import orca_workflow_status as ow  # noqa: E402


def worker(dispatch_id, task_id=ow.DEFAULT_TASK, *, state="failed", status="failed",
           terminal_state="retained", ownership="external", terminal="term_x"):
    return {
        "dispatchId": dispatch_id,
        "taskId": task_id,
        "workerState": state,
        "dispatchStatus": status,
        "agentTerminalHandle": terminal,
        "terminalState": terminal_state,
        "resource": {
            "ownershipState": ownership,
            "releaseState": "not_requested" if ownership == "external" else "released",
        },
    }


class SelectionTests(unittest.TestCase):
    def test_default_task_selects_only_failed_unreleased(self):
        workers = [
            worker("ctx_e96", terminal="term_5d1"),
            worker("ctx_7f95", terminal="term_5d1"),
            worker("ctx_324", status="circuit_broken", terminal_state="released",
                   ownership="released", terminal="structworker_x"),
            worker("ctx_ok", task_id="task_other", state="succeeded", status="completed"),
        ]
        selected = ow.select_reap_targets(workers, task_id=ow.DEFAULT_TASK)
        self.assertEqual([w["dispatchId"] for w in selected], ["ctx_e96", "ctx_7f95"])

    def test_explicit_dispatch_overrides_task_filter_and_failure_state(self):
        workers = [
            worker("ctx_a", task_id="task_a", state="succeeded", status="completed"),
            worker("ctx_b", task_id="task_b"),
        ]
        selected = ow.select_reap_targets(workers, dispatch_ids=["ctx_a"])
        self.assertEqual([w["dispatchId"] for w in selected], ["ctx_a"])

    def test_all_failed_requires_unreleased(self):
        workers = [
            worker("ctx_a"),
            worker("ctx_b", terminal_state="released", ownership="released"),
            worker("ctx_c", task_id="other"),
        ]
        selected = ow.select_reap_targets(workers, all_failed=True)
        self.assertEqual([w["dispatchId"] for w in selected], ["ctx_a", "ctx_c"])


class ActionTests(unittest.TestCase):
    def test_stop_actions_are_built_without_terminal_close_by_default(self):
        workers = [worker("ctx_a", terminal="term_ext")]
        actions = ow.build_reap_actions(workers)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0]["kind"], "worker-stop")
        self.assertIn("worker-stop", actions[0]["argv"])
        self.assertNotIn("terminal", actions[0]["argv"])

    def test_external_terminal_close_requires_explicit_flag(self):
        workers = [worker("ctx_a", terminal="term_ext")]
        actions = ow.build_reap_actions(workers, close_external_terminals=True)
        self.assertEqual([a["kind"] for a in actions], ["worker-stop", "terminal-close"])
        close = actions[1]
        self.assertEqual(close["terminal"], "term_ext")
        self.assertEqual(close["argv"][:2], ["orca-ide", "terminal"])
        self.assertIn("--terminal", close["argv"])
        self.assertIn("term_ext", close["argv"])

    def test_owned_structured_terminal_is_not_closed_as_external(self):
        workers = [
            worker(
                "ctx_a",
                terminal="structworker_x",
                ownership="owned",
            )
        ]
        actions = ow.build_reap_actions(workers, close_external_terminals=True)
        self.assertEqual([a["kind"] for a in actions], ["worker-stop"])

    def test_stops_precede_unique_external_terminal_close(self):
        workers = [
            worker("ctx_a", terminal="term_shared"),
            worker("ctx_b", terminal="term_shared"),
        ]
        actions = ow.build_reap_actions(workers, close_external_terminals=True)
        self.assertEqual(
            [(a["kind"], a.get("dispatch_id"), a.get("terminal")) for a in actions],
            [
                ("worker-stop", "ctx_a", None),
                ("worker-stop", "ctx_b", None),
                ("terminal-close", "ctx_a", "term_shared"),
            ],
        )


class ParsingTests(unittest.TestCase):
    def test_parse_ps_line(self):
        line = "263409 263155 263409 1-08:32:04 Sl+ /home/developer/.local/bin/cursor-agent --yolo"
        proc = ow.parse_ps_line(line)
        self.assertEqual(proc["pid"], 263409)
        self.assertEqual(proc["ppid"], 263155)
        self.assertEqual(proc["pgid"], 263409)
        self.assertEqual(proc["etime"], "1-08:32:04")
        self.assertIn("cursor-agent", proc["args"])

    def test_parse_invalid_ps_line(self):
        self.assertIsNone(ow.parse_ps_line("bad line"))

    def test_sha256_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = pathlib.Path(td) / "x.txt"
            path.write_text("abc", encoding="utf-8")
            self.assertEqual(
                ow.sha256_file(path),
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_result_data_accepts_full_or_concise_orca_payload(self):
        payload = {"ok": True, "result": {"workers": []}}
        self.assertEqual(ow.list_workers(payload), [])
        self.assertEqual(ow.list_workers({"workers": [{"id": 1}]}), [{"id": 1}])


class CliPlanTests(unittest.TestCase):
    def test_reap_dry_run_does_not_apply_actions(self):
        parser = ow.build_parser()
        args = parser.parse_args(["reap", "--dispatch", "ctx_a"])

        class DryRunClient:
            def __init__(self):
                self.run_calls = []

            def worker_list(self, *_a, **_kw):
                return {"result": {"workers": [worker("ctx_a", task_id="task_a")]}}

            def run(self, argv):
                self.run_calls.append(argv)
                raise AssertionError("dry-run must not execute Orca mutations")

        client = DryRunClient()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = ow.cmd_reap(args, client)
        self.assertEqual(rc, 0)
        self.assertEqual(client.run_calls, [])

    def test_reap_plan_json_contains_safety_flags(self):
        parser = ow.build_parser()
        args = parser.parse_args(["reap", "--task", ow.DEFAULT_TASK])

        class FakeClient:
            def worker_list(self, *_a, **_kw):
                return {
                    "result": {
                        "workers": [
                            worker("ctx_e96", terminal="term_5d1"),
                            worker("ctx_324", terminal_state="released", ownership="released"),
                        ]
                    }
                }

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            rc = ow.cmd_reap(args, FakeClient())
        self.assertEqual(rc, 0)
        plan = json.loads(stdout.getvalue())
        self.assertFalse(plan["apply"])
        self.assertFalse(plan["close_external_terminals"])
        self.assertEqual(plan["target_count"], 1)
        self.assertEqual(plan["actions"][0]["kind"], "worker-stop")


if __name__ == "__main__":
    unittest.main(verbosity=2)
