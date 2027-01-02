#!/usr/bin/env python3
"""Read-only Orca workflow status and explicitly gated cleanup planning."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = "run_e32b25d861d5"
DEFAULT_TASK = "task_78724816a3b8"
DEFAULT_TERMINAL = "term_5d1b403c-380d-4732-81ce-f27c7531a292"
DEFAULT_WATCHER_DIR = Path("/tmp/opencode/of-ge-watcher")
DEFAULT_AUDIT_LOG = Path("/tmp/opencode/orca-workflow-closeout/reap-audit.jsonl")


def default_orca_bin():
    configured = os.environ.get("ORCA_IDE_BIN")
    if configured:
        return configured
    found = shutil.which("orca-ide")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "orca-ide"
    return str(candidate) if candidate.exists() else "orca-ide"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def result_data(payload):
    if isinstance(payload, dict) and isinstance(payload.get("result"), dict):
        return payload["result"]
    return payload if isinstance(payload, dict) else {}


def list_tasks(payload):
    return result_data(payload).get("tasks", []) or []


def list_workers(payload):
    return result_data(payload).get("workers", []) or []


def worker_is_failed_unreleased(worker):
    failed = worker.get("workerState") == "failed" or worker.get("dispatchStatus") in {
        "failed",
        "circuit_broken",
    }
    return bool(failed and worker.get("terminalState") != "released")


def select_reap_targets(workers, task_id=None, dispatch_ids=None, all_failed=False):
    dispatch_ids = set(dispatch_ids or [])
    selected = []
    for worker in workers:
        dispatch_id = worker.get("dispatchId")
        if dispatch_ids:
            if dispatch_id in dispatch_ids:
                selected.append(worker)
            continue
        if task_id:
            if worker.get("taskId") == task_id and worker_is_failed_unreleased(worker):
                selected.append(worker)
            continue
        if all_failed and worker_is_failed_unreleased(worker):
            selected.append(worker)
    return selected


def build_reap_actions(targets, environment="local", close_external_terminals=False):
    stop_actions = []
    close_actions = []
    seen_terminals = set()
    for worker in targets:
        dispatch_id = worker.get("dispatchId")
        task_id = worker.get("taskId")
        stop_actions.append(
            {
                "kind": "worker-stop",
                "dispatch_id": dispatch_id,
                "task_id": task_id,
                "argv": [
                    "orca-ide",
                    "orchestration",
                    "worker-stop",
                    "--environment",
                    environment,
                    "--dispatch",
                    dispatch_id,
                    "--json",
                ],
            }
        )
        resource = worker.get("resource") or {}
        terminal = worker.get("agentTerminalHandle")
        if (
            close_external_terminals
            and isinstance(terminal, str)
            and terminal.startswith("term_")
            and terminal not in seen_terminals
            and resource.get("ownershipState") == "external"
        ):
            seen_terminals.add(terminal)
            close_actions.append(
                {
                    "kind": "terminal-close",
                    "dispatch_id": dispatch_id,
                    "task_id": task_id,
                    "terminal": terminal,
                    "argv": [
                        "orca-ide",
                        "terminal",
                        "close",
                        "--environment",
                        environment,
                        "--terminal",
                        terminal,
                        "--json",
                    ],
                }
            )
    return stop_actions + close_actions


def parse_ps_line(line):
    parts = line.split(None, 5)
    if len(parts) < 6:
        return None
    pid, ppid, pgid, etime, stat, args = parts
    try:
        pid_i = int(pid)
        ppid_i = int(ppid)
        pgid_i = int(pgid)
    except ValueError:
        return None
    return {
        "pid": pid_i,
        "ppid": ppid_i,
        "pgid": pgid_i,
        "etime": etime,
        "stat": stat,
        "args": args,
    }


def scan_local_processes():
    output = subprocess.run(
        ["ps", "-eo", "pid=,ppid=,pgid=,etime=,stat=,args="],
        text=True,
        capture_output=True,
        check=False,
    ).stdout
    processes = []
    for line in output.splitlines():
        proc = parse_ps_line(line)
        if not proc:
            continue
        args = proc["args"]
        interesting = (
            "cursor-agent" in args
            or "of_ge_orca_watcher" in args
            or "opencode run --session ses_d3d8993" in args
        )
        if not interesting:
            continue
        cwd = None
        cwd_error = None
        try:
            cwd = os.readlink(f"/proc/{proc['pid']}/cwd")
        except OSError as exc:
            cwd_error = f"{type(exc).__name__}: {exc}"
        proc["cwd"] = cwd
        proc["cwd_error"] = cwd_error
        processes.append(proc)
    return processes


def read_watcher_state(watcher_dir=DEFAULT_WATCHER_DIR):
    watcher_dir = Path(watcher_dir)
    pid_file = watcher_dir / "watcher.pid"
    heartbeat = watcher_dir / "coordinator.heartbeat"
    log_file = watcher_dir / "watcher.log"
    state = {
        "dir": str(watcher_dir),
        "exists": watcher_dir.exists(),
        "pid": None,
        "pid_alive": False,
        "heartbeat_age_seconds": None,
        "log_lines": 0,
        "last_log_lines": [],
    }
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text(encoding="utf-8").strip())
            state["pid"] = pid
            state["pid_alive"] = Path(f"/proc/{pid}").exists()
        except (OSError, ValueError):
            pass
    if heartbeat.exists():
        state["heartbeat_age_seconds"] = round(time.time() - heartbeat.stat().st_mtime, 1)
    if log_file.exists():
        lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
        state["log_lines"] = len(lines)
        state["last_log_lines"] = lines[-12:]
    return state


def git_snapshot(root=ROOT):
    def git(*args):
        proc = subprocess.run(
            ["git", *args], cwd=root, text=True, capture_output=True, check=False
        )
        return proc.stdout.strip() if proc.returncode == 0 else None

    return {
        "root": str(root),
        "head": git("rev-parse", "HEAD"),
        "branch": git("branch", "--show-current"),
        "status_short": git("status", "--short"),
        "worktrees": git("worktree", "list"),
    }


def evidence_snapshot(root):
    root = Path(root)
    if not root.exists():
        return {"root": str(root), "exists": False}
    files = {}
    for name in ("summary.json", "summary.md", "matrix.exit"):
        path = root / name
        if path.exists():
            item = {"bytes": path.stat().st_size}
            if name != "matrix.exit":
                item["sha256"] = sha256_file(path)
            else:
                item["content"] = path.read_text(encoding="utf-8").strip()
            files[name] = item
    counts = {}
    for subdir, pattern in (("json", "*.json"), ("logs", "*"), ("npz", "**/*.npz")):
        target = root / subdir
        if target.exists():
            counts[subdir] = len(list(target.glob(pattern)))
    lock = root / "matrix.lock"
    return {
        "root": str(root),
        "exists": True,
        "matrix_lock_present": lock.exists(),
        "files": files,
        "counts": counts,
    }


class OrcaClient:
    def __init__(self, bin_path=None, environment="local"):
        self.bin_path = bin_path or default_orca_bin()
        self.environment = environment

    def run(self, args, check=True):
        proc = subprocess.run(
            [self.bin_path, *args], text=True, capture_output=True, check=False
        )
        payload = None
        if proc.stdout.strip():
            try:
                payload = json.loads(proc.stdout)
            except json.JSONDecodeError:
                payload = None
        if check and proc.returncode != 0:
            raise RuntimeError(
                f"orca command failed rc={proc.returncode}: {' '.join(args)}\n"
                f"stdout={proc.stdout[-1200:]}\nstderr={proc.stderr[-1200:]}"
            )
        if check and isinstance(payload, dict) and payload.get("ok") is False:
            raise RuntimeError(f"orca command returned ok=false: {proc.stdout[-2000:]}")
        return payload if payload is not None else {"raw_stdout": proc.stdout, "stderr": proc.stderr}

    def orchestration(self, command, *extra):
        return self.run(
            [
                "orchestration",
                command,
                "--environment",
                self.environment,
                *extra,
                "--json",
            ]
        )

    def run_show(self, run_id):
        return self.orchestration("run-show", "--id", run_id, "--full")

    def task_list(self, run_id):
        return self.orchestration("task-list", "--run", run_id, "--full")

    def worker_list(self, run_id, limit=100):
        return self.orchestration(
            "worker-list", "--run", run_id, "--limit", str(limit), "--full"
        )

    def terminal_show(self, terminal):
        return self.run(
            [
                "terminal",
                "show",
                "--environment",
                self.environment,
                "--terminal",
                terminal,
                "--json",
            ]
        )


def collect_status(args, client=None):
    client = client or OrcaClient(args.orca_bin, args.environment)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "run_id": args.run,
        "orca_bin": client.bin_path,
        "environment": args.environment,
        "orca": {},
        "local": {},
        "git": git_snapshot(ROOT),
    }
    try:
        run_payload = client.run_show(args.run)
        run = result_data(run_payload).get("run", {})
        report["orca"]["run"] = {
            "id": run.get("id"),
            "objective": run.get("objective"),
            "created_at": run.get("created_at"),
            "updated_at": run.get("updated_at"),
        }
    except Exception as exc:
        report["orca"]["run_error"] = str(exc)
    try:
        tasks = list_tasks(client.task_list(args.run))
        by_status = {}
        for task in tasks:
            by_status[task.get("status", "unknown")] = by_status.get(task.get("status", "unknown"), 0) + 1
        report["orca"]["tasks"] = {"count": len(tasks), "by_status": by_status}
    except Exception as exc:
        report["orca"]["tasks_error"] = str(exc)
    try:
        workers = list_workers(client.worker_list(args.run))
        needs_reap = select_reap_targets(workers, task_id=DEFAULT_TASK)
        report["orca"]["workers"] = {
            "count": len(workers),
            "failed_unreleased_for_default_task": len(needs_reap),
            "targets": [
                {
                    "dispatch_id": w.get("dispatchId"),
                    "task_id": w.get("taskId"),
                    "worker_state": w.get("workerState"),
                    "dispatch_status": w.get("dispatchStatus"),
                    "terminal_state": w.get("terminalState"),
                    "terminal": w.get("agentTerminalHandle"),
                }
                for w in needs_reap
            ],
        }
    except Exception as exc:
        report["orca"]["workers_error"] = str(exc)
    report["local"]["processes"] = scan_local_processes()
    report["local"]["watcher"] = read_watcher_state(args.watcher_dir)
    if args.evidence_root:
        report["evidence"] = evidence_snapshot(args.evidence_root)
    return report


def print_status_human(report):
    orca = report.get("orca", {})
    print(f"run={report['run_id']} orca={report['orca_bin']} env={report['environment']}")
    run = orca.get("run")
    if run:
        print(f"objective={run.get('objective')!r} updated={run.get('updated_at')}")
    if "run_error" in orca:
        print(f"run_error={orca['run_error']}")
    tasks = orca.get("tasks")
    if tasks:
        print(f"tasks={tasks['count']} by_status={tasks['by_status']}")
    if "tasks_error" in orca:
        print(f"tasks_error={orca['tasks_error']}")
    workers = orca.get("workers")
    if workers:
        print(
            "workers="
            f"{workers['count']} failed_unreleased_for_default_task="
            f"{workers['failed_unreleased_for_default_task']}"
        )
        for target in workers["targets"]:
            print(
                "  reap-candidate "
                f"{target['dispatch_id']} {target['worker_state']}/"
                f"{target['dispatch_status']}/{target['terminal_state']} "
                f"terminal={target['terminal']}"
            )
    if "workers_error" in orca:
        print(f"workers_error={orca['workers_error']}")
    watcher = report.get("local", {}).get("watcher", {})
    print(
        f"watcher pid={watcher.get('pid')} alive={watcher.get('pid_alive')} "
        f"heartbeat_age_s={watcher.get('heartbeat_age_seconds')} log_lines={watcher.get('log_lines')}"
    )
    for proc in report.get("local", {}).get("processes", []):
        print(
            f"process pid={proc['pid']} ppid={proc['ppid']} etime={proc['etime']} "
            f"cwd={proc.get('cwd')} cwd_error={proc.get('cwd_error')}"
        )
        print(f"  {proc['args'][:240]}")
    git = report.get("git", {})
    print(f"git={git.get('branch')} {git.get('head')}")
    if git.get("status_short"):
        print(git["status_short"])
    evidence = report.get("evidence")
    if evidence:
        print(f"evidence={evidence['root']} exists={evidence['exists']} counts={evidence.get('counts')}")
        for name, item in evidence.get("files", {}).items():
            print(f"  {name}: {item}")


def append_audit(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def cmd_status(args):
    report = collect_status(args)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_status_human(report)
    if args.strict:
        workers = report.get("orca", {}).get("workers", {})
        if workers.get("failed_unreleased_for_default_task", 0) or report.get("orca", {}).get("workers_error"):
            return 2
    return 0


def cmd_reap(args, client=None):
    client = client or OrcaClient(args.orca_bin, args.environment)
    workers = list_workers(client.worker_list(args.run, args.limit))
    targets = select_reap_targets(
        workers,
        task_id=None if args.dispatch or args.all_failed else (args.task or DEFAULT_TASK),
        dispatch_ids=args.dispatch,
        all_failed=args.all_failed,
    )
    actions = build_reap_actions(targets, args.environment, args.close_external_terminals)
    plan = {
        "run_id": args.run,
        "apply": args.apply,
        "close_external_terminals": args.close_external_terminals,
        "target_count": len(targets),
        "targets": [
            {
                "dispatch_id": w.get("dispatchId"),
                "task_id": w.get("taskId"),
                "worker_state": w.get("workerState"),
                "dispatch_status": w.get("dispatchStatus"),
                "terminal_state": w.get("terminalState"),
                "terminal": w.get("agentTerminalHandle"),
            }
            for w in targets
        ],
        "actions": actions,
    }
    if not args.apply:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    results = []
    for action in actions:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "action": action,
        }
        try:
            payload = client.run(action["argv"][1:])
            record["ok"] = True
            record["receipt"] = result_data(payload)
        except Exception as exc:
            record["ok"] = False
            record["error"] = str(exc)
        results.append(record)
        append_audit(args.audit_log, record)
        print(json.dumps(record, ensure_ascii=False, indent=2))
    failed = [r for r in results if not r["ok"]]
    return 1 if failed else 0


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--orca-bin", default=None)
    common.add_argument("--environment", default="local")
    common.add_argument("--run", default=DEFAULT_RUN)
    common.add_argument("--json", action="store_true")
    parser = argparse.ArgumentParser(
        prog="orca_workflow_status.py",
        description="Inspect Orca workflow state and plan/execute gated cleanup.",
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="command")
    status = subparsers.add_parser("status", parents=[common])
    status.add_argument("--strict", action="store_true")
    status.add_argument("--watcher-dir", default=str(DEFAULT_WATCHER_DIR))
    status.add_argument("--evidence-root", default=None)
    reap = subparsers.add_parser("reap", parents=[common])
    reap.add_argument("--task", default=DEFAULT_TASK)
    reap.add_argument("--dispatch", action="append")
    reap.add_argument("--all-failed", action="store_true")
    reap.add_argument("--apply", action="store_true")
    reap.add_argument("--close-external-terminals", action="store_true")
    reap.add_argument("--limit", type=int, default=100)
    reap.add_argument("--audit-log", default=str(DEFAULT_AUDIT_LOG))
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "reap":
        return cmd_reap(args)
    return cmd_status(args)


if __name__ == "__main__":
    raise SystemExit(main())
