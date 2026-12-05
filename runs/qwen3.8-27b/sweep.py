"""MAC Bench sweep for Qwen3.8-27B on local Docker + vLLM.

Conditions: single (k=1), board (k=2,4,8, the benchmark's team setting), nocomm (k=2,4,8, every board
message refused). Repeat 1 of everything runs before repeats 2-3. Trials already finished (result.json
present) are skipped, so the driver can be restarted at any time.

    python sweep.py [--max-agents 16] [--repeats 1] [--dry-run]
"""

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.home() / "multi-agent-coordination-bench"
TASKS = REPO / "tasks"
RUN = Path.home() / "mac-run"
JOBS = RUN / "jobs"
LOGS = RUN / "trial-logs"
HARBOR = RUN / "harness-env/bin/harbor"
ENV_FILE = RUN / "qwen.env"
NO_MESSAGES = TASKS / "seed-to-profit/task/environment/hub/no_messages_policy.py"
MIN_FREE_GB = 40

MODEL = ["--ak", "harness=claude-code", "--ak", "model=qwen3.8-27b",
         "--ek", "model_upstream=http://172.17.0.1:8000", "--ek", "budget_usd=1000000"]
GRADE = ["--ak", "grade_at=30m,1h,2h,3h,4h"]

# Per task: cwd, task path (k is substituted), extra --ek/--ak flags, from each task's README.
SPECS = {
    "caverescue": dict(cwd="caverescue/task", path="build-mah/caverescue-m{k}", extra=[
        "--ek", "hub_cpus=2", "--ek", "hub_memory_mb=8192", "--ek", "board_plugins=build-mah/cr_board.py",
        "--ak", "timeout_sec=14400", *GRADE], orch=lambda k: "mah/solo.py" if k == 1 else "async"),
    "chicago-skyline-survey": dict(cwd="chicago-skyline-survey", path="task", extra=[
        "--ek", "board_plugins=task/environment/hub/keepalive_plugin.py",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py"),
    "compressor-sprint": dict(cwd="compressor-sprint", path="task", extra=[
        "--ak", "timeout_sec=15300", "--ak", "grade_at=30m,1h,2h,3h"],
        orch="task/environment/hub/fixed_solo_resume.py"),
    "dxb-atc-live": dict(cwd="dxb-atc-live", path="task/build/dxb-atc-live", extra=[
        "--ek", "hub_cpus=3", "--ek", "hub_memory_mb=8192", "--ek", "hub_size_at=start",
        "--ek", "hub_state_dirs=/var/lib/dxb-atc",
        "--ek", "board_plugins=task/build/atc_hub_plugin.py,task/environment/hub/plugins/atc_plugin.py,"
                "task/environment/hub/plugins/keepalive_plugin.py",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py"),
    "holdout": dict(cwd="holdout", path="task", extra=[
        "--ek", "board_plugins=task/build/holdout_hub_plugin.py,task/environment/hub/game_plugin.py,"
                "task/environment/hub/keepalive_plugin.py",
        "--ek", "board_policy=task/environment/hub/board_policy.py", "--ek", "hub_state_dirs=/var/lib/holdout",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py",
        no_nocomm=True),  # the task already closes the board; nocomm would be the same run
    "legion": dict(cwd="legion", path="task", extra=[
        "--ek", "hub_cpus=8", "--ek", "hub_memory_mb=16384", "--ek", "hub_state_dirs=/var/lib/legion-hub",
        "--ek", "board_plugins=task/build/legion_hub_plugin.py,task/environment/hub/practice_plugin.py,"
                "task/environment/hub/keepalive_plugin.py",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py"),
    "mars-return": dict(cwd="mars-return", path="task", extra=[
        "--ek", "hub_cpus=16", "--ek", "hub_memory_mb=32768", "--ek", "hub_size_at=start",
        "--ek", "board_plugins=task/build/marsflight_hub_plugin.py,task/environment/hub/program_plugin.py,"
                "task/environment/hub/keepalive_plugin.py",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py"),
    "mindustry": dict(cwd="mindustry", path="task", extra=[
        "--ek", "board_plugins=task/build/mmf_hub_plugin.py,task/environment/hub/game_plugin.py,"
                "task/environment/hub/keepalive_plugin.py",
        "--ek", "hub_state_dirs=/var/lib/mindustry-many-fronts",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py"),
    "power-outage": dict(cwd="power-outage", path="task", extra=[
        "--ek", "hub_cpus=8", "--ek", "hub_memory_mb=16384", "--ek", "hub_state_dirs=/var/lib/blackstart-hub",
        "--ek", "board_plugins=task/environment/hub/operations_plugin.py,task/environment/hub/keepalive_plugin.py",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py"),
    "rna-secondary-structure": dict(cwd="rna-secondary-structure", path="task", extra=[
        "--ek", "board_plugins=task/environment/hub/keepalive_plugin.py",
        "--ak", "timeout_sec=14580", "--ak", "checkpoint_every_min=15", "--agent-timeout-multiplier", "1.25"],
        orch="task/environment/hub/keepalive.py"),
    "seed-to-profit": dict(cwd="seed-to-profit", path="task", extra=[
        "--ek", "hub_cpus=8", "--ek", "hub_memory_mb=16384", "--ek", "hub_size_at=start",
        "--ek", "hub_state_dirs=/var/lib/seedprofit-hub",
        "--ek", "board_plugins=task/build/seedprofit_hub_plugin.py,task/environment/hub/market_plugin.py,"
                "task/environment/hub/keepalive_plugin.py",
        "--ak", "timeout_sec=14400", *GRADE], orch="task/environment/hub/keepalive.py"),
    "spectrum-to-molecule": dict(cwd="spectrum-to-molecule", path="task", extra=[
        "--ek", "board_plugins=task/environment/hub/keepalive_plugin.py",
        "--ak", "timeout_sec=14580", "--agent-timeout-multiplier", "1.25"],
        orch="task/environment/hub/keepalive.py"),
}


def trials(repeats: int) -> list[dict]:
    out = []
    for rep in range(1, repeats + 1):
        batch = []
        for task, s in SPECS.items():
            batch.append(dict(task=task, cond="single", k=1, rep=rep))
            for k in (2, 4, 8):
                batch.append(dict(task=task, cond="board", k=k, rep=rep))
                if not s.get("no_nocomm"):
                    batch.append(dict(task=task, cond="nocomm", k=k, rep=rep))
        out += sorted(batch, key=lambda t: -t["k"])  # biggest teams first packs the agent cap better
    return out


def job_name(t: dict) -> str:
    return f"{t['task']}__{t['cond']}__k{t['k']}__r{t['rep']}"


def job_dir(t: dict) -> Path:
    return JOBS / job_name(t)


def done(t: dict) -> bool:
    # A trial counts only once the final verifier wrote a reward; infra failures get rerun.
    return any(job_dir(t).glob("*/verifier/reward.*"))


def command(t: dict) -> list[str]:
    s, k = SPECS[t["task"]], t["k"]
    orch = s["orch"](k) if callable(s["orch"]) else s["orch"]
    cmd = [str(HARBOR), "run", "-p", s["path"].format(k=k),
           "-e", "multi_agent_harness.harbor.environment:TeamEnvironment", "--ek", "backend=docker",
           "--ek", f"n_agents={k}",
           "-a", "multi_agent_harness.harbor.agent:TeamAgent", "--ak", f"orchestration={orch}",
           *MODEL, *s["extra"], "--agent-setup-timeout-multiplier", "3",
           "--env-file", str(ENV_FILE), "-o", str(JOBS), "--job-name", job_name(t)]
    if t["cond"] == "nocomm":
        cmd += ["--ek", f"board_policy={NO_MESSAGES}"]
    return cmd


READY = {  # build outputs a task needs before it can run; the driver holds its trials until they exist
    "caverescue": "caverescue/task/build-mah/caverescue-m{k}/task.toml",
    "rna-secondary-structure": "rna-secondary-structure/task/tests/hidden/SOURCE",
    "spectrum-to-molecule": "spectrum-to-molecule/task/tests/hidden/SOURCE",
}


def ready(t: dict) -> bool:
    marker = READY.get(t["task"])
    return marker is None or (TASKS / marker.format(k=t["k"])).exists()


def free_gb() -> float:
    import shutil
    return min(shutil.disk_usage(p).free for p in (Path.home(), Path("/var/lib/docker"))) / 1e9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-agents", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    queue = [t for t in trials(args.repeats) if not done(t)]
    if args.dry_run:
        for t in queue:
            print(job_name(t), "\n   ", shlex.join(command(t)))
        print(len(queue), "trials")
        return
    JOBS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    running: dict[str, tuple[subprocess.Popen, dict]] = {}
    status = RUN / "sweep-status.json"
    while queue or running:
        for name, (p, t) in list(running.items()):
            if p.poll() is not None:
                print(time.strftime("%F %T"), "finished", name, "rc", p.returncode, flush=True)
                del running[name]
        in_flight = sum(t["k"] for _, t in running.values())
        while queue and free_gb() > MIN_FREE_GB:
            nxt = next((t for t in queue if in_flight + t["k"] <= args.max_agents and ready(t)), None)
            if nxt is None:
                break
            queue.remove(nxt)
            if job_dir(nxt).exists():  # an earlier failed attempt: keep it, out of harbor's way
                (RUN / "failed-attempts").mkdir(exist_ok=True)
                job_dir(nxt).rename(RUN / "failed-attempts" / f"{job_name(nxt)}.{int(time.time())}")
            log = open(LOGS / f"{job_name(nxt)}.log", "a")
            p = subprocess.Popen(command(nxt), cwd=TASKS / SPECS[nxt["task"]]["cwd"], stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            running[job_name(nxt)] = (p, nxt)
            in_flight += nxt["k"]
            print(time.strftime("%F %T"), "started", job_name(nxt), "agents in flight", in_flight, flush=True)
        status.write_text(json.dumps({"time": time.strftime("%F %T"), "running": sorted(running),
                                      "queued": len(queue), "free_gb": round(free_gb(), 1)}, indent=1))
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
