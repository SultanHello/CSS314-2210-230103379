"""Validate empirical trials, print the results, or run the Git submission workflow."""

import argparse
from collections import Counter, defaultdict
import json
import math
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import re
import statistics
import subprocess
import sys

from bench_common import ROOT, WORKERS

MIN_SECONDS = 5700
TASKS = [
    ("task1_mc.py", ("mc",), 3),
    ("task2_membw.py", ("memory",), 2),
    ("task3_serial_dom.py", ("merge",), 2),
    ("task4_nbody_weak.py", ("ipc", "shared_memory"), 1),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(left, right):
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)


def usage_ok(entry):
    return (
        isinstance(entry["pid"], int) and entry["pid"] > 0
        and all(math.isfinite(entry[k]) and entry[k] >= 0 for k in
                ("user_s", "system_s", "ru_maxrss", "peak_rss_bytes", "ru_nvcsw", "ru_nivcsw"))
    )


def verify_task(log_dir, task, modes, repeats, smoke):
    path = log_dir / f"task{task}.jsonl"
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    expected = Counter((p, mode, t) for p in WORKERS for mode in modes
                       for t in range(1, repeats + 1))
    actual = Counter((r["p"], r["mode"], r["trial"]) for r in rows)
    require(actual == expected, f"{path.name}: missing, duplicate or unexpected trials.")
    sizes = {r["w1"] for r in rows}
    require(len(sizes) == 1, f"{path.name}: the workload per worker changed.")
    n1 = sizes.pop()
    require(type(n1) is int and n1 > 0, f"{path.name}: invalid workload size.")
    baselines = {mode: statistics.mean(r["Tp_s"] for r in rows
                                       if r["p"] == 1 and r["mode"] == mode)
                 for mode in modes}
    base_work = n1 * (n1 - 1) * 25 if task == 4 else n1
    hashes = defaultdict(set)
    for r in rows:
        p = r["p"]
        label = f"{path.name}, p={p}, {r['mode']}, trial {r['trial']}"
        require(r["task"] == task and r["smoke"] is smoke, f"{label}: wrong task/run type.")
        require(r["host"] and type(r["logical_cpus"]) is int and r["logical_cpus"] > 0,
                f"{label}: missing host telemetry.")
        require(r["started_at_ns"] < r["finished_at_ns"], f"{label}: invalid chronology.")
        phases = [r[key] for key in ("Tsetup_s", "Tparallel_s", "Treduce_s")]
        elapsed = r["Tp_s"]
        require(elapsed > 0 and all(math.isfinite(v) and v >= 0 for v in phases)
                and close(sum(phases), elapsed)
                and close((r["perf_end_ns"] - r["perf_start_ns"]) / 1e9, elapsed),
                f"{label}: inconsistent timing.")
        require(close(r["alpha"], (phases[0] + phases[2]) / elapsed)
                and close(r["Eweak"], baselines[r["mode"]] / elapsed)
                and close(r["Sscaled"], p - r["alpha"] * (p - 1)),
                f"{label}: inconsistent scaling metrics.")
        pids = r["worker_pids"]
        require(len(pids) == p and len(set(pids)) == p and r["pid"] not in pids
                and sorted(worker["pid"] for worker in r["workers"]) == pids
                and r["parent"]["pid"] == r["pid"]
                and all(usage_ok(stats) for stats in [r["parent"], *r["workers"]]),
                f"{label}: inconsistent process telemetry.")
        if task == 4:
            n = round(math.sqrt(p) * n1)
            require(r["particles"] == n and r["steps"] == 25
                    and r["work"] == 25 * n * (n - 1), f"{label}: incorrect pair count.")
        else:
            require(r["work"] == p * n1, f"{label}: incorrect work.")
        if task == 2:
            require(r["sweeps"] == 40 and r["bytes_per_worker"] == 8 * n1
                    and r["total_bytes"] == p * 8 * n1, f"{label}: incorrect memory footprint.")
        if task == 3:
            require(0 <= r["unique"] <= r["retained"] <= r["work"]
                    and r["correlations"] == p * (p - 1) // 2,
                    f"{label}: inconsistent aggregation counts.")
        require(re.fullmatch(r"[0-9a-f]{64}", r["sha256"]), f"{label}: invalid SHA-256.")
        hashes[p].add(r["sha256"])
        r["work_ratio"] = r["work"] / base_work
    require(all(len(values) == 1 for values in hashes.values()),
            f"{path.name}: repeated output hashes differ at the same p.")
    return rows


def summarize(log_dir, smoke=False):
    rows = []
    for task, (_, modes, repeats) in enumerate(TASKS, 1):
        rows.extend(verify_task(log_dir, task, modes, repeats, smoke))
    require(len({(r["host"], r["logical_cpus"]) for r in rows}) == 1,
            "Experiments were recorded on different hosts or CPU configurations.")
    for previous, current in zip(rows, rows[1:]):
        require(previous["finished_at_ns"] <= current["started_at_ns"],
                "Trials overlap or are not in chronological order.")
    baseline = next(r["Tp_s"] for r in rows if r["task"] == 1 and r["p"] == r["trial"] == 1)
    require(smoke or 180 <= baseline <= 210, "Task 1 calibration outside 180-210 seconds.")
    total = sum(row["Tp_s"] for row in rows)
    span = (rows[-1]["finished_at_ns"] - rows[0]["started_at_ns"]) / 1e9
    rule = f"Runtime: {total:.2f} s across {len(rows)} trials, elapsed window: {span:.2f} s."
    require(smoke or min(span, total) >= MIN_SECONDS, f"{rule} Required: 5700 s.")
    print("SMOKE TEST ONLY" if smoke else "GUSTAFSON WEAK-SCALING RESULTS")
    print(rule)
    print("Task 4: IPC and shared-memory SHA-256 match at each worker count.")
    print("Task  Mode           p  W(p)/W1     Tp(s)      alpha      Eweak    Sscaled  Trials")
    print("----  -------------  -  -------  --------  ---------  ---------  ---------  ------")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task"], row["mode"], row["p"]].append(row)
    for (task, mode, p), group in grouped.items():
        duration, alpha, speedup = [
            statistics.mean(row[key] for row in group)
            for key in ("Tp_s", "alpha", "Sscaled")
        ]
        efficiency = statistics.mean(r["Tp_s"] for r in grouped[task, mode, 1]) / duration
        ratio = group[0]["work_ratio"]
        print(f"{task:4}  {mode:13}  {p}  {ratio:7.3f}  {duration:8.3f}  {alpha:9.5f}"
              f"  {efficiency:9.5f}  {speedup:9.5f}  {len(group):6}")
    print("Verification passed.")


def git(*args, **kwargs):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, **kwargs)


def preflight():
    for field in ("user.name", "user.email"):
        try:
            git("config", "--get", field, stdout=subprocess.DEVNULL)
        except subprocess.CalledProcessError as error:
            raise ValueError(f"Set git config {field} before the official run.") from error
    # Check the actual dependency before spending the 95+ minutes on the benchmark.
    probe = SharedMemory(create=True, size=16)
    try:
        probe.close()
    finally:
        probe.unlink()


def run_all():
    log_dir = ROOT / "logs"
    present = [i for i in range(1, len(TASKS) + 1) if (log_dir / f"task{i}.jsonl").exists()]
    require(not present, "This folder already contains official logs. Use a fresh extracted copy.")
    if not (ROOT / ".git").exists():
        git("init")
    preflight()
    source_files = ["bench_common.py", "verify_gustafson.py", *(task[0] for task in TASKS)]
    git("add", "--", *source_files)
    git("commit", "--only", "--allow-empty", "-m", "Initialize Gustafson scaling laboratory", "--", *source_files)
    for task, (file_name, modes, repeats) in enumerate(TASKS, 1):
        subprocess.run([sys.executable, str(ROOT / file_name)], cwd=ROOT, check=True)
        log_file = f"logs/task{task}.jsonl"
        git("add", "--", log_file)
        git("commit", "--only", "-m", f"Record Task {task} raw benchmark telemetry", "--", log_file)
        verify_task(log_dir, task, modes, repeats, False)
    result = subprocess.run([sys.executable, str(Path(__file__).resolve())],
                            cwd=ROOT, check=True, capture_output=True)
    subprocess.run(["tee", str(ROOT / "RESULTS.txt")], cwd=ROOT, input=result.stdout, check=True)
    git("add", "--", "RESULTS.txt")
    git("commit", "--only", "-m", "Add verified weak-scaling results", "--", "RESULTS.txt")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--run-all", action="store_true", help="Start a fresh official run.")
    commands.add_argument("--smoke", action="store_true", help="Validate smoke logs separately.")
    args = parser.parse_args()
    try:
        if args.run_all:
            run_all()
        else:
            summarize(ROOT / ("smoke-logs" if args.smoke else "logs"), args.smoke)
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Verification/run failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr.decode(errors="replace"), file=sys.stderr, end="")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
