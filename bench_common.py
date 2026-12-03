"""Shared timing, calibration and JSONL recording for the four benchmarks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import socket
import statistics
import sys
import time

WORKERS = (1, 2, 4, 8)
ROOT = Path(__file__).resolve().parent
SPAWN = multiprocessing.get_context("spawn")


def usage():
    current = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "pid": os.getpid(),
        "user_s": current.ru_utime,
        "system_s": current.ru_stime,
        "peak_rss_bytes": current.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "ru_maxrss": current.ru_maxrss,
        "ru_nvcsw": current.ru_nvcsw,
        "ru_nivcsw": current.ru_nivcsw,
    }


def usage_delta(before):
    after = usage()
    for field in ("user_s", "system_s", "ru_nvcsw", "ru_nivcsw"):
        after[field] = after[field] - before[field]
    return after


def login_identity():
    try:
        login = os.getlogin()
    except OSError:
        import pwd

        login = pwd.getpwuid(os.getuid()).pw_name
    return f"{os.uname().nodename}:{login}"


def digest(data):
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _ready(ready_queue, start):
    ready_queue.put(os.getpid())
    if not start.wait(timeout=90):
        raise TimeoutError("The process pool did not finish starting.")


def _warmup():
    return None


class Executor:
    """Start every process before beginning the measured parallel phase."""

    def __init__(self, p):
        self.ready_queue = SPAWN.Queue()
        start = SPAWN.Event()
        self.pool = ProcessPoolExecutor(p, mp_context=SPAWN, initializer=_ready,
                                        initargs=(self.ready_queue, start))
        try:
            warmups = [self.pool.submit(_warmup) for _ in range(p)]
            self.pids = sorted(self.ready_queue.get(timeout=90) for _ in range(p))
            start.set()
            for future in warmups:
                future.result()
        except BaseException:
            start.set()
            self.close()
            raise

    def all(self, worker, args):
        futures = [self.pool.submit(worker, item) for item in args]
        return [future.result() for future in futures]

    def close(self):
        self.pool.shutdown(cancel_futures=True)
        self.ready_queue.close()
        self.ready_queue.join_thread()


def executor_trial(p, worker, args, reduce):
    executor = Executor(p)
    try:
        setup_end = time.perf_counter_ns()
        results = executor.all(worker, args)
        parallel_end = time.perf_counter_ns()
        output_hash, details = reduce([result for result, _ in results])
        return setup_end, parallel_end, output_hash, details, [item[1] for item in results], executor.pids
    finally:
        executor.close()


def measure(kernel, n1, p, mode, trial):
    started_at_ns = time.time_ns()
    start = time.perf_counter_ns()
    parent_before = usage()
    setup_end, parallel_end, sha256, details, workers, pids = kernel(n1, p, mode)
    parent = usage_delta(parent_before)
    end = time.perf_counter_ns()
    elapsed = (end - start) / 1e9
    setup = (setup_end - start) / 1e9
    parallel = (parallel_end - setup_end) / 1e9
    reduce = (end - parallel_end) / 1e9
    alpha = (setup + reduce) / elapsed
    if len(workers) != p or sorted(worker["pid"] for worker in workers) != pids:
        raise RuntimeError("Each worker must report telemetry exactly once.")
    return {
        "trial": trial, "mode": mode, "p": p, "w1": n1, "pid": os.getpid(),
        "worker_pids": pids, "parent": parent, "workers": workers,
        "host": socket.gethostname(), "logical_cpus": os.cpu_count(),
        "started_at_ns": started_at_ns, "finished_at_ns": time.time_ns(),
        "perf_start_ns": start, "perf_end_ns": end,
        "Tsetup_s": setup, "Tparallel_s": parallel, "Treduce_s": reduce, "Tp_s": elapsed,
        "alpha": alpha, "sha256": sha256, **details,
    }


def calibrate(kernel, mode, initial, minimum, target, tolerance, exponent):
    size = max(minimum, initial)
    for _ in range(14):
        row = measure(kernel, size, 1, mode, 0)
        duration = row["Tp_s"]
        print(f"Calibration {mode}: W1={size:,}, {duration:.2f} s", flush=True)
        if abs(duration - target) <= tolerance:
            return size, row
        # Short pilots estimate throughput. Limit growth until the pilot is meaningful.
        parallel = row["Tparallel_s"]
        if duration < 2:
            factor = min(8, max(1.5, (target / max(duration, .001)) ** exponent))
        else:
            desired = max(.01, target - row["Tsetup_s"] - row["Treduce_s"])
            factor = min(8, (desired / max(parallel, .001)) ** exponent)
            if row["Treduce_s"] > parallel * .25:
                factor = (target / duration) ** exponent
        next_size = max(minimum, round(size * factor))
        if next_size == size:
            raise RuntimeError("Calibration reached the minimum or cannot improve.")
        size = next_size
    raise RuntimeError("Calibration did not converge to the required time window.")


def run_task(task, kernel, modes, repeats, initial, minimum, target, tolerance, smoke_size,
             exponent=1):
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Use small, separate test runs.")
    parser.add_argument("--log-dir", type=Path, default=ROOT / "logs")
    args = parser.parse_args()
    log_dir = ROOT / "smoke-logs" if args.smoke else args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    out = log_dir / f"task{task}.jsonl"
    if out.exists():
        raise SystemExit(f"Existing log: {out}. Start with a fresh run directory.")
    if args.smoke:
        n1, first = smoke_size, None
    else:
        n1, first = calibrate(kernel, modes[0], initial, minimum, target, tolerance, exponent)

    # The final successful calibration is also the first single-worker trial.
    # Average the single-worker repetitions before calculating weak efficiency.
    baselines = {}
    for p in WORKERS:
        for mode in modes:
            rows = []
            for trial in range(1, repeats + 1):
                label = f"Task {task} {mode} p={p} trial={trial}"
                if first is not None and p == 1 and mode == modes[0] and trial == 1:
                    row = {**first, "trial": trial}
                else:
                    print(f"{label}: running", flush=True)
                    row = measure(kernel, n1, p, mode, trial)
                rows.append(row)
                print(f"{label}: {row['Tp_s']:.2f} s", flush=True)
            if p == 1:
                baselines[mode] = statistics.mean(row["Tp_s"] for row in rows)
            with out.open("a", encoding="utf-8") as f:
                for row in rows:
                    row["Eweak"] = baselines[mode] / row["Tp_s"]
                    row["Sscaled"] = p - row["alpha"] * (p - 1)
                    row["task"] = task
                    row["smoke"] = args.smoke
                    f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
