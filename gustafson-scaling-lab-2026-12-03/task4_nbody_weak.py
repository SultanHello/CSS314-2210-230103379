"""Deterministic N-body benchmark with serialized and shared-memory state."""

from array import array
import hashlib
import math
from multiprocessing.shared_memory import SharedMemory
import os
from queue import Empty
import random
import sys
import time

from bench_common import SPAWN, run_task, usage, usage_delta

STEPS = 25
_ipc_barrier = None
_ipc_before = None


def initial_state(n):
    rng = random.Random(39477)
    return array("d", (rng.uniform(-1, 1) for _ in range(3 * n)))


def compute(state, start, stop):
    result = array("d")
    end = len(state)
    for i in range(3 * start, 3 * stop, 3):
        x, y, z = state[i], state[i + 1], state[i + 2]
        fx = fy = fz = 0.0
        for j in range(0, end, 3):
            if i == j:
                continue
            dx = state[j] - x
            dy = state[j + 1] - y
            dz = state[j + 2] - z
            r2 = dx * dx + dy * dy + dz * dz + .02
            force = 1.0 / (r2 * math.sqrt(r2))
            fx += dx * force
            fy += dy * force
            fz += dz * force
        scale = .0005 / (end // 3)
        result.extend((x + scale * fx, y + scale * fy, z + scale * fz))
    return result


def _init_ipc(barrier, ready):
    global _ipc_barrier, _ipc_before
    _ipc_before = usage()
    _ipc_barrier = barrier
    ready.put(os.getpid())


def _ipc_step(args):
    source, start, stop, first_step = args
    if first_step:
        _ipc_barrier.wait()
    return compute(source, start, stop), usage_delta(_ipc_before)


def ipc(p, state, bounds):
    ready = SPAWN.Queue()
    barrier = SPAWN.Barrier(p, timeout=90)
    pool = SPAWN.Pool(p, initializer=_init_ipc, initargs=(barrier, ready))
    try:
        pids = sorted(ready.get(timeout=90) for _ in range(p))
        setup_end = time.perf_counter_ns()
        by_pid = {}
        for step in range(STEPS):
            items = pool.map(_ipc_step, [(state, start, stop, step == 0)
                                         for start, stop in bounds], chunksize=1)
            state = array("d")
            for segment, worker in items:
                state.extend(segment)
                by_pid[worker["pid"]] = worker
        parallel_end = time.perf_counter_ns()
        pool.close()
        pool.join()
        return setup_end, parallel_end, state, list(by_pid.values()), pids
    except BaseException:
        pool.terminate()
        pool.join()
        raise
    finally:
        ready.close()
        ready.join_thread()


def _shared_worker(name, length, start, stop, barrier, ready, go, results):
    before = usage()
    shared = SharedMemory(name=name)
    data = shared.buf.cast("d")
    try:
        ready.put(os.getpid())
        if not go.wait(timeout=90):
            raise TimeoutError("Parent did not start the shared-memory trial.")
        for step in range(STEPS):
            source_offset = length * (step % 2)
            dest_offset = length - source_offset
            with data[source_offset:source_offset + length] as source:
                segment = compute(source, start, stop)
            data[dest_offset + 3 * start:dest_offset + 3 * stop] = segment
            barrier.wait()
        results.put(usage_delta(before))
    except BaseException:
        barrier.abort()
        raise
    finally:
        data.release()
        shared.close()


def collect(queue, processes, count):
    values = []
    while len(values) < count:
        try:
            values.append(queue.get(timeout=1))
        except Empty:
            if any(process.exitcode not in (None, 0) for process in processes):
                raise RuntimeError("An N-body worker exited unexpectedly.")
            if all(process.exitcode is not None for process in processes):
                raise RuntimeError("An N-body worker did not send its telemetry.")
    return values


def shared_memory(p, state, bounds):
    length = len(state)
    shared = SharedMemory(create=True, size=2 * length * state.itemsize)
    processes = []
    ready = SPAWN.Queue()
    results = SPAWN.Queue()
    go = SPAWN.Event()
    barrier = SPAWN.Barrier(p, timeout=300)
    try:
        with shared.buf.cast("d") as data:
            data[:length] = state
        for start, stop in bounds:
            process = SPAWN.Process(target=_shared_worker,
                                    args=(shared.name, length, start, stop, barrier,
                                          ready, go, results))
            process.start()
            processes.append(process)
        pids = sorted(collect(ready, processes, p))
        setup_end = time.perf_counter_ns()
        go.set()
        workers = collect(results, processes, p)
        parallel_end = time.perf_counter_ns()
        offset = length * (STEPS % 2)
        with shared.buf.cast("d") as data:
            with data[offset:offset + length] as final:
                state = array("d")
                state.frombytes(final.tobytes())
        for process in processes:
            process.join()
            if process.exitcode != 0:
                raise RuntimeError(f"An N-body worker exited with code {process.exitcode}.")
        return setup_end, parallel_end, state, workers, pids
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
            process.close()
        for queue in (ready, results):
            queue.close()
            queue.join_thread()
        shared.close()
        shared.unlink()


def kernel(n1, p, mode):
    n = round(math.sqrt(p) * n1)
    bounds = [(i * n // p, (i + 1) * n // p) for i in range(p)]
    if mode == "ipc":
        runner = ipc
    else:
        runner = shared_memory
    setup, parallel, state, workers, pids = runner(p, initial_state(n), bounds)
    if sys.byteorder == "big":
        state.byteswap()
    output_hash = hashlib.sha256(memoryview(state).cast("B")).hexdigest()
    return setup, parallel, output_hash, {
        "work": n * (n - 1) * STEPS, "particles": n, "steps": STEPS,
    }, workers, pids


if __name__ == "__main__":
    run_task(4, kernel, ("ipc", "shared_memory"), 1, 400, 8, 160, 10, 16, exponent=.5)
