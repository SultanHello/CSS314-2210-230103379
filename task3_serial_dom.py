"""Synthetic collisions in truncated hashes followed by serial aggregation."""

from functools import partial
import hashlib
import heapq

from bench_common import digest, executor_trial, run_task, usage, usage_delta

HASH_ROUNDS = 192
BUCKETS = 4096
MAX_LAG = 512


def extract(args):
    count, worker_id = args
    before = usage()
    hits = []
    # Adjacent workers share a quarter of their candidates; each local range is unique.
    start = worker_id * (count - count // 4)
    for candidate in range(start, start + count):
        value = candidate.to_bytes(8, "little")
        for _ in range(HASH_ROUNDS):
            value = hashlib.sha256(value).digest()
        if value[2] & 15 == 0:
            bucket = int.from_bytes(value[:2], "little") % BUCKETS
            hits.append((bucket, candidate))
    return (worker_id, hits), usage_delta(before)


def aggregate(results, count):
    # Sort each run in the parent, then merge the runs in deterministic key order.
    # Deduplicate within a worker before counting bucket occupancy.
    occupancy = [[0] * BUCKETS for _ in results]
    runs = []
    for worker_id, hits in results:
        unique = set(hits)
        for bucket, _ in unique:
            occupancy[worker_id][bucket] += 1
        runs.append(sorted(unique))
    merged = []
    for item in heapq.merge(*runs):
        if not merged or item != merged[-1]:
            merged.append(item)
    # Discrete cross-correlation of bucket counts for all distinct worker pairs.
    cross = []
    for i, left in enumerate(occupancy):
        for j in range(i + 1, len(occupancy)):
            right = occupancy[j]
            sums = []
            for lag in range(-MAX_LAG, MAX_LAG + 1):
                shifted = right[lag % BUCKETS:] + right[:lag % BUCKETS]
                sums.append(sum(a * b for a, b in zip(left, shifted)))
            cross.append((i, j, sums))
    return digest((merged, cross)), {
        "work": count * len(results), "retained": sum(len(hits) for _, hits in results),
        "unique": len(merged), "correlations": len(cross),
    }


def kernel(n1, p, mode):
    return executor_trial(p, extract, [(n1, i) for i in range(p)],
                          partial(aggregate, count=n1))


if __name__ == "__main__":
    run_task(3, kernel, ("merge",), 2, 30_000, 1, 150, 10, 32)
