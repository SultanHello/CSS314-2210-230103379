"""Weak scaling of a Monte Carlo integral over discretized Brownian paths."""

import hashlib
import math
import random

from bench_common import digest, executor_trial, login_identity, run_task, usage, usage_delta

POINTS = 32


def sample_paths(args):
    n, seed = args
    before = usage()
    rng = random.Random(seed)
    step_std = 1 / math.sqrt(POINTS)

    def payoffs():
        for _ in range(n):
            position = 0.0
            path_sum = 0.0
            for _ in range(POINTS):
                position += rng.gauss(0.0, step_std)
                path_sum += position
            yield math.exp(-((path_sum / POINTS) ** 2))

    total = math.fsum(payoffs())
    return (n, total), usage_delta(before)


def reduce_paths(results):
    samples = sum(n for n, _ in results)
    estimate = math.fsum(total for _, total in results) / samples
    return digest(results), {"work": samples, "estimate": estimate}


def kernel(n1, p, mode):
    identity = login_identity()
    args = [(n1, int(hashlib.sha256(f"{identity}:{i}".encode()).hexdigest(), 16))
            for i in range(p)]
    return executor_trial(p, sample_paths, args, reduce_paths)


if __name__ == "__main__":
    run_task(1, kernel, ("mc",), 3, 50_000, 1, 202, 8, 40)
