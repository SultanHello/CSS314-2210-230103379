"""Private 64-bit arrays, with 40 complete pseudo-random stride sweeps."""

from array import array
import hashlib
import math
import random
import sys
from functools import partial

from bench_common import digest, executor_trial, run_task, usage, usage_delta

SWEEPS = 40
UINT64_MASK = (1 << 64) - 1


def transform(args):
    length, worker_id = args
    before = usage()
    rng = random.Random(7103 + worker_id)
    values = array("Q", [rng.getrandbits(64)]) * length
    for _ in range(SWEEPS):
        stride = rng.randrange(1, length)
        while math.gcd(stride, length) != 1:
            stride = rng.randrange(1, length)
        index = rng.randrange(length)
        mask = rng.getrandbits(64)
        for _ in range(length):
            values[index] = ((values[index] ^ mask) + index) & UINT64_MASK
            index += stride
            if index >= length:
                index -= length
    if sys.byteorder == "big":
        values.byteswap()
    sha256 = hashlib.sha256(memoryview(values).cast("B")).hexdigest()
    return (worker_id, sha256), usage_delta(before)


def reduce_arrays(results, length):
    workers = len(results)
    return digest(results), {
        "work": workers * length, "bytes_per_worker": 8 * length,
        "total_bytes": workers * length * 8, "sweeps": SWEEPS,
    }


def kernel(n1, p, mode):
    return executor_trial(p, transform, [(n1, i) for i in range(p)],
                          partial(reduce_arrays, length=n1))


if __name__ == "__main__":
    # At least 32 MiB per worker for the real benchmark.
    run_task(2, kernel, ("memory",), 2, 4_194_304, 4_194_304, 150, 10, 128)
