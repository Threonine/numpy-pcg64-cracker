"""Recover integer seeds from NumPy PCG64 examples."""
import os
from pathlib import Path
import subprocess

import numpy as np


def recover_seed(outputs: np.ndarray) -> int:
    """Accept a fresh PCG64 stream seeded with one integer below 2**128."""
    x = np.asarray(outputs)
    sizes = {np.dtype("uint64"): (3, 8192), np.dtype("float64"): (16384,)}
    if x.dtype not in sizes:
        raise TypeError("Expected a uint64 or float64 array")
    if x.ndim != 1 or x.size not in sizes[x.dtype]:
        expected = " or ".join(map(str, sizes[x.dtype]))
        raise ValueError(f"Expected {expected} consecutive {x.dtype} values")
    if x.dtype == np.float64:
        if not np.all((x >= 0) & (x < 1)) or np.any(x * 2**53 != np.floor(x * 2**53)):
            raise ValueError("Use unmodified values from Generator.random()")

    exe = Path(__file__).resolve().with_name("pcg64-solve")
    if not exe.is_file():
        raise RuntimeError("Run make in the repository root first")
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "2")
    mode = "three" if x.size == 3 else x.dtype.name
    result = subprocess.run([exe, mode], input=x.tobytes(),
                            stdout=subprocess.PIPE, env=env)
    if result.returncode == 1:
        raise ValueError("No matching state found for these outputs")
    result.check_returncode()
    if len(result.stdout) != 16:
        raise RuntimeError("Incomplete seed returned by the solver")
    seed = int.from_bytes(result.stdout, "little")

    rng = np.random.Generator(np.random.PCG64(seed))
    replay = (rng.bit_generator.random_raw(x.size) if x.dtype == np.uint64
              else rng.random(x.size))
    if not np.array_equal(replay, x):
        raise ValueError("Recovered seed failed replay from the first draw")
    return seed
