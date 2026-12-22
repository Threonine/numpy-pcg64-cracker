# NumPy PCG64 Seed Recovery

Proof-of-concept state and seed recovery for **`PCG64` (`PCG-XSL-RR-128/64`) with an unknown increment**—the default generator behind C++ `pcg64` and NumPy's `np.random.default_rng()`.

Each `PCG64` output is 64 bits, generated from a **128-bit internal state** and a **127-bit odd increment** (**255 secret bits** in total). In NumPy, `default_rng()` derives both parameters from a single **128-bit root seed** (`SeedSequence.entropy`).

Compared with the only prior attack ([Bouillaguet, Martinez, and Sauvage, ToSC 2020](https://doi.org/10.13154/tosc.v2020.i3.175-196)):

1. **Supercomputer → Laptop (~5,670× faster):** Cuts the 64-output challenge from thousands of core-hours down to **~40 core-minutes**, and recovers seeds from longer streams in seconds.
2. **Minimal output counts (`D < 64`):** Eliminates ToSC 2020's 64-output final lattice step:
   - **General 255-bit `(state, increment)`:** **7 outputs** on a laptop (~10.4 core-hours), or down to **4 outputs** (`4 × 64 = 256` bits, the information-theoretic minimum) at cluster scale (~165,000 core-hours).
   - **NumPy 128-bit seed:** **3 outputs** (`3 × 64 = 192` bits = 24 bytes) on a laptop (~27.2 core-hours).
3. **Direct `float64` support (`rng.random()`):** Recovers the state and seed directly from 53-bit uniform floats (where the lower 11 bits of each 64-bit output are discarded), which prior work could not handle.

| Benchmark / Capability | [ToSC 2020](https://github.com/cbouilla/pcg) | Our work |
| --- | --- | --- |
| **Speed on 64 `uint64` outputs** (AMD Zen 4) | 3,770 core-hours (~20,000 CPU-h on Jean Zay) | **39.9 core-minutes** (198 MiB) / **45.0 core-minutes** (3.52 MiB) |
| **Min outputs — general 255-bit `(state, increment)`** | 64 `uint64` outputs (512 B) | **7 outputs** on a laptop (10.4 core-h); **4 outputs** theoretical minimum (165k core-h) |
| **Min outputs — NumPy 128-bit seed** | 64 `uint64` outputs (512 B) | **3 outputs (24 B)** on a laptop (~27.2 core-h) |
| **53-bit `float64` streams** (`Generator.random()`) | Not supported | **Supported** (`64` floats in ~45.4 core-h down to `16,384` floats in ~9.2 core-min) |

## Quickstart

**Requirements:** x86-64 Linux, GCC with OpenMP, Python 3, NumPy 1.25+.

```bash
make
```

```python
import numpy as np
from pcg64 import recover_seed

rng = np.random.default_rng()
samples = rng.random(16_384)          # or rng.bit_generator.random_raw(8_192)

seed = recover_seed(samples)
assert seed == rng.bit_generator.seed_seq.entropy
print(hex(seed))
```

`pcg64.py` defaults to 2 OpenMP threads; set `OMP_NUM_THREADS` to use more cores:

```bash
OMP_NUM_THREADS=8 python3 -c "import numpy as np, pcg64; rng = np.random.default_rng(); assert pcg64.recover_seed(rng.bit_generator.random_raw(8_192)) == rng.bit_generator.seed_seq.entropy"
```

## Included PoC Modes

This repository is a minimal **proof of concept**, not a general-purpose solver library. Out of the box, `recover_seed()` only wires up three fixed-length presets for consecutive outputs **starting from the first draw** of a fresh `np.random.default_rng()` (or `PCG64(seed)` with integer `0 <= seed < 2**128`):

| Input call | Array dtype & length | Expected work (Zen 4) | Memory / worker |
| --- | --- | --- | --- |
| `rng.bit_generator.random_raw(8_192)` | `uint64`, `8,192` (64 KiB) | ~1.2 core-minutes | 2.13 MiB |
| `rng.random(16_384)` *(unmodified floats)* | `float64`, `16,384` (128 KiB) | ~9.2 core-minutes *(60 s observed on 2 cores)* | 524 KiB |
| `rng.bit_generator.random_raw(3)` | `uint64`, `3` (24 B) | ~27.2 core-hours | 88 KiB |

The C binary `./pcg64-solve` (`uint64`, `float64`, or `three`) also reads raw little-endian values from `stdin` and writes the 16-byte little-endian seed to `stdout`.

> **Have a specific instance to solve?** If your stream has a different sample length, starts at a non-zero draw offset, or comes from C++ `pcg64` rather than NumPy `SeedSequence`, point your favorite coding agent at `src/solver.c` and `pcg64.py` and let it rewire the PoC for you.

## How It Works

Instead of running lattice CVP decoding on every rotation guess (ToSC 2020), we express short dual-lattice relations as separable sums and match two lists of candidate rotations via **meet-in-the-middle**, then reconstruct the full state and increment bit-by-bit along the **addition carry chain** without a high-dimensional final lattice.

For `Generator.random()`, `PCG64` XORs the two 64-bit halves of its 128-bit state, rotates right by the top 6 bits, and discards the lower 11 bits:

![PCG64 output and 53-bit float truncation](assets/output.png)

Undoing a candidate rotation shifts those 11 missing bits around the 64-bit ring. Whenever they avoid the narrow bit window required by the dual-lattice check (left), no extra guessing is needed:

![Overlap between discarded float bits and required state bits](assets/rotations.png)

*A detailed write-up of the method will be added later (though perhaps that is no longer necessary—you can just ask your agent to walk you through the code).*
