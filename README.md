# xeno_py

PyPI distribution: **`xenocodec`** (`pip install xenocodec`, then `import xeno_py`).

Python bindings for the XENO BF16 codec (`core/xeno_cross.h`), plus a small
compressed tensor container and a vector index.

```python
import numpy as np, xeno_py
w = np.random.randn(16384 * 4).astype(np.float32)   # any float32 tensor
xeno_py.save("w.xn16", w)                            # BF16 + XENO, bit-exact
back = xeno_py.load("w.xn16")                        # float32 (BF16 projection)
```

What it is, honestly:

- `compress_bf16` / `decompress_bf16` are **lossless on the BF16 payload**: the
  roundtrip is `memcmp == 0` on uint16 BF16 values.
- `save` / `load` convert float32 to BF16 first (round-to-nearest-even), so a
  float32 tensor comes back as its BF16 projection, not bit-identical float32.
  That projection is the only loss, and it is the same bijection the C core uses.
  For a bit-exact float32 path use `compress_f32` / `decompress_f32`.
- Each 16384-weight block picks the smallest of four encodings: **v6** (4-lane
  rANS over the exponent codes), **v7** (fixed 4-bit exponent codes), **v7e**
  (legacy range-coded stream, decode-only) or **raw**. Incompressible input can
  no longer expand. v6 matches the range coder's ratio at ~2.6x its decode
  speed; see `docs/IMPROVEMENTS.md` for the measured numbers and the paper
  mapping.
- Measured here (2 MiB, best of 3), gaussian weights: **66.17%** vs zlib -9
  79.46% / lzma 71.76%, close to the 65.38% BF16 Shannon bound (Codex v2.0,
  section 4.1). v7 alone is 75.13%. Uniform random BF16: 100.05% (v7 alone:
  216.21%). `proof.png` bytes: 100.05% (v7: 186.09%).
- Trade-off, measured: the entropy-coded block decodes at ~0.47 GB/s here versus
  ~3.8 GB/s for v7, because v7e uses a scalar range coder. `compress_bf16_v7` /
  `decompress_bf16_v7` keep the fast fixed format when speed matters more.
- `VectorDB` keeps normalized vectors as residual-quantized codes on disk and
  searches them with exact ADC tables (see `docs/IMPROVEMENTS.md`). The
  GEMV-on-compressed path is not wired here yet.

The package loads a prebuilt `xeno_core.dll` shipped inside `xeno_py/` on
Windows. On Linux it compiles the bundled header-only `xeno_cross.h` with gcc on
first import (AVX2 + OpenMP required), caching the `.so` next to the package or
in the system temp dir. In the repo it also falls back to `core/`.

Install from the repo: `pip install ./xeno_py` (needs numpy for the tensor API).

Benchmark (bit-exactness is asserted, ratio is compared to zlib -9 and lzma):

```powershell
python benchmarks/bench.py
```

Re-verified here (Python 3.10.4, numpy 2.2.6, Windows): `python -m pytest tests -q`
gives **9 passed**, and the benchmark reproduces the README ratios exactly
(gaussian XENO 66.17%, v7 75.13%, zlib-9 79.46%, lzma 71.76%; uniform random
100.05% vs v7 216.21%), every roundtrip `bit-exact`. The `proof.png` row is
skipped because that file is not in this checkout (the benchmark used to crash
on it).
