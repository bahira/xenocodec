# xeno_py (`xenocodec`)

[![PyPI](https://img.shields.io/pypi/v/xenocodec)](https://pypi.org/project/xenocodec/) [![Ko-fi](https://img.shields.io/badge/Ko--fi-Sponsor-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/bahira)

PyPI distribution: **`xenocodec`** (`pip install xenocodec`, then `import xeno_py`).

Python bindings for the XENO BF16 codec (`core/xeno_cross.h`), plus a small compressed tensor container and a vector index.

```python
import numpy as np, xeno_py
w = np.random.randn(16384 * 4).astype(np.float32)  # any float32 tensor
xeno_py.save("w.xn16", w)  # BF16 + XENO, bit-exact
back = xeno_py.load("w.xn16")  # float32 (BF16 projection)
```

## Highlights

- **Lossless on BF16 payloads (`memcmp == 0`):** `compress_bf16` / `decompress_bf16` round-trip bit-exactly on uint16 BF16 values (~66.17% on Gaussian weights vs 79.46% zlib-9, close to the 65.38% Shannon bound).
- **Fast fixed-format tier (`v7`):** ~3.8 GB/s decode throughput for latency-sensitive workloads.
- **Exact VectorDB (`xpv4`):** Residual-quantized disk index with exact ADC search.
- **Full C99/AVX2/CUDA Suite:** See the core monorepo at [bahira/xeno-2765](https://github.com/bahira/xeno-2765).

## Enterprise Support & Custom Codec Integration

Need custom BF16/FP8 lossless checkpoint compression, zero-disk streaming loaders, or native AVX2/CUDA kernel integration for your inference pipeline?

- **Inquiries & Consulting:** Open an issue on [GitHub](https://github.com/bahira/xenocodec/issues) or support ongoing research on [Ko-fi](https://ko-fi.com/bahira).
