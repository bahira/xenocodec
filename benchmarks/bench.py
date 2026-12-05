"""Reproducible benchmark: XENO v7 BF16 vs zlib -9 and lzma on the same bytes.

Every row asserts the XENO roundtrip is bit-exact (memcmp == 0 on uint16).
Ratios are compressed bytes / raw bytes, lower is better.
Run: python benchmarks/bench.py
"""
import os, sys, time, zlib, lzma
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xeno_py import compress_bf16, decompress_bf16, compress_bf16_v7
from xeno_py.bf16 import f32_to_bf16

N = 16384 * 64  # 1 Mi uint16 = 2 MiB, a multiple of the 16384 block
rng = np.random.default_rng(0)

def gaussian(n):
    return f32_to_bf16(rng.standard_normal(n).astype(np.float32) * 0.02)

def shaped(n):  # narrow exponent band, like trained weights
    return ((118 + (np.arange(n) % 14)) << 7 | (np.arange(n) & 127)).astype(np.uint16)

def uniform(n):  # worst case: every exponent present
    return rng.integers(0, 1 << 16, n, dtype=np.uint16)

def real_bytes(n):  # arbitrary binary stream reinterpreted as uint16, not weights
    p = os.path.join(os.path.dirname(__file__), "..", "..", "data", "proof.png")
    if not os.path.exists(p):
        return None
    raw = np.frombuffer(open(p, "rb").read(), dtype=np.uint8)
    reps = (n * 2 + raw.size - 1) // raw.size
    return np.frombuffer(np.tile(raw, reps)[: n * 2].tobytes(), dtype=np.uint16)

def best(fn, reps=3):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); r = fn(); ts.append(time.perf_counter() - t)
    return r, min(ts)

def row(name, w):
    n = w.size
    (payload, off), te = best(lambda: compress_bf16(w))
    _, td = best(lambda: decompress_bf16(payload, off, n))
    back = decompress_bf16(payload, off, n)
    exact = (back == w).all()
    raw = w.tobytes()
    xeno = (payload.size + len(off)) / len(raw)
    p7, o7 = compress_bf16_v7(w)
    v7 = (p7.size + len(o7)) / len(raw)
    z = len(zlib.compress(raw, 9)) / len(raw)
    l = len(lzma.compress(raw)) / len(raw)
    print(f"{name:<22} exact={str(bool(exact)):<5} XENO={xeno:6.2%}  v7={v7:6.2%}  zlib-9={z:6.2%}  lzma={l:6.2%}"
          f"  enc={n*2/te/1e6:5.0f} MB/s dec={n*2/td/1e6:5.0f} MB/s")
    return bool(exact)

print(f"XENO v7 BF16 benchmark, n={N} uint16 ({N*2>>20} MiB), best of 3\n")
ok = True
ok &= row("gaussian weights", gaussian(N))
ok &= row("shaped weights", shaped(N))
ok &= row("uniform random BF16", uniform(N))
rb = real_bytes(N)
if rb is None:
    print(f"{'proof.png bytes':<22} skipped: data/proof.png not found")
else:
    ok &= row("proof.png bytes", rb)
print("\nall roundtrips bit-exact" if ok else "\nROUNDTRIP FAILURE")
sys.exit(0 if ok else 1)
