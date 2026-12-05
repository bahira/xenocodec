import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import xeno_py
from xeno_py import compress_bf16, decompress_bf16, save, load, VectorDB
from xeno_py.bf16 import f32_to_bf16, bf16_to_f32

def test_bf16_roundtrip_rne():
    x = np.random.randn(1 << 15).astype(np.float32) * 0.1
    b = f32_to_bf16(x)
    back = bf16_to_f32(b)
    # BF16 RNE error bound: half ULP of 8-bit mantissa
    assert np.max(np.abs(back - x) / np.maximum(np.abs(x), 1e-30)) < 2 ** -8

def test_v7_roundtrip_bitexact():
    rng = np.random.default_rng(7)
    n = 16384 * 5
    x = (rng.integers(100, 135, n) << 7 | (np.arange(n) & 127)).astype(np.uint16)
    payload, off = xeno_py.compress_bf16_v7(x)
    y = xeno_py.decompress_bf16_v7(payload, off, n)
    assert (y == x).all()

def test_best_beats_v7_on_weights_and_never_expands():
    rng = np.random.default_rng(11)
    n = 16384 * 8
    gauss = (rng.standard_normal(n) * 0.02).astype(np.float32)
    w = f32_to_bf16(gauss)
    pb, ob = compress_bf16(w)
    p7, o7 = xeno_py.compress_bf16_v7(w)
    assert (decompress_bf16(pb, ob, n) == w).all()
    assert len(pb) + len(ob) < len(p7) + len(o7)          # entropy-coded exponent stream wins
    noise = rng.integers(0, 1 << 16, n, dtype=np.uint16)
    pn, on = compress_bf16(noise)
    assert (decompress_bf16(pn, on, n) == noise).all()
    assert len(pn) + len(on) <= noise.nbytes + 8 * (n // 16384) + 64   # raw escape: no 2x expansion

def test_v7_shaped_compresses():
    n = 16384 * 5
    x = ((118 + (np.arange(n) % 14)) << 7 | (np.arange(n) & 127)).astype(np.uint16)
    payload, off = compress_bf16(x)
    assert (decompress_bf16(payload, off, n) == x).all()
    assert len(payload) < x.nbytes  # few distinct exponents: v7 must win

def test_odd_size_padded():
    n = 16384 + 100
    x = (np.full(n, 120) << 7 | (np.arange(n) & 127)).astype(np.uint16)
    p, o = compress_bf16(x)
    y = decompress_bf16(p, o, n)
    assert (y == x).all()

def test_tensor_file_roundtrip(tmp_path="testout.xn16"):
    x = np.random.randn(4096, 64).astype(np.float32)
    save(tmp_path, x)
    y = load(tmp_path)
    assert y.shape == (x.size,) and y.dtype == np.float32  # flat contract; reshape is caller's job
    xb = f32_to_bf16(x)
    assert (bf16_to_f32(xb).reshape(-1) == y).all()  # exactly the BF16 projection, bit-for-bit
    ratio = os.path.getsize(tmp_path) / x.nbytes
    assert 0.2 < ratio < 0.9  # gaussian f32->bf16 v7 lands ~0.38
    os.unlink(tmp_path)

def test_vectordb_top1_exact(tmp_path="db.xn16"):
    rng = np.random.default_rng(3)
    dim = 16384
    db = VectorDB(dim)
    names = []
    for i in range(6):
        v = rng.standard_normal(dim).astype(np.float32)
        names.append(f"doc{i}"); db.add(f"doc{i}", v)
    db.commit(tmp_path)
    q = rng.standard_normal(dim).astype(np.float32)   # one of the rows' regeneration
    rows = db._rows
    hit, score = db.search(rows[2] + 0.0, k=1, path=None)[0]
    assert hit == "doc2" and score > 0.999
    # through the compressed file too (BF16 projection keeps top-1)
    hit2, _ = db.search(rows[2], k=1)[0]
    assert hit2 == "doc2"
    os.unlink(tmp_path)

def test_public_api():
    assert xeno_py.__version__ == "0.4.0"
    assert callable(xeno_py.save) and callable(xeno_py.load)

def test_bundled_header_matches_core():
    # the packaged xeno_cross.h is a copy; guard against drift inside the repo
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # xeno_py/
    core = os.path.join(os.path.dirname(here), "core", "xeno_cross.h")
    if os.path.exists(core):
        with open(core, "rb") as a, open(os.path.join(here, "xeno_py", "xeno_cross.h"), "rb") as b:
            assert a.read() == b.read(), "xeno_py/xeno_py/xeno_cross.h drifted from core/xeno_cross.h"

if __name__ == "__main__":
    for f in [test_bf16_roundtrip_rne, test_v7_roundtrip_bitexact, test_v7_shaped_compresses, test_odd_size_padded,
              lambda: test_tensor_file_roundtrip(), lambda: test_vectordb_top1_exact(), test_best_beats_v7_on_weights_and_never_expands,
              test_public_api, test_bundled_header_matches_core]:
        f(); print("OK", f.__name__ if hasattr(f, "__name__") else f)
    print("ALL xeno_py TESTS PASS")
