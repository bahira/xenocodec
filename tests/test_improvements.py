import numpy as np
import pytest

import xeno_py
from xeno_py.bf16 import f32_to_bf16
from xeno_py.vectordb import VectorDB, _orthogonal, _sketch
from xeno_py.ratedistortion import rate_distortion

rng = np.random.default_rng(0)


# ---------- v6 rANS block candidate ----------

@pytest.mark.parametrize("name,data", [
    ("gaussian", rng.standard_normal(16384 * 8).astype(np.float32) * 0.02),
    ("uniform", rng.uniform(-1, 1, 16384 * 8).astype(np.float32)),
    ("zeros", np.zeros(16384 * 8, np.float32)),
])
def test_bf16_best_roundtrip_bit_exact(name, data):
    w = f32_to_bf16(data)
    payload, off = xeno_py.compress_bf16(w)
    back = xeno_py.decompress_bf16(payload, off, w.size)
    assert np.array_equal(w, back), name


def test_v6_is_used_and_compresses_gaussian():
    w = f32_to_bf16((rng.standard_normal(16384 * 16) * 0.02).astype(np.float32))
    payload, off = xeno_py.compress_bf16(w)
    offs = np.frombuffer(off, dtype=np.uint64)
    modes = {int(payload[o]) for o in offs}
    assert 3 in modes                      # v6 rANS block chosen
    assert payload.size / w.nbytes < 0.70   # near the Shannon bound on gaussian


def test_incompressible_does_not_expand():
    w = rng.integers(0, 65536, 16384 * 4, dtype=np.uint64).astype(np.uint16)
    payload, off = xeno_py.compress_bf16(w)
    assert payload.size <= w.nbytes + 8 * (w.size // 16384) + 64
    assert np.array_equal(xeno_py.decompress_bf16(payload, off, w.size), w)


# ---------- lossless float32 ----------

@pytest.mark.parametrize("name,data", [
    ("random-bits", rng.integers(0, 2 ** 32, 65536 * 2, dtype=np.uint64).astype(np.uint32).view(np.float32)),
    ("sine", np.sin(np.arange(65536 * 2, dtype=np.float32) * 0.001)),
    ("ramp", np.arange(65536 * 2, dtype=np.float32) * 0.001),
    ("gaussian", rng.standard_normal(65536 * 2).astype(np.float32)),
])
def test_f32_roundtrip_bit_exact(name, data):
    payload, off = xeno_py.compress_f32(data)
    back = xeno_py.decompress_f32(payload, off, data.size)
    assert np.array_equal(data.view(np.uint32), back.view(np.uint32)), name


def test_f32_smooth_data_compresses():
    a = np.sin(np.arange(65536, dtype=np.float32) * 0.001)
    payload, _ = xeno_py.compress_f32(a)
    assert payload.size / a.nbytes < 0.5


def test_f32_odd_size_partial_block():
    a = rng.standard_normal(100003).astype(np.float32)
    payload, off = xeno_py.compress_f32(a)
    back = xeno_py.decompress_f32(payload, off, a.size)
    assert np.array_equal(a.view(np.uint32), back.view(np.uint32))


# ---------- vector DB: RVQ + ADC ----------

def _db(n=400, dim=32, rotate=True):
    db = VectorDB(dim, stages=3, ksub=32, rotate=rotate, seed=1)
    for i in range(n):
        db.add(f"v{i}", rng.standard_normal(dim))
    return db


@pytest.mark.parametrize("rotate", [False, True])
def test_adc_search_matches_bruteforce_over_reconstruction(rotate, tmp_path):
    db = _db(rotate=rotate)
    p = str(tmp_path / "idx.npz")
    db.commit(p)
    rec = db.reconstruct(p)
    q = rng.standard_normal(32)
    got = [n for n, _ in db.search(q, k=7, path=p)]
    qn = q / np.linalg.norm(q)
    sims = (rec @ qn) / np.linalg.norm(rec, axis=1)
    want = [db.names[i] for i in np.argsort(-sims)[:7]]
    assert got == want


def test_rotation_is_an_isometry():
    q = _orthogonal(32, seed=3)
    assert np.allclose(q @ q.T, np.eye(32), atol=1e-5)
    a, b = rng.standard_normal((2, 32))
    assert np.isclose(np.linalg.norm(a - b), np.linalg.norm(a @ q - b @ q), atol=1e-5)


# ---------- binary sketch ----------

def test_sketch_hamming_is_exact_for_bipolar_vectors():
    d = 64
    x = rng.choice([-1, 1], d).astype(np.float32) / np.sqrt(d)
    y = rng.choice([-1, 1], d).astype(np.float32) / np.sqrt(d)
    h = bin(int(_sketch(x) ^ _sketch(y))).count("1")
    l2 = float(((x - y) ** 2).sum())
    assert np.isclose(h, round(l2 * d / 4))       # ||x-y||^2 = 4H/d for bipolar unit vectors


def test_sketch_prefilter_keeps_topk_on_bipolar_db():
    d = 64
    db = VectorDB(d, stages=1, ksub=128, rotate=False)   # one centroid per vector: exact reconstruction
    for i in range(120):
        v = rng.choice([-1, 1], d).astype(np.float32) / np.sqrt(d)
        db.add(f"b{i}", v)
    p = "sketch.npz"
    try:
        db.commit(p)
        q = rng.choice([-1, 1], d).astype(np.float32)
        exact = [n for n, _ in db.search(q, k=5, path=p)]
        filtered = [n for n, _ in db.search(q, k=5, path=p, candidates=50)]
        assert set(exact) == set(filtered)   # ties may reorder, the set must not change
    finally:
        import os
        os.path.exists(p) and os.remove(p)


# ---------- rate-distortion ----------

def test_rate_distortion_matches_bruteforce():
    x = rng.standard_normal(4)
    K = rng.standard_normal((12, 4))
    K /= np.linalg.norm(K, axis=1, keepdims=True)
    for beta in (0.7, 3.0, 20.0):
        _, D, R, _ = rate_distortion(x, K, [beta])[0]
        s = K @ x
        p = np.exp(beta * s); p /= p.sum()
        D_ref = float((p * ((x - K) ** 2).sum(1)).sum())
        R_ref = float((p * np.log2(p * K.shape[0])).sum())
        assert np.isclose(D, D_ref, atol=1e-10)
        assert np.isclose(R, R_ref, atol=1e-10)


def test_rate_distortion_monotone():
    x = rng.standard_normal(8)
    K = rng.standard_normal((64, 8)); K /= np.linalg.norm(K, axis=1, keepdims=True)
    rows = rate_distortion(x, K, [1.0, 5.0, 50.0])
    Ds = [r[1] for r in rows]; Rs = [r[2] for r in rows]
    assert all(a > b for a, b in zip(Ds, Ds[1:]))   # distortion decreases with beta
    assert all(a < b for a, b in zip(Rs, Rs[1:]))   # rate increases with beta
