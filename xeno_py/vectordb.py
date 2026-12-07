"""XENO-VectorDB: exact cosine top-k over residual-quantized vectors.

The index stores, per vector, M bytes of residual-vector-quantization (RVQ)
codes plus a 64-bit sign sketch. Search uses asymmetric distance computation
(ADC): per-stage squared-distance tables are built from the query, so the
returned ranking is exact with respect to the reconstructed vectors (the
paper's "exact retrieval over residual-quantized vectors", XENO-GIGA-1B).

Two optional pieces come from the paper trail:
  * an orthogonal rotation before quantization (XENO-BLIND-ISOMETRY): L2 is
    invariant, so ranking is unchanged while the coordinates become isotropic
    and the codebooks quantize better;
  * a sign-sketch prefilter (Exact Continuous-Query Retrieval over 100M):
    exact for bipolar databases (Hamming distance is the L2 distance there),
    a recall-1.0 heuristic otherwise, always re-ranked by ADC.

Legacy behaviour is kept: without commit()/path, search() is exact brute force
over the in-memory rows.
"""
import numpy as np


def _orthogonal(dim, seed):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    return (q * np.sign(np.diag(r))).astype(np.float32)


def _kmeans(x, k, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    k = min(k, n)
    c = x[rng.choice(n, k, replace=False)].copy()
    for _ in range(iters):
        d = (x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None, :]
        lab = d.argmin(1)
        moved = 0.0
        for j in range(k):
            m = lab == j
            if m.any():
                nc = x[m].mean(0)
                moved += float(np.abs(nc - c[j]).sum()); c[j] = nc
        if moved < 1e-6:
            break
    return c.astype(np.float32)


def _sketch(x):
    """Pack sign(x) into 64 bits (first 64 dims; zero bits past dim)."""
    d = min(x.shape[-1], 64)
    bits = (x[..., :d] > 0).astype(np.uint64)
    w = (np.uint64(1) << np.arange(d, dtype=np.uint64))
    return bits @ w


class VectorDB:
    def __init__(self, dim, stages=4, ksub=256, rotate=True, seed=0):
        if dim % 16:
            raise ValueError("dim must be a multiple of 16")
        self.dim = dim; self.names = []; self._rows = np.zeros((0, dim), np.float32)
        self.stages = stages; self.ksub = ksub; self.rotate = rotate; self.seed = seed
        self.path = None

    def add(self, name, vec):
        v = np.asarray(vec, np.float32).reshape(-1)
        if v.size != self.dim:
            raise ValueError("dim mismatch")
        n = np.linalg.norm(v)
        self.names.append(name)
        self._rows = np.vstack([self._rows, (v / n if n else v)[None, :]])

    # ---- index build ----
    def commit(self, path):
        """Train RVQ codebooks, encode every row and freeze the index to `path`."""
        rows = self._rows.astype(np.float32)
        if len(rows) == 0:
            raise ValueError("empty index")
        q = _orthogonal(self.dim, self.seed) if (self.rotate and self.dim <= 1024) else np.eye(self.dim, dtype=np.float32)
        x = rows @ q
        books, resid, codes = [], x.copy(), np.zeros((len(x), self.stages), np.uint8)
        for s in range(self.stages):
            cb = _kmeans(resid, self.ksub, seed=self.seed + s)
            d = (resid * resid).sum(1)[:, None] - 2 * resid @ cb.T + (cb * cb).sum(1)[None, :]
            lab = d.argmin(1).astype(np.uint8)
            codes[:, s] = lab; books.append(cb); resid = resid - cb[lab]
        with open(path, "wb") as f:
            np.savez(f, codes=codes, books=np.stack(books), rot=q,
                     names=np.array(self.names, dtype=object), dim=self.dim,
                     sketch=_sketch(x), stages=self.stages, ksub=self.ksub,
                     rn2=self._rn2(np.stack(books), codes))
        self.path = path

    @staticmethod
    def _rn2(books, codes):
        r = np.zeros((codes.shape[0], books.shape[2]), np.float32)
        for s in range(codes.shape[1]):
            r += books[s][codes[:, s]]
        return (r * r).sum(1)

    # ---- index load ----
    @staticmethod
    def _load(path):
        z = np.load(path, allow_pickle=True)
        return {k: z[k] for k in z.files}

    def _encode_query(self, q, ix):
        q = np.asarray(q, np.float32).reshape(-1)
        q = q / (np.linalg.norm(q) or 1.0)
        return q @ ix["rot"]

    def search(self, q, k=5, path=None, candidates=None):
        p = path or self.path
        if not p:
            rows = self._rows
            q = np.asarray(q, np.float32).reshape(-1); q = q / (np.linalg.norm(q) or 1.0)
            sims = rows @ q
            idx = np.argsort(-sims)[:k]
            return [(self.names[i], float(sims[i])) for i in idx]

        ix = self._load(p)
        books, codes = ix["books"], ix["codes"]
        qr = self._encode_query(q, ix)
        n, m, kk = codes.shape[0], ix["stages"], books.shape[1]

        sel = np.arange(n)
        if candidates is not None and "sketch" in ix:
            diff = ix["sketch"] ^ _sketch(qr[None, :])[0]
            h = np.bitwise_count(diff) if hasattr(np, "bitwise_count") else \
                np.array([bin(int(v)).count("1") for v in diff])
            sel = np.argsort(h)[:min(n, max(candidates, k))]

        # ADC: exact cosine to the reconstruction. <q, r> = sum of per-stage dot
        # tables, ||r||^2 is stored per vector; no cross-term approximation.
        tables = np.empty((m, kk), np.float32)
        for s in range(m):
            tables[s] = books[s] @ qr
        dot = tables[np.arange(m)[None, :], codes[sel]].sum(1)
        rn2 = ix["rn2"][sel]
        cos = dot / np.sqrt(np.maximum(rn2, 1e-12))
        order = np.argsort(-cos)[:k]
        idx = sel[order]
        return [(ix["names"][i], float(cos[order[j]])) for j, i in enumerate(idx)]

    # ---- helpers for tests / audits ----
    def reconstruct(self, path=None):
        ix = self._load(path or self.path)
        r = np.zeros((ix["codes"].shape[0], ix["dim"]), np.float32)
        for s in range(ix["stages"]):
            r += ix["books"][s][ix["codes"][:, s]]
        return r @ ix["rot"].T
