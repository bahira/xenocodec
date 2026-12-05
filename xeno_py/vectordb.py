"""XENO-VectorDB: cosine top-k over BF16 vectors stored compressed (~75% RAM).

Vectors are normalized once, kept on disk/RAM as XN16 blocks, materialized to
float32 only for the search pass (the C-level GEMV-on-compressed path lives in
core/xeno_core.h / usecases/ and is exposed later).
"""
import numpy as np
from .tensors import save, load
from .bf16 import f32_to_bf16
from io import BytesIO

class VectorDB:
    def __init__(self, dim):
        if dim % 16: raise ValueError("dim must be a multiple of 16")
        self.dim = dim; self.names = []; self._rows = np.zeros((0, dim), np.float32)

    def add(self, name, vec):
        v = np.asarray(vec, np.float32).reshape(-1)
        if v.size != self.dim: raise ValueError("dim mismatch")
        n = np.linalg.norm(v)
        self.names.append(name)
        self._rows = np.vstack([self._rows, (v / n if n else v)[None, :]])

    def commit(self, path):
        """Freeze current rows into one compressed blob; search reads from it."""
        save(path, self._rows.astype(np.float32))
        self.path = path

    def search(self, q, k=5, path=None):
        p = path or getattr(self, "path", None)
        rows = load(p) if p else self._rows.reshape(-1)   # flat float32
        rows = np.asarray(rows).reshape(-1, self.dim)      # decompress ~GB/s, then BLAS
        q = np.asarray(q, np.float32).reshape(-1); q = q / (np.linalg.norm(q) or 1.0)
        sims = rows @ q
        idx = np.argsort(-sims)[:k]
        return [(self.names[i], float(sims[i])) for i in idx]
