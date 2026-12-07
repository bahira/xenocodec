"""ctypes bindings to the XENO v7 BF16 codec (core/xeno_core.h).

Loads the prebuilt xeno_core.dll / libxeno_core.so shipped with the package,
falling back to the repo core/ directory, then to a local gcc build cache.
"""
import ctypes, os, subprocess, sys, tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))  # package source inside the xeno repo
_LIBNAME = "xeno_core.dll" if sys.platform == "win32" else "libxeno_core.so"
CORE_HDR = os.path.join(_HERE, "xeno_cross.h")

def _candidates():
    for d in (os.path.join(_HERE, "_build"), _HERE, os.path.join(_REPO, "core")):
        p = os.path.join(d, _LIBNAME)
        if os.path.exists(p):
            yield p

def _build():
    """Linux fallback: compile the bundled header-only codec on first import."""
    if not os.path.exists(CORE_HDR):
        raise FileNotFoundError("xeno_core binary not found and xeno_cross.h is not bundled")
    cc = os.environ.get("CC", "gcc")
    for d in (os.path.join(_HERE, "_build"), os.path.join(tempfile.gettempdir(), "xeno_py_build")):
        try:
            os.makedirs(d, exist_ok=True)
            tmp_c = os.path.join(d, "xeno_api.c")
            out = os.path.join(d, _LIBNAME)
            with open(tmp_c, "w") as f: f.write('#include "xeno_cross.h"\n')
            subprocess.check_call([cc, "-O3", "-mavx2", "-mbmi2", "-mfma", "-fopenmp",
                                   "-shared", "-fPIC", "-I", _HERE, tmp_c, "-o", out, "-lm"])
            return out
        except OSError:
            continue
    raise RuntimeError("no writable build directory for the XENO codec")

def load():
    """Return the loaded xeno_core shared library."""
    p = next(iter(_candidates()), None) or _build()
    lib = ctypes.CDLL(p)
    lib.xeno_compress_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    lib.xeno_compress_bf16.restype = ctypes.c_size_t
    lib.xeno_decompress_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.xeno_decompress_bf16.restype = None
    lib.xeno_compress_bf16_best.argtypes = lib.xeno_compress_bf16.argtypes
    lib.xeno_compress_bf16_best.restype = ctypes.c_size_t
    lib.xeno_decompress_bf16_best.argtypes = lib.xeno_decompress_bf16.argtypes
    lib.xeno_decompress_bf16_best.restype = None
    lib.xeno_compress_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
    lib.xeno_compress_f32.restype = ctypes.c_size_t
    lib.xeno_decompress_f32.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    lib.xeno_decompress_f32.restype = None
    return lib

lib = load()
BLK = 16384

def _compress(w, fn):
    import numpy as np
    w = np.ascontiguousarray(w, dtype=np.uint16)
    n = w.size
    if n % BLK: w = np.pad(w, (0, BLK - n % BLK)); n = w.size
    nblk = n // BLK
    off = np.zeros(nblk, dtype=np.uint64 if ctypes.sizeof(ctypes.c_size_t) == 8 else np.uint32)
    # worst case per block: v6 header + 5 lane streams + sm plane + exception list
    out = np.empty(nblk * (4096 + BLK * 6) + 64, dtype=np.uint8)
    csz = int(fn(w.ctypes.data, n, out.ctypes.data, off.ctypes.data))
    return out[:csz].copy(), off[: nblk].astype(np.uint64).tobytes()

def _decompress(payload, off_bytes, n, fn):
    import numpy as np
    nblk = len(off_bytes) // 8
    off = np.frombuffer(off_bytes, dtype=np.uint64)
    out = np.empty(nblk * BLK, dtype=np.uint16)
    fn(payload.ctypes.data, off.ctypes.data, nblk * BLK, out.ctypes.data)
    return out[:n]

def compress_bf16(w):
    """Compress a uint16 BF16 array. Per block picks v7, entropy-coded or raw. -> (bytes, offsets)"""
    return _compress(w, lib.xeno_compress_bf16_best)

def decompress_bf16(payload, off_bytes, n):
    """Inverse of compress_bf16. n = original element count."""
    return _decompress(payload, off_bytes, n, lib.xeno_decompress_bf16_best)

def compress_bf16_v7(w):
    """Fixed-format v7 (4-bit exponent codes), kept for format comparison."""
    return _compress(w, lib.xeno_compress_bf16)

def decompress_bf16_v7(payload, off_bytes, n):
    return _decompress(payload, off_bytes, n, lib.xeno_decompress_bf16)

F32BLK = 65536

def compress_f32(arr):
    """Lossless float32 compression (phi32 bijection + delta + byte planes). -> (bytes, offsets)"""
    import numpy as np
    a = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    n = a.size
    nblk = (n + F32BLK - 1) // F32BLK
    off = np.zeros(max(nblk, 1), dtype=np.uint64 if ctypes.sizeof(ctypes.c_size_t) == 8 else np.uint32)
    out = np.empty(nblk * (4096 + 6 * F32BLK) + 64, dtype=np.uint8)
    csz = int(lib.xeno_compress_f32(a.ctypes.data, n, out.ctypes.data, off.ctypes.data))
    return out[:csz].copy(), off[:nblk].astype(np.uint64).tobytes()

def decompress_f32(payload, off_bytes, n):
    """Inverse of compress_f32. n = original element count. Bit-exact."""
    import numpy as np
    nblk = max(len(off_bytes) // 8, 1)
    off = np.frombuffer(off_bytes, dtype=np.uint64)
    out = np.empty(nblk * F32BLK, dtype=np.float32)
    lib.xeno_decompress_f32(payload.ctypes.data, off.ctypes.data, n, out.ctypes.data)
    return out[:n]
