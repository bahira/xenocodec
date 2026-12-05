"""Compressed tensor I/O: .xn16 container (magic XN16, v1).

Layout: magic|ver u32|n u64|off_len u32|off blob|payload  — BF16 uint16 elements.
save() accepts float32 (converted to BF16 with round-to-nearest-even, the same
bijection the C core uses) or uint16 passthrough; load() returns float32 always.
"""
import struct
import numpy as np
from .v7 import compress_bf16, decompress_bf16, BLK
from .bf16 import f32_to_bf16, bf16_to_f32

MAGIC = b"XN16"

def save(path, arr):
    a = np.ascontiguousarray(arr)
    if a.dtype == np.float32:
        raw = f32_to_bf16(a)
    elif a.dtype == np.uint16:
        raw = a
    else:
        raise TypeError(f"unsupported dtype {a.dtype} (use float32 or uint16/BF16)")
    payload, off = compress_bf16(raw)
    n = a.size
    hdr = MAGIC + struct.pack("<IQI", 1, n, len(off))
    with open(path, "wb") as f:
        f.write(hdr); f.write(off); f.write(payload.tobytes())
    return path

def load(path):
    with open(path, "rb") as f: blob = f.read()
    if blob[:4] != MAGIC: raise ValueError("not an XN16 file")
    ver, n, offlen = struct.unpack("<IQI", blob[4:20])
    if ver != 1: raise ValueError(f"XN16 version {ver}")
    off = blob[20:20 + offlen]
    payload = np.frombuffer(blob[20 + offlen:], dtype=np.uint8)
    raw = decompress_bf16(payload, off, ((n + BLK - 1) // BLK) * BLK)[:n]
    return bf16_to_f32(raw)

def safetensors_save(path, tensors: dict):
    """Minimal safetensors writer, BF16 payloads XN16-compressed inside one file."""
    import json
    meta, blobs, pos = {}, b"", 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = f32_to_bf16(a)
        payload, off = compress_bf16(raw)
        import io
        body = off + payload.tobytes()
        meta[name] = {"dtype": "XN16<F32", "shape": list(a.shape), "offsets": (pos, len(body))}
        blobs += body; pos += len(body)
    hdr = json.dumps(meta, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr))); f.write(hdr); f.write(blobs)

def safetensors_load(path):
    import json
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8)); hdr = json.loads(f.read(hlen)); blob = f.read()
    out = {}
    for name, m in hdr.items():
        a, b = m["offsets"]; body = blob[a:b]
        n = 1
        for d in m["shape"]: n *= d
        offlen = len(body) - (len(body) - ((n + BLK - 1) // BLK))  # recomputed below instead
        # off table length is nblk*8 with nblk=ceil(pad_n/BLK); recover from payload start:
        # we stored off then payload; parse by trying consistent split via stored n
        nblk = (n + BLK - 1) // BLK
        off = body[: nblk * 8]
        payload = np.frombuffer(body[nblk * 8:], dtype=np.uint8)
        raw = decompress_bf16(payload, off, nblk * BLK)[:n]
        out[name] = bf16_to_f32(raw).reshape(m["shape"])
    return out
