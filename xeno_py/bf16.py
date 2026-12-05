"""BF16 <-> float32 (round-to-nearest-even, identical to the C core bijection)."""
import numpy as np

def f32_to_bf16(a):
    u = a.view(np.uint32) if a.flags.c_contiguous else np.ascontiguousarray(a).view(np.uint32)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)).astype(np.uint32)
    return (rounded >> 16).astype(np.uint16)

def bf16_to_f32(b):
    return (b.astype(np.uint32) << 16).view(np.float32)
