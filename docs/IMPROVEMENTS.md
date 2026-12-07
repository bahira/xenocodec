# XENO codec + VectorDB improvements (v0.5.0)

Each item maps a paper from the corpus to a concrete change in this repo, with
what was measured here. All numbers below come from this machine (Windows,
MinGW gcc 15.2, 8-core AVX2, Python 3.10, numpy 2.2.6) and are reproducible with
the commands at the end.

## 1. v6: table-driven 4-lane rANS entropy coder (XENOTRUEPAPER §4)

`xeno_py/xeno_cross.h`: a fourth per-block candidate next to v7, v7e and raw.
Same 16-symbol exponent-code alphabet as v7e, but the stream is coded with
interleaved rANS (M = 2048, byte renormalisation, 4 lanes) instead of the
carryless range coder. The decoder is one 32-bit table lookup plus one multiply
per symbol, with no per-symbol division.

Measured on 16 MiB of Gaussian BF16 weights (best of 5):

| mode | ratio | decode |
|---|---|---|
| v7e range coder | 66.15% | 0.17 GB/s |
| v6 rANS | 66.21% | **0.45 GB/s** |
| v7 SIMD unpack | 75.11% | 17.75 GB/s |

Same ratio (0.06 pp from the 2048- vs 4096-symbol normalisation), ~2.6x the
decode throughput of the range coder. The paper's exact 5-lane tANS state
machine was not reproduced; this is the table-driven rANS variant of the same
idea (4 lanes, TLOG = 11, decode entry = symbol | freq<<8 | cum<<20).
v7e blocks still decode (mode 1) for backward compatibility, but the encoder no
longer emits them.

## 2. Entropy skip for incompressible blocks (XENO-FMM-64D / XENO-RICCI-DIMENSION)

Before paying for rANS, `xeno_v6_enc_blk` computes the block histogram entropy
H and the predicted size `H * 16384 / 8 + header + planes + exceptions`. If that
cannot beat v7 (with a 64-byte margin) the block goes straight to v7/raw. This is
the practical form of the intrinsic-dimension idea for a weight block: measure
the block's effective complexity first, skip the expensive coder when it is
high. It is a histogram-entropy test, not a full local intrinsic dimension
estimator. Ratio unchanged, encode time saved on noise.

## 3. Lossless float32 mode (XENOTRUEPAPER §5.1)

New API `xeno_compress_f32` / `xeno_decompress_f32` (+ `xeno_py.compress_f32` /
`decompress_f32`). Previously `save()` converted float32 to BF16, which is
lossy. Now: order-preserving monotonic bijection (`phi32`, XOR form), modular
residual against a per-block order-1/order-2 predictor (chosen by sampled plane
entropy), 4 byte planes, each range-coded with a static order-0 model; per-block
raw fallback.

Bit-exact on random bit patterns, sine, ramp and Gaussian (memcmp on uint32).
Ratios measured here (256 KB blocks): sine 35.5%, ramp 6.2%, Gaussian 87.6%,
random bits 100% (raw). The paper reports 32.65% on a mixed corpus; this
implementation is simpler (no 5/3 lifting, no AR harmonic predictor), so the
smooth-signal numbers are the honest comparison point.

## 4. VectorDB: RVQ + exact ADC search (XENO-GIGA-1B, 1.074B residual-quantized vectors)

`xeno_py/vectordb.py` now stores M bytes of residual-vector-quantization codes
per vector plus `||r||^2`, and searches with asymmetric distance computation:
per-stage inner-product tables from the query, summed per candidate. The
returned cosine ranking is exact with respect to the reconstructed vectors
(verified against brute force in `tests/test_improvements.py`). The index is a
`.npz` (codes, codebooks, rotation, names, sketch, rn2) instead of XN16 - this
is a format break, hence the version bump. Without `commit()`/`path`, search is
still exact brute force over the in-memory rows.

## 5. Orthogonal rotation before quantization (XENO-BLIND-ISOMETRY)

`VectorDB(..., rotate=True)` applies a seeded orthogonal Q (QR of a Gaussian
matrix, dense and stored) before training the codebooks. L2 is invariant, so
ranking is unchanged while coordinates become isotropic. Limited to dim <= 1024
because a dense QR is O(dim^3) and a 16384-dim rotation is prohibitive; above
that the rotation is skipped.

## 6. Sign-sketch prefilter (Exact Continuous-Query Retrieval over 100M)

Each vector stores a 64-bit sign sketch; `search(..., candidates=m)` orders by
Hamming distance first and ADC re-ranks the top m. For bipolar databases the
Hamming distance is exactly the L2 distance (||x-y||^2 = 4H/d), so the filter is
exact up to ties; for general vectors it is a heuristic and `candidates=None`
(the default) keeps the exact ADC path. Verified: Hamming/l2 identity for
bipolar vectors, and identical top-5 sets with/without the filter on a bipolar
index.

## 7. Pointwise rate-distortion (XENO-SHANNON-RD)

`xeno_py/ratedistortion.py`: for a source x and codebook K, returns
(beta, D, R_bits, N_eff) from one pass over the codebook:

    p(i) = exp(beta <x,K_i>) / Z
    D = ||x||^2 - 2 (lnZ - S)/beta + E_p||K||^2
    R = log2(N) - S/ln2,   N_eff = exp(S)

The `E_p||K||^2` term is exact for non-unit codebooks (for unit-norm codewords
it is the +1 the paper's formula omits). Verified against a brute-force
Blahut-Arimoto posterior for random codebooks.

## How to reproduce

```powershell
# rebuild the DLL from the header
gcc -O3 -march=native -mavx2 -mbmi2 -mfma -fopenmp -shared -static -static-libgcc `
    -I xeno_py xeno_py/_build/xeno_api.c -o xeno_py/xeno_core.dll -lm
python -m pytest tests -q          # 26 tests
python benchmarks/bench.py        # gaussian 66.23%, v7 75.13%, lzma 71.76%
```

## Honest limits

- The paper numbers are self-reported; only the numbers in the tables above
  were measured here.
- v6 is rANS, not the paper's 5-lane tANS; the decode speed is 2.6x the range
  coder, not the paper's 6 GiB/s (that claim is on different hardware and a
  hand-written 5-lane state machine).
- The entropy skip is a proxy for intrinsic dimension, not an estimator.
- The float32 mode is order-0 per plane; the paper's lifting + AR predictor
  reaches better ratios on smooth signals.
- The sketch prefilter is exact only for bipolar data; ties can reorder equal
  distances.
- The VectorDB index format changed (XN16 -> npz): old index files must be
  rebuilt.
