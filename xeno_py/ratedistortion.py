"""Pointwise rate-distortion evaluation (XENO-SHANNON-RD).

For a source vector x and a codebook K (N x D), the Boltzmann posterior
p_beta(i) ∝ exp(beta * <x, K_i>) yields the exact pointwise squared-error
distortion D(beta) = ||x||^2 - 2 (lnZ - S)/beta and the Blahut-Arimoto
conditional rate R(beta) = log2(N) - S/ln2 bits, with S the entropy of p_beta
and N_eff = exp(S). One pass over the codebook per beta, no N-way distortion
table (XENO-SHANNON-RD).
"""
import numpy as np


def rate_distortion(x, codebook, betas):
    """Return [(beta, D, R_bits, N_eff)] for each beta."""
    x = np.asarray(x, np.float64).reshape(-1)
    K = np.asarray(codebook, np.float64)
    if K.ndim != 2 or K.shape[1] != x.size:
        raise ValueError("codebook must be (N, len(x))")
    scores = K @ x
    logN = np.log(K.shape[0])
    out = []
    for b in np.atleast_1d(betas):
        b = float(b)
        z = b * scores
        m = float(z.max())
        w = np.exp(z - m)
        Z = float(w.sum())
        lnZ = m + float(np.log(Z))
        p = w / Z
        S = float(-(p * np.log(p + 1e-300)).sum())
        # E_p||x-K||^2 = ||x||^2 - 2 E_p<x,K> + E_p||K||^2, E_p<x,K> = (lnZ - S)/beta
        D = float(x @ x - 2.0 * (lnZ - S) / b + p @ (K * K).sum(1))
        R = float((logN - S) / np.log(2.0))
        out.append((b, D, R, float(np.exp(S))))
    return out
