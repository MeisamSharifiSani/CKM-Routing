"""Fill-in of the posterior precision and the time of a dense Cholesky against a sparse
factorization for M = 1024 and 4096 cells (SM Appendix B.1). Times depend on the machine.

Usage: python3 sparse_timing.py
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor
from scipy.sparse.linalg import splu

AREA, LINKS, STEPS = 1600.0, 5663, 200
rng = np.random.default_rng(0)


def crossing_lengths(G):
    """Lengths of random links in the cells of a G x G grid."""
    cell = AREA / G
    P = rng.uniform(0, AREA, (LINKS, 2))
    ang, length = rng.uniform(0, 2 * np.pi, LINKS), rng.uniform(50, 450, LINKS)
    Q = np.clip(P + np.c_[np.cos(ang), np.sin(ang)] * length[:, None], 0, AREA - 1e-6)
    pts = P[:, None, :] + np.linspace(0, 1, STEPS)[None, :, None] * (Q - P)[:, None, :]
    ij = (pts // cell).astype(int)
    d = np.linalg.norm(Q - P, axis=1)
    A = sp.coo_matrix((np.repeat(d / STEPS, STEPS), (np.repeat(np.arange(LINKS), STEPS),
                       (ij[..., 0] * G + ij[..., 1]).ravel())), shape=(LINKS, G * G)).tocsr()
    A.sum_duplicates()
    return A


def laplacian(G):
    k = np.arange(G * G).reshape(G, G)
    i = np.r_[k[:-1].ravel(), k[:, :-1].ravel()]
    j = np.r_[k[1:].ravel(), k[:, 1:].ravel()]
    W = sp.coo_matrix((np.ones(len(i)), (i, j)), shape=(G * G, G * G))
    W = W + W.T
    return sp.diags(np.asarray(W.sum(1)).ravel()) - W


for G in (32, 64):
    M, A = G * G, crossing_lengths(G)
    P = (sp.diags(np.full(M, 1 / 0.05 ** 2)) + 6 * laplacian(G) + (A.T @ A) / 40.0).tocsc()
    dense = P.toarray()
    t0 = time.perf_counter()
    cho_factor(dense, lower=True, check_finite=False)
    t1 = time.perf_counter()
    lu = splu(P, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True))
    t2 = time.perf_counter()
    print(f'M = {M}: dense Cholesky {1e3 * (t1 - t0):.0f} ms, sparse factorization {1e3 * (t2 - t1):.0f} ms, '
          f'precision density {100 * P.nnz / M ** 2:.0f}%, factor density {100 * (lu.L.nnz + lu.U.nnz) / M ** 2:.0f}%')
