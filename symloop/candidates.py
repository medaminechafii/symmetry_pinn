"""Candidate generators from the SVD of A_n, and how they are tidied before testing.

All vectors are in SCALED coordinates (A_n = A / scale) and have unit length, as in sym_loss:
    svd_candidates   smallest right singular vectors of A_n, orthogonal to directions already known
    sparse_rotate    rotate a few candidates inside their span to the sparsest basis (LieNLSD section 4.4)
    clean            set small components (in original coefficients) to 0
    span_distance    distance of a vector from a span: 0 = inside, 1 = orthogonal
    angle_deg        angle between two directions (how far a learned generator drifted)
    original         scaled -> original coefficients (what Config.W stores)
Pure numpy: no model, no training. loop.py builds A_n and decides what to accept.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

from symloop.basis import basis_fields

NAMES = basis_fields()[1]
TRIVIAL = [NAMES.index("xi:1"), NAMES.index("tau:1")]    # d/dx, d/dt: symmetries of every equation without explicit x, t

def orth_basis(vecs, n=30):
    """Orthonormal basis (as columns) of the span of the given vectors; shape (n, 0) if there are none."""
    if len(vecs) == 0:
        return np.zeros((n, 0))
    U, s, _ = np.linalg.svd(np.array(vecs).T, full_matrices=False)
    return U[:, s > 1e-10 * s[0]]


def span_distance(v, vecs):
    """|v - projection of v onto span(vecs)| / |v| = sin(angle between v and the span)."""
    K = orth_basis(vecs, len(v))
    return float(np.linalg.norm(v - K @ (K.T @ v)) / np.linalg.norm(v))


def angle_deg(v, w):
    """Angle between the DIRECTIONS of v and w in degrees, 0..90 (v and -v are the same generator)."""
    c = abs(float(v @ w)) / (np.linalg.norm(v) * np.linalg.norm(w))
    return float(np.degrees(np.arccos(min(1.0, c))))

def svd_candidates(A_n, known, n_cand):
    """The n_cand smallest right singular vectors of A_n inside the complement of span(known).
    Returns V (n_cand x 30, unit rows, scaled coordinates, best first) and s / sqrt(n):
    for each candidate, sym_loss on the same points = (s / sqrt(n))**2."""
    n_basis = A_n.shape[1]
    K = orth_basis(known, n_basis)
    P = np.eye(n_basis) - K @ K.T                      # projector onto the complement of span(known)
    U, s, _ = np.linalg.svd(P)
    Q = U[:, s > 0.5]                                  # orthonormal basis of the complement (its singular values are 1)
    _, sv, Vt = np.linalg.svd(A_n @ Q, full_matrices=False)
    order = np.argsort(sv)[:n_cand]
    V = (Q @ Vt[order].T).T
    return V / np.linalg.norm(V, axis=1, keepdims=True), sv[order] / np.sqrt(len(A_n))

def clean(v, scale, thr):
    """Zero the small components: in ORIGINAL coefficients, divide by the largest |component|, set those below thr
    to 0, back to a unit vector in scaled coordinates. Assumption: true symmetries are sparse in the basis."""
    w = v / scale
    w = w / np.abs(w).max()
    w = np.where(np.abs(w) < thr, 0.0, w)
    v = w * scale
    return v / np.linalg.norm(v)

def sparse_rotate(V, scale, n_starts=10, seed=0):
    """Rotate k candidates inside their span to the sparsest basis (LieNLSD section 4.4): minimise the sum over vectors
    of L1/L2 of the ORIGINAL coefficients. The span is unchanged. Nelder-Mead over the k(k-1)/2 rotation angles."""
    k = len(V)
    if k < 2:
        return V
    Q, iu = V.T, np.triu_indices(k, 1)

    def rot(theta):
        S = np.zeros((k, k))
        S[iu] = theta
        return expm(S - S.T)

    def cost(theta):
        W = (Q @ rot(theta)) / scale[:, None]
        return float(np.sum(np.abs(W).sum(0) / np.linalg.norm(W, axis=0)))

    rng = np.random.default_rng(seed)
    best = min((minimize(cost, rng.uniform(-np.pi, np.pi, len(iu[0])), method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-12}) for _ in range(n_starts)),
               key=lambda o: o.fun)
    V = (Q @ rot(best.x)).T
    return V / np.linalg.norm(V, axis=1, keepdims=True)

def original(V, scale):
    """Scaled coordinates -> original coefficients (rows); sym_loss.unit(original(V, scale), scale) gives V back."""
    return np.atleast_2d(V) / scale