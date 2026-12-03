"""Symmetry loss for any candidate generators (design notes section 2.4).

    L_sym(V) = mean over points and candidates of (A_n v)^2,    A_n = A / scale,   |v| = 1

scale = RMS of each column of A, computed ONCE from the baseline model and then fixed, so v means the same in the loss
as in the SVD of the baseline: if v is a right singular vector of A_n with singular value s (same n points),
mean((A_n v)^2) = s^2 / n.
"""
import numpy as np
import torch

def rms_scale(A):
    """RMS of each column of A (n x 30); columns that are zero (d/dx, d/dt) get scale 1."""
    A = np.asarray(A.detach() if torch.is_tensor(A) else A,dtype = float)
    scale = np.sqrt(np.mean(A**2, axis=0))
    return np.where(scale < 1e-12 * scale.max(),1.0,scale)

def unit(W,scale):
    """Generators in original coefficients W (m x 30) -> unit vectors in scaled coordinates (m x 30)."""
    V = np.atleast_2d(W) * scale
    return V / np.linalg.norm(V, axis=1, keepdims=True)

class LearnableGen(torch.nn.Module):
    """Candidate generators whose non-zero components are trained; zero components stay exactly 0.
    Every row is renormalised to length 1 at each call, so the loss cannot shrink v to 0."""
    def __init__(self,V0):
        super().__init__()
        V0 = torch.as_tensor(np.atleast_2d(V0),dtype=torch.float64)
        self.register_buffer("mask", (V0 != 0).double())
        self.P = torch.nn.Parameter(V0.clone())

    def forward(self):
        V = self.P * self.mask
        return V / V.norm( dim=1, keepdim=True)
    
def sym_loss(A,V,scale):
    """mean over points and candidates of (A_n v)^2.   A: (n x 30) from Basis.matrix, V: (m x 30) unit vectors
    in scaled coordinates (numpy array or the output of a LearnableGen), scale: (30,) fixed."""
    A_n = A / torch.as_tensor(scale)
    R = A_n @ torch.as_tensor(V).T
    return torch.mean(R**2)