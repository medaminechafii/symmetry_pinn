"""Derivatives ("jets") of the solution network by automatic differentiation.

    jets(model, x, t, order=3)  ->  {"u", "u_t", "u_x", "u_xx", "u_xxx"}
Exact derivatives of the network function (no finite differences). x and t must have requires_grad=True.
"""
import numpy as np
import torch

def as_inputs(x,t):
    """numpy or tensor -> float64 tensors with requires_grad=True (needed to differentiate with respect to them)."""
    x = torch.as_tensor(np.asarray(x,dtype=float)).clone().requires_grad_(True)
    t = torch.as_tensor(np.asarray(t,dtype=float)).clone().requires_grad_(True)
    return x,t

def d(f,z):
    """df/dz at every point. f: (n,) values, z: (n,) inputs, f[i] depending only on z[i]."""
    return torch.autograd.grad(f,z,grad_outputs=torch.ones_like(f), create_graph=True)[0]

def jets(model, x, t, order=3, with_t=True):
    """u and its x-derivatives up to `order` (keys u_x, u_xx, ...), plus u_t if with_t"""
    u = model(x,t)
    J = {"u": u}
    if with_t:
        J["u_t"] = d(u,t)
    f = u
    for n in range(1, order + 1):
        f = d(f,x)
        J["u_" + "x" * n] = f
    return J

def detach(J):
    """Same jets, cut from the graph: used as fixed numbers (no gradient flows back into the network)."""
    return {k: v.detach()for k,v in J.items()}