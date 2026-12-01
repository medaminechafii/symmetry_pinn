"""What is trained: the solution network u_hat(x, t), the source model g_hat(u) and nu_hat.

    u_hat(x, t) = MLP(sin x, cos x, t)          periodic in x by construction
    g_hat(u)    = sum_{k=1..5} c_k u^k  (poly)  or  net(u) - net(0)  (MLP);  g_hat(0) = 0 in both
    nu_hat      = exp(log_nu)                    always positive
Layer order and attribute names as in the prototype, so the same seed gives the same initial weights and
the prototype's saved models load.
"""
import numpy as np
import torch
torch.set_default_dtype(torch.float64)

class SolutionNet(torch.nn.Module):
    """u_hat(x,t): inputs (sin jx, cos jx, j = 1..K) and t -> depth tanh layers of given width -> 1."""

    def __init__(self, width=64, depth=3, K=1):
        super().__init__()
        self.K = K
        layers, n_in = [], 2 * K + 1
        for _ in range(depth):
            layers += [torch.nn.Linear(n_in, width), torch.nn.Tanh()]
            n_in = width
        layers += [torch.nn.Linear(n_in,1)]
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x, t):
        feats = []
        for j in range(1,self.K + 1):
            feats += [torch.sin(j * x), torch.cos(j * x)]
        return self.net(torch.stack(feats + [t], dim=-1)).squeeze(-1)

class PolyG(torch.nn.Module):
    """g_hat(u) = sum{k=1..k_max} c_k u^k; no constant term, so g_hat(0) = 0."""

    def __init__(self,k_max=5):
        super().__init__()
        self.k_max = k_max
        self.c = torch.nn.Parameter(torch.zeros(k_max))
    
    def forward(self,u):
        powers = torch.stack([u**k for k in range(1, self.k_max + 1)], dim = -1) # (n,k_max)
        return (powers * self.c).sum(-1)
    
class MLPG(torch.nn.Module):
    """g_hat(u) = net(u) - net(0),  net: 1 -> width -> ... -> 1 (tanh);  g_hat(0) = 0 exactly."""

    def __init__(self, width=32, depth=2):
        super().__init__()
        layers, n_in = [], 1
        for _ in range(depth):
            layers += [torch.nn.Linear(n_in,width),torch.nn.Tanh()]
            n_in = width
        layers += [torch.nn.Linear(width,1)]
        self.net = torch.nn.Sequential(*layers)
    def forward(self,u):
        out = self.net(u.unsqueeze(-1)).squeeze(-1)
        return out - self.net(torch.zeros(1,1)).squeeze(-1)
    
class PositiveParam(torch.nn.Module):
    """A learnable positive number, stored as its log: value = exp(log_value)."""

    def __init__(self,value):
        super().__init__()
        self.log_value = torch.nn.Parameter(torch.tensor(float(np.log(value))))

    def forward(self):
        return torch.exp(self.log_value)
        
G_MODELS = {"poly": PolyG,"MLP":MLPG}

def make_g(arm):
    """New g_hat for an arm name ("poly" or "MLP")."""
    return G_MODELS[arm]()
