"""Reaction-diffusion:   u_t = nu u_xx + g(u)      (Burgers without the u u_x term)

Data sets (names as in data.py) and their classical Lie point symmetries (checked against the symmetry condition in basis.py):
    rd_cubic       g = -u^3            d/dx, d/dt, scaling
    rd_cubic_e01   g = -u^3 + 0.1 u    d/dx, d/dt
    fisher         g = u (1 - u)       d/dx, d/dt      (Fisher-KPP: the loop should accept nothing)
Scaling: x -> lam x, t -> lam^2 t, u -> u / lam; every term then scales as lam^-3 (u_t, nu u_xx, u^3).
Here the u-part of scaling is fixed ONLY by g (no u u_x term), unlike Burgers, where u u_x already fixes u -> u / lam.
"""
from symloop.equations.base import Equation


class ReactionDiffusion(Equation):
    name = "reaction_diffusion"
    GENERATORS = {
        "d/dx":    {"xi": {"1": 1}},
        "d/dt":    {"tau": {"1": 1}},
        "scaling": {"xi": {"x": 1}, "tau": {"t": 2}, "phi": {"u": -1}},   # x d/dx + 2t d/dt - u d/du
    }
    TRUE = {
        "rd_cubic":     ("d/dx", "d/dt", "scaling"),
        "rd_cubic_e01": ("d/dx", "d/dt"),
        "fisher":       ("d/dx", "d/dt"),
    }

    def F(self, x, t, u, u_x, u_xx, g, nu):
        return nu * u_xx + g

    def true_symmetries(self, source):
        return self.TRUE[source]