"""Reaction-diffusion:   u_t = nu u_xx + g(u)      (Burgers without the u u_x term)

Data sets (names as in data.py) and their classical Lie point symmetries (checked against the symmetry condition in basis.py):
    rd_cubic       g = -u^3            d/dx, d/dt, scaling      x d/dx + 2t d/dt - u d/du
    rd_u2          g = -u^2            d/dx, d/dt, scaling_u2   x d/dx + 2t d/dt - 2u d/du
    rd_u5          g = -u^5            d/dx, d/dt, scaling_u5   x d/dx + 2t d/dt - u/2 d/du
    rd_exp         g = -exp(u)         d/dx, d/dt, scaling_exp  x d/dx + 2t d/dt - 2 d/du   (a shift in u)
    rd_cubic_e01   g = -u^3 + 0.1 u    d/dx, d/dt
    fisher         g = u (1 - u)       d/dx, d/dt      (Fisher-KPP: the loop should accept nothing)
    rd_lin         g = -u              d/dx, d/dt, u_scale, galilean_heat, scaling_lin
    heat           g = 0               d/dx, d/dt, scaling_heat, u_scale, u_shift, sup_x, sup_x2, galilean_heat
                   (linear: u -> u + eps w for every solution w; in the basis w = 1, x, x^2 + 2 nu t)
The generators with nu in them use nu = 0.1 (data.NU): 2 nu = 0.2.
g = -u^n: x -> lam x, t -> lam^2 t, u -> lam^(-2/(n-1)) u; the u-weight -2/(n-1) is fixed ONLY by g (no u u_x term).
Scaling: x -> lam x, t -> lam^2 t, u -> u / lam; every term then scales as lam^-3 (u_t, nu u_xx, u^3).
Here the u-part of scaling is fixed ONLY by g (no u u_x term), unlike Burgers, where u u_x already fixes u -> u / lam.
"""
from symloop.equations.base import Equation


class ReactionDiffusion(Equation):
    name = "reaction_diffusion"
    GENERATORS = {
        "d/dx":        {"xi": {"1": 1}},
        "d/dt":        {"tau": {"1": 1}},
        "scaling":     {"xi": {"x": 1}, "tau": {"t": 2}, "phi": {"u": -1}},     # g = -u^3
        "scaling_u2":  {"xi": {"x": 1}, "tau": {"t": 2}, "phi": {"u": -2}},     # g = -u^2
        "scaling_u5":  {"xi": {"x": 1}, "tau": {"t": 2}, "phi": {"u": -0.5}},   # g = -u^5
        "scaling_exp": {"xi": {"x": 1}, "tau": {"t": 2}, "phi": {"1": -2}},     # g = -exp(u)
        "scaling_heat":  {"xi": {"x": 1}, "tau": {"t": 2}},                       # g = 0: x d/dx + 2t d/dt
        "u_scale":       {"phi": {"u": 1}},                                       # linear g: u d/du
        "u_shift":       {"phi": {"1": 1}},                                       # g = 0: d/du
        "sup_x":         {"phi": {"x": 1}},                                       # g = 0: x d/du
        "sup_x2":        {"phi": {"x^2": 1, "t": 0.2}},                           # g = 0: (x^2 + 2 nu t) d/du
        "galilean_heat": {"xi": {"t": -0.2}, "phi": {"xu": 1}},                   # linear g: -2 nu t d/dx + x u d/du
        "scaling_lin":   {"xi": {"x": 1}, "tau": {"t": 2}, "phi": {"tu": -2}},    # g = -u: x d/dx + 2t d/dt - 2t u d/du
    }
    TRUE = {
        "rd_cubic":     ("d/dx", "d/dt", "scaling"),
        "rd_u2":        ("d/dx", "d/dt", "scaling_u2"),
        "rd_u5":        ("d/dx", "d/dt", "scaling_u5"),
        "rd_exp":       ("d/dx", "d/dt", "scaling_exp"),
        "rd_cubic_e01": ("d/dx", "d/dt"),
        "fisher":       ("d/dx", "d/dt"),
        "rd_lin":       ("d/dx", "d/dt", "u_scale", "galilean_heat", "scaling_lin"),
        "heat":         ("d/dx", "d/dt", "scaling_heat", "u_scale", "u_shift", "sup_x", "sup_x2", "galilean_heat"),
    }
    def F(self, x, t, u, u_x, u_xx, g, nu, u_xxx=0):
        return nu * u_xx + g

    def true_symmetries(self, source):
        return self.TRUE[source]