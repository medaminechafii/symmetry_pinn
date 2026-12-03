"""Burgers with a source:   u_t = -u u_x + nu u_xx + g(u)

True symmetries (classical Lie point symmetries, checked against the symmetry condition in basis.py):
    g = 0              d/dx, d/dt, Galilean, scaling, projective
    g = -u^3           d/dx, d/dt, scaling
    g = -u^3 + eps u   d/dx, d/dt
    g = -u^2 (burgers_u2)  d/dx, d/dt      (only n = 3 balances u u_x under scaling)
"""
from symloop.equations.base import Equation
class Burgers(Equation):
    name = "burgers"
    GENERATORS = {
        "d/dx":       {"xi": {"1": 1}},
        "d/dt":       {"tau": {"1": 1}},
        "Galilean":   {"xi": {"t": 1}, "phi": {"1": 1}},                     # t d/dx + d/du
        "scaling":    {"xi": {"x": 1}, "tau": {"t": 2}, "phi": {"u": -1}},   # x d/dx + 2t d/dt - u d/du
        "projective": {"xi": {"xt": 1}, "tau": {"t^2": 1}, "phi": {"x": 1, "tu": -1}},  # xt d/dx + t^2 d/dt + (x - tu) d/du
    }
    TRUE = {
        "g0":         ("d/dx", "d/dt", "Galilean", "scaling", "projective"),
        "cubic":      ("d/dx", "d/dt", "scaling"),
        "cubic_e01":  ("d/dx", "d/dt"),
        "cubic_e003": ("d/dx", "d/dt"),
        "burgers_u2": ("d/dx", "d/dt"),
    }
    def F(self, x, t, u, u_x, u_xx, g, nu):
        return -u * u_x + nu * u_xx + g

    def true_symmetries(self, source):
        return self.TRUE[source]