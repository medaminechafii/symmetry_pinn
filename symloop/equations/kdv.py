"""Korteweg-de Vries with a source:   u_t = -u u_x - nu u_xxx + g(u)      (third order; nu = the dispersion delta)

True symmetries in our quadratic library (checked against the symmetry condition in basis.py):
    kdv_g0      g = 0      d/dx, d/dt, Galilean, scaling        (the classical KdV algebra)
    kdv_const   g = 0.5    d/dx, d/dt, Galilean, scaling_const  (scaling deformed by t, t^2 terms)
    kdv_cubic   g = -u^3   d/dx, d/dt                            (control: no polynomial g keeps the scaling,
                                                                  which needs g homogeneous of degree 5/2)
Scaling: x -> lam x, t -> lam^3 t, u -> u / lam^2; u_t, u u_x and u_xxx all scale as lam^-5.
"""
from symloop.equations.base import Equation


class KdV(Equation):
    name = "kdv"
    order = 3
    nu_true = 0.02
    GENERATORS = {
        "d/dx":          {"xi": {"1": 1}},
        "d/dt":          {"tau": {"1": 1}},
        "Galilean":      {"xi": {"t": 1}, "phi": {"1": 1}},                                  # t d/dx + d/du
        "scaling":       {"xi": {"x": 1}, "tau": {"t": 3}, "phi": {"u": -2}},                # x d/dx + 3t d/dt - 2u d/du
        # g = k = 0.5: x d/dx + (5k/2) t^2 d/dx + 3t d/dt + (5k t - 2u) d/du
        "scaling_const": {"xi": {"x": 1, "t^2": 1.25}, "tau": {"t": 3}, "phi": {"t": 2.5, "u": -2}},
    }
    TRUE = {
        "kdv_g0":    ("d/dx", "d/dt", "Galilean", "scaling"),
        "kdv_const": ("d/dx", "d/dt", "Galilean", "scaling_const"),
        "kdv_cubic": ("d/dx", "d/dt"),
    }

    def F(self, x, t, u, u_x, u_xx, g, nu, u_xxx=0):
        return -u * u_x - nu * u_xxx + g

    def true_symmetries(self, source):
        return self.TRUE[source]