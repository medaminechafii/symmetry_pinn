"""Symmetry basis: 30 candidate generators, their prolongation, and the matrix A.

A generator  v = xi(x,t,u) d/dx + tau(x,t,u) d/dt + phi(x,t,u) d/du  is a Lie point symmetry of u_t = F exactly when
    pr v (u_t - F) = 0     on solutions.
xi, tau, phi are combinations of 10 monomials, so v = sum_i w_i e_i over 30 basis fields e_i, and the condition is
LINEAR in w:    sum_i w_i C_i(x, t, u, u_x, ..., u_x^(2n-1)) = 0   at every point,
for an equation of order n in x (n = 2: up to u_xxx; n = 3, KdV: up to u_xxxxx).
The columns C_i are derived symbolically once from eq.F (sympy); evaluated at n points they form A (n x 30).
"""
import numpy as np
import torch
import sympy as sp

x, t, u = sp.symbols("x t u")
MAX_ORDER = 3                                               # highest order of F supported (KdV)
UX = [u] + [sp.Symbol("u_" + "x" * k) for k in range(1, 2 * MAX_ORDER + 1)]      # u, u_x, u_xx, ...
UXT = [sp.Symbol("u_" + "x" * k + "t") for k in range(0, MAX_ORDER + 1)]          # u_t, u_xt, u_xxt, ...
GF = sp.Function("G")(u)                                    # unknown source g(u), as a function of u
GD = sp.symbols(f"G0:{MAX_ORDER}")                          # placeholders for g, g', g'', ... in the final columns
NU = sp.Symbol("nu")                                        # placeholder for nu

MONOMIALS = [sp.Integer(1), x, t, u, x**2, t**2, u**2, x*t, x*u, t*u]
MONO_NAMES = ["1", "x", "t", "u", "x^2", "t^2", "u^2", "xt", "xu", "tu"]
COMPONENTS = ("xi", "tau", "phi")


def basis_fields():
    """30 triples (xi, tau, phi) with one monomial in one component, and their names ("tau:u", ...).
    Order: 0-9 xi, 10-19 tau, 20-29 phi; inside each block the order of MONOMIALS."""
    fields, names = [], []
    for c, comp in enumerate(COMPONENTS):
        for m, mname in zip(MONOMIALS, MONO_NAMES):
            triple = [sp.Integer(0)] * 3
            triple[c] = m
            fields.append(tuple(triple))
            names.append(f"{comp}:{mname}")
    return fields, names


def generator_vector(gen):
    """{"xi": {"t": 1}, "phi": {"1": 1}}  ->  30 coefficients w (same order as basis_fields)."""
    w = np.zeros(30)
    for c, comp in enumerate(COMPONENTS):
        for mname, coef in gen.get(comp, {}).items():
            w[10 * c + MONO_NAMES.index(mname)] = coef
    return w


NEXT_X = dict(zip(UX[:-1], UX[1:])) | dict(zip(UXT[:-1], UXT[1:]))     # u -> u_x -> u_xx ..., u_t -> u_xt -> ...
NEXT_T = {u: UXT[0]}


def Dx(f):
    """Total x-derivative on jet space: d/dx plus the chain rule through every jet coordinate f depends on."""
    return sp.diff(f, x) + sum(sp.diff(f, z) * dz for z, dz in NEXT_X.items())


def Dt(f):
    """Total t-derivative (applied to xi, tau, phi: functions of x, t, u)."""
    return sp.diff(f, t) + sum(sp.diff(f, z) * dz for z, dz in NEXT_T.items())


def rhs(eq, g=GF, nu=NU):
    """eq.F on the symbolic jet (u_xxx is passed always; second-order equations ignore it)."""
    return eq.F(x, t, u, UX[1], UX[2], g, nu, u_xxx=UX[3])


def criterion(eq, xi, tau, phi, g=GF, nu=NU):
    """pr v (u_t - F) for the generator (xi, tau, phi), before using the equation.
    phi^x = D_x phi - u_x D_x xi - u_t D_x tau,  phi^(x^(k+1)) = D_x phi^(x^k) - u_(x^(k+1)) D_x xi - u_(x^k t) D_x tau."""
    F = rhs(eq, g, nu)
    phi_t = Dt(phi) - UX[1] * Dt(xi) - UXT[0] * Dt(tau)
    pr_F = xi * sp.diff(F, x) + tau * sp.diff(F, t) + phi * sp.diff(F, u)
    phi_k = phi
    for k in range(1, eq.order + 1):
        phi_k = Dx(phi_k) - UX[k] * Dx(xi) - UXT[k - 1] * Dx(tau)
        pr_F += phi_k * sp.diff(F, UX[k])
    return phi_t - pr_F


def on_solutions(eq, expr, g=GF, nu=NU):
    """Replace u_t, u_xt, u_xxt, ... by the equation (u_(x^k t) = D_x^k F): only x, t, u and x-derivatives remain."""
    F = rhs(eq, g, nu)
    subs, Fk = {}, F
    for k in range(eq.order):
        subs[UXT[k]] = Fk
        Fk = Dx(Fk)
    for k in reversed(range(eq.order)):                    # highest first, so no substituted symbol reappears
        expr = expr.subs(UXT[k], subs[UXT[k]])
    return expr.expand()


def jet_symbols(eq):
    """What the columns depend on after restricting to solutions: x, t, u, u_x, ..., u_x^(2n-1)."""
    return (x, t) + tuple(UX[: 2 * eq.order])


def symbolic_columns(eq):
    """The 30 columns C_i as sympy expressions in the jet, g and its derivatives (G0, G1, ...) and nu."""
    cols = []
    for field in basis_fields()[0]:
        c = on_solutions(eq, criterion(eq, *field))
        for k in reversed(range(1, eq.order)):            # g^(k) -> G_k, highest derivative first
            c = c.subs(sp.Derivative(GF, (u, k)), GD[k])
        c = c.subs(GF, GD[0])
        assert not c.has(GF), "a column needs a derivative of g beyond order n - 1: not supported"
        cols.append(c)
    return cols


class Basis:
    """Columns of one equation, derived once; matrix(...) evaluates A at the network's jets."""

    def __init__(self, eq):
        self.eq = eq
        self.names = basis_fields()[1]
        self.exprs = symbolic_columns(eq)
        self.jet_keys = ["u"] + ["u_" + "x" * k for k in range(1, 2 * eq.order)]
        self.funs = [sp.lambdify(jet_symbols(eq) + GD[:eq.order] + (NU,), c, "numpy") for c in self.exprs]

    def matrix(self, s, t, J, g_model, nu):
        """A (n x 30) at points x, t with DETACHED jets J (u, u_x, ..., u_x^(2n-1)).
        The gradient reaches g_model (through g and its derivatives) and nu only."""
        x, t = s.detach(), t.detach()
        u_ = J["u"].clone().requires_grad_(True)
        gs = [g_model(u_)]
        for _ in range(1, self.eq.order):
            gs.append(torch.autograd.grad(gs[-1], u_, grad_outputs=torch.ones_like(gs[-1]), create_graph=True)[0])
        args = (x, t, u_) + tuple(J[k] for k in self.jet_keys[1:]) + tuple(gs) + (nu,)
        ones = torch.ones_like(x)
        return torch.stack([f(*args) * ones for f in self.funs], dim=1)