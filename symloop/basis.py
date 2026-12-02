"""Symmetry basis: 30 candidate generators, their prolongation, and the matrix A.

A generator  v = xi(x,t,u) d/dx + tau(x,t,u) d/dt + phi(x,t,u) d/du  is a Lie point symmetry of u_t = F exactly when
    pr v (u_t - F) = 0     on solutions.
xi, tau, phi are combinations of 10 monomials, so v = sum_i w_i e_i over 30 basis fields e_i, and the condition is
LINEAR in w:    sum_i w_i C_i(x, t, u, u_x, u_xx, u_xxx) = 0   at every point.
The columns C_i are derived symbolically once from eq.F (sympy); evaluated at n points they form A (n x 30).
"""
import numpy as np
import torch
import sympy as sp

x,t,u = sp.symbols("x t u")
u_x, u_t, u_xx, u_xt, u_xxx = sp.symbols("u_x u_t u_xx u_xt u_xxx")
JET = (x, t, u, u_x, u_xx, u_xxx)            # what the columns depend on after restricting to solutions
GF = sp.Function("G")(u)                     # unknown source g(u), as a function of u
G, G1, NU = sp.symbols("G G1 nu")            # placeholders for g(u), g'(u) and nu in the final columns

MONOMIALS = [sp.Integer(1), x, t, u, x**2, t**2, u**2, x*t, x*u, t*u]
MONO_NAMES = ["1", "x", "t", "u", "x^2", "t^2", "u^2", "xt", "xu", "tu"]
COMPONENTS = ("xi", "tau", "phi")

def basis_fields():
    """30 triples (xi, tau, phi) with one monomial in one component, and their names ("tau:u", ...).
    Order: 0-9 xi, 10-19 tau, 20-29 phi; inside each block the order of MONOMIALS."""
    fields,names = [],[]
    for c,comp in enumerate(COMPONENTS):
        for m,mname in zip(MONOMIALS,MONO_NAMES):
            triple = [sp.Integer(0)] * 3
            triple[c] = m
            fields.append(tuple(triple))
            names.append(f"{comp}:{mname}")
    return fields,names
def generator_vector(gen):
    """{"xi": {"t": 1}, "phi": {"1": 1}}  ->  30 coefficients w (same order as basis_fields)."""
    w = np.zeros(30)
    for c, comp in enumerate(COMPONENTS):
        for mname,coef in gen.get(comp,{}).items():
            w[10 * c + MONO_NAMES.index(mname)] = coef
    return w
NEXT_X = {u: u_x, u_x: u_xx, u_xx: u_xxx, u_t: u_xt}
NEXT_T = {u: u_t, u_x: u_xt}

def Dx(f):
    """Total x-derivative on jet space: d/dx plus the chain rule through every jet coordinate f depends on."""
    return sp.diff(f, x) + sum(sp.diff(f, z) * dz for z, dz in NEXT_X.items())
def Dt(f):
    """Total t-derivative (applied to xi, tau, phi: functions of x, t, u)."""
    return sp.diff(f, t) + sum(sp.diff(f, z) * dz for z, dz in NEXT_T.items())

def criterion(eq, xi, tau, phi, g=GF, nu=NU):
    """pr v (u_t - F) for the generator (xi, tau, phi), before using the equation."""
    F = eq.F(x, t, u, u_x, u_xx, g, nu)
    phi_x = Dx(phi) - u_x * Dx(xi) - u_t * Dx(tau)
    phi_t = Dt(phi) - u_x * Dt(xi) - u_t * Dt(tau)
    phi_xx = Dx(phi_x) - u_xx * Dx(xi) - u_xt * Dx(tau)
    pr_F = (xi * sp.diff(F, x) + tau * sp.diff(F, t) + phi * sp.diff(F, u)
            + phi_x * sp.diff(F, u_x) + phi_xx * sp.diff(F, u_xx))
    return phi_t - pr_F

def on_solutions(eq, expr, g=GF, nu=NU):
    """Replace u_t and u_xt by the equation (u_t = F, u_xt = D_x F): only x, t, u, u_x, u_xx, u_xxx remain."""
    F = eq.F(x, t, u, u_x, u_xx, g, nu)
    return expr.subs({u_xt: Dx(F), u_t: F}).expand()

def symbolic_columns(eq):
    """The 30 columns C_i as sympy expressions in (x, t, u, u_x, u_xx, u_xxx, G, G1, nu)."""
    cols = []
    for field in basis_fields()[0]:
        c = on_solutions(eq, criterion(eq, *field))
        c = c.subs(sp.Derivative(GF, u), G1).subs(GF, G)
        assert not c.has(GF), "a column needs g'' or higher: not supported"
        cols.append(c)
    return cols
class Basis:
    """Columns of one equation, derived once; matrix(...) evaluates A at the network's jets."""
    def __init__(self,eq):
        self.eq = eq
        self.names = basis_fields()[1]
        self.exprs = symbolic_columns(eq)
        self.funs = [sp.lambdify(JET + (G, G1, NU), c, "numpy") for c in self.exprs]

    def matrix(self, s, t,J, g_model, nu):
        """A (n x 30) at points x, t with DETACHED jets J (u, u_x, u_xx, u_xxx).
        The gradient reaches g_model (through g and g') and nu only."""
        x, t = s.detach(), t.detach()
        u_ = J["u"].clone().requires_grad_(True)
        g = g_model(u_)
        g1 = torch.autograd.grad(g, u_, grad_outputs=torch.ones_like(g),create_graph=True)[0]
        args = (x,t,u_,J["u_x"],J["u_xx"],J["u_xxx"],g,g1,nu)
        ones = torch.ones_like(x)
        return torch.stack([f(*args) * ones for f in self.funs],dim=1)