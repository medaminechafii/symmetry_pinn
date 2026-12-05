"""The interface every PDE implements.  An equation is written in evolution form

    u_t = F(x, t, u, u_x, u_xx; g, nu)

F is written ONCE with ordinary + - * operators, so the same method works for
    torch tensors  (PDE loss: jets of the network, g = g_hat(u), nu = nu_hat)
    sympy symbols  (basis.py: the symmetry condition, g = G(u) an unknown function)
    numpy arrays   (checks on the exact solution)
"""  
class Equation:
    """Base class. Subclasses set `name`, GENERATORS (and `order`, `nu_true` if they differ), implement F and
    true_symmetries."""
    name = "equation"
    order = 2            # highest x-derivative in F: 2 (u_xx) or 3 (u_xxx, KdV)
    nu_true = 0.1        # true value of the learned coefficient in our data (nu; KdV: the dispersion delta)
    GENERATORS = {}      # name -> {"xi": {monomial: coeff}, "tau": {...}, "phi": {...}}

    def F(self, x, t, u, u_x, u_xx, g, nu, u_xxx=0):
        """Right-hand side of u_t = F. u_xxx is used only by third-order equations."""
        raise NotImplementedError

    def residual(self, J, x, t, g_model, nu):
        """u_t - F at every point (zero on exact solutions). J: jets from jets.py (u, u_t, u_x, u_xx[, u_xxx])."""
        g = g_model(J["u"])
        return J["u_t"] - self.F(x, t, J["u"], J["u_x"], J["u_xx"], g, nu, u_xxx=J.get("u_xxx", 0))

    def stiffness(self, nu, k_max):
        """Largest |eigenvalue| of the linear term at wave number k_max (for the solver's time step)."""
        return nu * k_max ** self.order

    def true_symmetries(self, source):
        """Names of the generators (keys of GENERATORS) that are exact symmetries for data set `source`."""
        raise NotImplementedError