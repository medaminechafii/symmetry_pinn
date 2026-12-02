"""The interface every PDE implements.  An equation is written in evolution form

    u_t = F(x, t, u, u_x, u_xx; g, nu)

F is written ONCE with ordinary + - * operators, so the same method works for
    torch tensors  (PDE loss: jets of the network, g = g_hat(u), nu = nu_hat)
    sympy symbols  (basis.py: the symmetry condition, g = G(u) an unknown function)
    numpy arrays   (checks on the exact solution)
"""  
class Equation:
    """Base class. Subclasses set `name` and GENERATORS, and implement F and true symmetries."""
    name = "equation"
    GENERATORS = {} # name -> {"xi":{monomial coeff},"tau":{...},"phi":{...}}
    def F(self,x,t,u,u_x,u_xx,g,nu):
        """Right-hand side of u_t = F."""
        raise NotImplementedError
    def residual(self,J,x,t,g_model,nu):
        """u_t - F at every point (zero on exact solutions). J: jets dict from jets.py (needs u, u_t, u_x, u_xx)."""
        g = g_model(J["u"])
        return J["u_t"] - self.F(x,t,J["u"],J["u_x"],J["u_xx"],g,nu)
    def true_symmetries(self,source):
        """Names of the generators (keys of GENERATORS) that are exact symmetries for data set `source`."""
        raise NotImplementedError
    