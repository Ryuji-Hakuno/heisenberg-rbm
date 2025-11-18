# rbm_wavefunction.py
import numpy as np

class ComplexRBM:
    """
    Complex-valued RBM wavefunctions.

    V is (D, N) matrix of spins (±1).
    """
    def __init__(self, N, M, rng, sigma):
        """
        Parameters:
            N : number of visible units (= number of spins)
            M : number of hidden units
            rng : numpy.random.Generator
            sigma : stddev of initial weights
        """
        self.N = N
        self.M = M
        self.rng = rng
        self.sigma = sigma
        self.init_params()

    def init_params(self):
        """Initialize RBM parameters with Gaussian."""
        self.W = (self.rng.normal(0, self.sigma, (self.N, self.M))
               + 1j * self.rng.normal(0, self.sigma, (self.N, self.M))).astype(np.complex128)
        self.a = (self.rng.normal(0, self.sigma, self.N)
               + 1j * self.rng.normal(0, self.sigma, self.N)).astype(np.complex128)
        self.b = (self.rng.normal(0, self.sigma, self.M)
               + 1j * self.rng.normal(0, self.sigma, self.M)).astype(np.complex128)

    def psi(self, V):
        """
        Compute normalized RBM wavefunction psi(V).

        Args:
            V : (D, N) matrix of spin configurations, each row is ±1

        """
        theta = V @ self.W + self.b[np.newaxis, :]
        psi = np.prod(2.0 * np.cosh(theta), axis=1) * np.exp(V @ self.a)
        psi /= np.linalg.norm(psi)
        return psi
