# train_rbm.py
import numpy as np

def train_rbm(rbm, H, V, eta, eps, max_iters):
    """
    Train the RBM wavefunction via gradient descent.

    Args:
        rbm : ComplexRBM
        H   : (D, D) Hamiltonian matrix in Sz=0 sector
        V   : (D, N) spin configuration matrix (±1)
        eta : learning rate
        eps : convergence threshold
        max_iters : max number of iterations

    Returns:
        E   : final energy (float)
        psi : final normalized RBM wavefunction (D,)
    """
    D, N = V.shape
    M = rbm.M

    it = 0
    E_his=[]
    it_his=[]
    while True:
        # --- forward ---
        psi = rbm.psi(V)                # (D,)
        Hpsi = H @ psi                             # (D,)
        E = (psi.conjugate() @ Hpsi).real          # scalar

        # statistics
        theta = V @ rbm.W + rbm.b[np.newaxis, :]   # (D, M)
        T = np.tanh(theta)                         # (D, M)
        O_w = V[:, :, None] * T[:, None, :]        # (D, N, M)
        O_a = V                                    # (D, N)
        O_b = T                                    # (D, M)

        # weights |psi|^2
        w = np.abs(psi)**2
        w /= w.sum()

        # expectation values
        O_w_tot = (w[:, None, None] * O_w.conjugate()).sum(axis=0)  # (N, M)
        O_a_tot = (w[:, None]      * O_a.conjugate()).sum(axis=0)   # (N,)
        O_b_tot = (w[:, None]      * O_b.conjugate()).sum(axis=0)   # (M,)

        R = Hpsi - E * psi                        # (D,)
        rho = psi.conjugate() * R                 # (D,)

        # gradients
        Del_W = 2.0 * np.real(np.tensordot(rho, (O_w.conjugate() - O_w_tot), axes=(0, 0)))  # (N, M)
        Del_a = 2.0 * np.real(np.tensordot(rho, (O_a.conjugate() - O_a_tot), axes=(0, 0)))  # (N,)
        Del_b = 2.0 * np.real(np.tensordot(rho, (O_b.conjugate() - O_b_tot), axes=(0, 0)))  # (M,)

        # parameter update
        rbm.W -= eta * Del_W
        rbm.a -= eta * Del_a
        rbm.b -= eta * Del_b

        # convergence check
        num = (np.sum(np.abs(Del_W)**2)
             + np.sum(np.abs(Del_a)**2)
             + np.sum(np.abs(Del_b)**2))
        den = (np.sum(np.abs(rbm.W)**2)
             + np.sum(np.abs(rbm.a)**2)
             + np.sum(np.abs(rbm.b)**2))

        ratio = num / den if den > 0 else np.inf
        if it % 100 == 0:
            print(f"iter={it}, E={E:.8f}")
            E_his.append(E); it_his.append(it)

        if ratio < eps or it >= max_iters:
            break

        it += 1

    psi = rbm.psi(V)
    return E, psi, E_his, it_his
