import numpy as np
import matplotlib.pyplot as plt

from heisenberg_rbm.hamiltonian import heisenberg, spins_matrix
from heisenberg_rbm.rbm_wavefunction import ComplexRBM
from heisenberg_rbm.train_rbm import train_rbm
from matplotlib import ticker as mticker

plt.rc("text", usetex=True)          # LaTeX 有効化
plt.rc("font", family="serif")       # セリフ体

import numpy as np
import matplotlib.pyplot as plt

def main():
    N = 8
    M = 8 * N
    J = 1.0
    eta = 1e-2
    eps = 1e-5
    max_iters = 5000
    seed = 0

    rng = np.random.default_rng(seed)

    H, states = heisenberg(N, J)
    V = spins_matrix(states, N)

    rbm = ComplexRBM(N=N, M=M, rng=rng, sigma=0.1)

    E_rbm, psi_rbm, E_his, it_his = train_rbm(rbm, H, V,
                               eta=eta,
                               eps=eps,
                               max_iters=max_iters)

    evals, evecs = np.linalg.eigh(H)
    psi_ed = evecs[:, 0]
    psi_ed /= np.linalg.norm(psi_ed)

    fig2 = plt.figure()
    plt.title("Energy Convergence of the RBM Wavefunction", fontsize=20)
    plt.plot(it_his, E_his, label=r'RBM')
    plt.ylabel(r'$E_\mathrm{RBM}$', fontsize=20)
    plt.xlabel(r'iteration', fontsize=20)
    plt.yticks(fontsize=16)
    plt.xticks(fontsize=16)
    xmin, xmax = plt.xlim()
    p = plt.plot([xmin, xmax],[min(evals), min(evals)], "red", linestyle='dashed', lw=1, label=r'Exact') # normal way
    plt.legend(fontsize=16)
    plt.subplots_adjust(bottom=0.2)
    plt.savefig("his.png")

    fig1 = plt.figure()
    x = np.arange(len(states))
    plt.title("Comparison of RBM and ED Wavefunction", fontsize=20)
    plt.plot(figsize=(15, 3))
    plt.yticks(fontsize=16)
    plt.plot(x, np.abs(psi_rbm), 'o-', ms=3, label=r'RBM $|\psi|$')
    plt.plot(x, np.abs(psi_ed),  '-', lw=1.1, label=r'Exact $|\psi|$')
    plt.ylabel(r'$|\psi|$', fontsize=20)
    plt.xlabel(r'basis for $S_z=0$ sector', fontsize=20, labelpad=40)
    plt.grid(alpha=0.4)
    spins = spins_matrix(states, N)
    neel1 = np.array([+1 if i % 2 == 0 else -1 for i in range(N)])
    neel2 = -neel1
    idx1 = np.where(np.all(spins == neel1, axis=1))[0][0]
    idx2 = np.where(np.all(spins == neel2, axis=1))[0][0]
    ax = plt.gca()
    ax.set_xticklabels([])
    ymin, ymax = plt.ylim()
    ax.set_xticks([])
    p = plt.plot([idx1, idx1],[ymin, max(np.abs(psi_ed))], "blue", linestyle='dashed', lw=1, label=r'Neel state') # normal way
    p = plt.plot([idx2, idx2],[ymin, max(np.abs(psi_ed))], "blue", linestyle='dashed', lw=1) # normal way
    plt.legend(fontsize=12)

    plt.text(idx1, ymin,
            r"$|\uparrow\downarrow\uparrow\downarrow\cdots\rangle$",
            ha='center', va='top', fontsize=14)

    plt.text(idx2, ymin,
            r"$|\downarrow\uparrow\downarrow\uparrow\cdots\rangle$",
            ha='center', va='top', fontsize=14)
    
    plt.ylim(0, ymax)
    plt.subplots_adjust(bottom=0.2)
    #plt.show()
    plt.savefig("GS.png")

    print("E_RBM =", E_rbm)
    print("E_ED  =", evals[0])

if __name__ == "__main__":
    main()
