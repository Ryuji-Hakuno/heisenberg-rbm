import numpy as np

def heisenberg(N: int, J: float):
    """
    Construct 1D Heisenberg Hamiltonian with PBC in the Sz=0 sector.

    Parameters:
        N: number of sites (must be even).
        J: coupling constant.

    Returns:
        H: (D, D) numpy array in the Sz=0 basis.
        states: list of integers labelling basis states.
    """
    if N % 2 != 0:
        raise ValueError("S_z=0 requires even N")
    states = [s for s in range(1<<N) if s.bit_count()==N//2]
    idx = {s:i for i,s in enumerate(states)}
    D = len(states)
    H = np.zeros((D, D), float)
    for r,s in enumerate(states):
        for j in range(N):
            k = (j+1) % N
            p, q = N-1-j, N-1-k
            si = 1 if ((s>>p)&1) else -1
            sj = 1 if ((s>>q)&1) else -1
            H[r,r] += (J/4.0)*si*sj
            if si != sj:
                # Flip spins at site j and j+1 (exchange up,down and down,up)
                sf = s ^ ((1<<p)|(1<<q))
                H[idx[sf], r] += (J/2.0)
    return H, states

def spins_matrix(states, N):
    """
    V[r, i] = ±1 
    r: index of state vectors
    i: site index
    """
    V = np.empty((len(states), N), int)
    for r, s in enumerate(states):
        V[r, :] = [1 if ((s >> (N-1-i)) & 1) else -1 for i in range(N)]
    return V