"""The family matrix given by the invariant four-form (Section 29), and the size of the neutrino Dirac matrix.
python -B check_geometric_seed.py     a few seconds. Explicit 256 by 256 Clifford matrices. Needs numpy.
Inputs: arXiv:1612.04329, Table 3 (masses in GeV at 2e16 GeV)."""
import numpy as np
# tangent space of Sp(4)/Sp(2)xSp(2): 2 by 2 quaternion matrices x, with x -> Lx and x -> -xR
q = [np.eye(2, dtype=complex), np.diag([1j, -1j]), np.array([[0, 1], [-1, 0]], complex), np.array([[0, 1j], [1j, 0]])]
quat = lambda b: np.block([[sum(b[i][j][k]*q[k] for k in range(4)) for j in range(2)] for i in range(2)])
def unit(*entries):
    b = np.zeros((2, 2, 4))
    for i, j, k, v in entries: b[i, j, k] = v
    return quat(b)
basis = [unit((i, j, k, 1)) for i in range(2) for j in range(2) for k in range(4)]
h = 2**-.5
gens = [unit((i, i, k, 1)) for k in (1, 2, 3) for i in range(2)] + [unit((0, 1, k, h), (1, 0, k, h)) for k in (1, 2, 3)] + [unit((0, 1, 0, h), (1, 0, 0, -h))]
pauli = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]
def gamma(n, m):
    M = np.eye(1)
    for t in range(8): M = np.kron(M, pauli[2] if t < n else pauli[m] if t == n else np.eye(2))
    return M
g = [gamma(n, m) for n in range(8) for m in (0, 1)]
def casimir(left):
    C = 0
    for G in gens:
        act = np.array([[np.trace(a.conj().T@(G@b if left else -b@G)).real/2 for b in basis] for a in basis])
        S = sum(act[i, j]*g[i]@g[j] for i in range(16) for j in range(16) if act[i, j])/4; C = C - S@S
    return C
D = casimir(True) - casimir(False)
v, n = np.unique(np.round(np.linalg.eigvalsh(D), 6), return_counts=True)
print('eigenvalues of the four-form on the 256 spinor components:', ', '.join(f'{a:g} ({b} times)' for a, b in zip(v, n)))
assert list(v) == [-20, -10, -4, 4, 10, 20] and list(n) == [14, 64, 50, 50, 64, 14]
print('mass ratios in one sector for this matrix: first to second 2.5, second to third 2, first to third 5')
m = [('up quarks', (74.51, .238, .000442)), ('down quarks', (.994, .02158, .00114)), ('charged leptons', (1.68923, .0993658, .000470692))]
r = {s: min(a/b, b/c) for s, (a, b, c) in m}
print('smallest mass ratio in the data:', ', '.join(f'{s} {x:.1f}' for s, x in r.items())); assert min(r.values()) > 5
# N = conj(3D+E) - 3U: Weyl's inequality for singular values, at the least favourable ends of the published errors
lo = 3*(74.51 - .65) - 3*(.994 + .009) - (1.68923 + .00168); hi = 3*(.238 + .007) + 3*(.994 + .009) + (1.68923 + .00168)
print(f'neutrino Dirac matrix: largest singular value at least {lo:.2f} GeV, the other two at most {hi:.2f} GeV')
