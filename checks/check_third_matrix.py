"""Three family matrices from one real matrix (Section 29): an exact fit of 13 values by 16 numbers, and how freely the values can move.
python -B check_third_matrix.py      a few seconds. Newton steps with 80 digits from a rounded point. Needs mpmath and numpy.
Inputs: arXiv:1612.04329, Table 3 (masses in GeV at 2e16 GeV)."""
import mpmath as mp, numpy as np
mp.mp.dps = 80
T = [mp.mpf(s) for s in '74.51 .238 .000442 .994 .02158 .00114 1.68923 .0993658 .000470692 .2254 .04856 .0042 1.207'.split()]
nm = 't c u b s d tau mu e Vus Vcb Vub delta'.split()
# p y r s a | Re z, Im z of T, d, u | w_T, Re w_d, Im w_d, Re w_u, Im w_u
x0 = [mp.mpf(s) for s in '.000053087307 .0074599854 -.087461396 -.011121439 -.30956115 .83233557 .58355139 -.35548026 1.45490547 -.01716208 .05158056 .56640234 .20807539 .15885345 34.87987990 65.44318551'.split()]
def mats(x):
    p, y, r, s, a = x[:5]; z = [mp.mpc(x[5+2*i], x[6+2*i]) for i in range(3)]; w = [mp.mpc(x[11]), mp.mpc(x[12], x[13]), mp.mpc(x[14], x[15])]
    A = mp.matrix([[1, 0, 1], [0, p, y], [r, s, a]]); S = mp.diag([1, 1, -1]); I3 = mp.eye(3)
    def Q(w, z):                                   # X A X with X = xi 1 + eta S
        X = (1 + z)/2*I3 + (1 - z)/2*S; return w*(X*A*X)
    t, d, u = [Q(w[i], z[i]) for i in range(3)]; return t.apply(mp.conj) + u, t + d, t - 3*d
def obs(x):
    L = []; o = []
    for M in mats(x):
        E, V = mp.eighe(M*M.H); o += [mp.sqrt(E[2]), mp.sqrt(E[1]), mp.sqrt(E[0])]; L.append(V)      # ascending columns u c t / d s b
    V = L[0].H*L[1]; q = -V[0, 0]*mp.conj(V[0, 2])*mp.conj(V[1, 0])*V[1, 2]
    dl = mp.arg(q - abs(V[0, 0]*V[1, 2]*V[0, 2])**2/(1 - abs(V[0, 2])**2)); return o + [abs(V[0, 1]), abs(V[1, 2]), abs(V[0, 2]), dl]
rel = lambda x: mp.matrix([(a - b)/b for a, b in zip(obs(x), T)])
def jac(x):
    h = mp.mpf(10)**-30; J = mp.matrix(13, 16)
    for i in range(16):
        d = h*(abs(x[i]) or 1); a = list(x); b = list(x); a[i] += d; b[i] -= d; J[:, i] = (rel(a) - rel(b))/(2*d)*x[i]     # d ln(value) per d ln(number)
    return J
x = list(x0); print('start: largest relative error', mp.nstr(max(abs(v) for v in rel(x)), 5))
for k in range(7):
    J = jac(x); r = rel(x); G = J*J.T; dx = J.T*mp.lu_solve(G, r)                       # shortest correction, all 16 numbers move
    x = [a*(1 - d) for a, d in zip(x, dx)]; print('step', k + 1, mp.nstr(max(abs(v) for v in rel(x)), 5))
J = np.array(jac(x).tolist(), float); s = np.linalg.svd(J, compute_uv=False)
print('rank test, singular values of d ln(13 values)/d ln(16 numbers):', np.round(s, 4)); print('tangent directions that change nothing:', 16 - (s > 1e-9).sum())
print('strongest dependence of each value on one number:', {n: round(float(abs(J[i]).max()), 1) for i, n in enumerate(nm)})
print('error of 1 percent in the 16 numbers, typical error of the values (percent):', {n: round(float(np.sqrt((J[i]**2).sum())), 1) for i, n in enumerate(nm)})
