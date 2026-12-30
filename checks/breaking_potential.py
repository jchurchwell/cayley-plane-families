"""Section 17 and Appendix H: the potential V_H, its stationary points on the four splits, the 306x306 Hessians, the
unbroken generators and the gauge-action Gram matrix. FP64 for spectra, exact rationals for the slice."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import itertools, os, csv
from fractions import Fraction as Fr
import numpy as np, sympy as sp
np.set_printoptions(linewidth=150, precision=6, suppress=True)
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
rng = np.random.default_rng(20261228)
N = 10
five = list(itertools.combinations(range(N), 5)); i5 = {c: k for k, c in enumerate(five)}
four = list(itertools.combinations(range(N), 4)); i4 = {c: k for k, c in enumerate(four)}

def sgn(p):
    p = list(p); s = 1
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if p[i] > p[j]: s = -s
    return s

# contraction operators iota_a : L5 -> L4 (real 210 x 252)
iota = np.zeros((N, len(four), len(five)))
for c, k in i5.items():
    for pos, a in enumerate(c):
        iota[a, i4[c[:pos] + c[pos + 1:]], k] = (-1) ** pos
# wedge operators e_a^ : L4 -> L5 are the transposes; the derivation of a matrix H on L5 is sum H_ab e_a ^ iota_b
import scipy.sparse as ss
J = ss.csr_matrix(iota.reshape(N * len(four), len(five))); JT = J.T.tocsr()
def con(Om): return (J @ Om).reshape(N, len(four))               # contraction matrix M_{a,I}
def der(X, Om): return JT @ (X @ con(Om)).ravel()                # X^[5] Om
# Hodge star on L5
star = np.zeros((252, 252))
for c, k in i5.items():
    r = tuple(x for x in range(N) if x not in c)
    star[i5[r], k] = sgn(c + r)
print('star^2 = -1:', np.allclose(star @ star, -np.eye(252)))
w, U = np.linalg.eigh(1j * star)
P = U[:, w > 0]                       # one chirality: i*star = +1  -> star = -i
print('dimension of one chirality (complex):', P.shape[1])

def volume_form(P):
    # complex volume form dz1..dz5, dz = (e_{2k} +- i e_{2k+1})/sqrt2, take the sign that lies in P
    for s in itertools.product([1, -1], repeat=1):
        v = np.zeros(252, complex)
        for bits in itertools.product([0, 1], repeat=5):
            idx = tuple(2 * k + b for k, b in enumerate(bits))
            v[i5[idx]] += np.prod([(1j * s[0]) ** b for b in bits]) / np.sqrt(2) ** 5
        if np.linalg.norm(P @ (P.conj().T @ v) - v) < 1e-10: return v, s[0]
    raise SystemExit('no chirality match')
vol, orient = volume_form(P)
print('volume form norm', np.linalg.norm(vol), 'orientation sign', orient)

# coordinates: 54 orthonormal symmetric traceless in the trace norm tr H^2/2 -> |coords|^2 = tr(H^2) (kinetic -|DH|^2/2)
bas = []
for a in range(N):
    for b in range(a + 1, N):
        m = np.zeros((N, N)); m[a, b] = m[b, a] = 1 / np.sqrt(2); bas.append(m)
for k in range(1, N):
    d = np.zeros(N); d[:k] = 1; d[k] = -k; bas.append(np.diag(d / np.linalg.norm(d)))
B = np.array(bas); assert len(B) == 54
def unpack(q):
    H = np.tensordot(q[:54], B, 1); z = q[54:180] + 1j * q[180:306]
    return H, P @ z
def pack(H, Om):
    z = P.conj().T @ Om
    return np.concatenate([np.einsum('kab,ab->k', B, H), z.real, z.imag])
def V_terms(q, c4=0.5):
    H, Om = unpack(q)
    M = con(Om); R = M @ M.conj().T
    n = np.vdot(Om, Om).real; t = np.trace(H @ H) / 2
    HO = der(H, Om)
    return (4 * (n - 1) ** 2, 4 * (5 * n * n - np.trace(R @ R).real), 64 * np.vdot(HO, HO).real,
            (t - 1) ** 2, c4 * np.trace(np.linalg.matrix_power(H, 4)), -7 / 37)
def V(q, c4=0.5): return sum(V_terms(q, c4))
def grad(q, c4=0.5):
    H, Om = unpack(q)
    M = con(Om); R = M @ M.conj().T
    n = np.vdot(Om, Om).real; t = np.trace(H @ H) / 2
    HO = der(H, Om); HHO = der(H, HO)
    # d tr R^2 = 4 Re <dM, R M>
    RM = R @ M
    gO = 8 * (n - 1) * 2 * Om + 40 * n * 2 * Om - 16 * (JT @ RM.ravel()) + 128 * HHO
    # derivative with respect to H of 64 |H5 Om|^2 : 128 Re <E_ab Om, HO>
    GH = 128 * (con(HO).conj() @ M.T).real
    GH = (GH + GH.T) / 2
    GH = GH + 2 * (t - 1) * H + 4 * c4 * np.linalg.matrix_power(H, 3)
    z = P.conj().T @ gO
    return np.concatenate([np.einsum('kab,ab->k', B, GH), z.real, z.imag])
# gradient test
q0 = rng.normal(size=306) * 0.1; d0 = rng.normal(size=306); e = 1e-5
print('gradient test  %.9f  %.9f' % ((V(q0 + e * d0) - V(q0 - e * d0)) / (2 * e), grad(q0) @ d0))

def hess(q, c4=0.5):
    h = 0.05; n = len(q); HH = np.zeros((n, n))
    for k in range(n):                      # gradient is cubic: the five-point formula is exact up to rounding
        v = np.zeros(n); v[k] = h
        HH[k] = (8 * (grad(q + v, c4) - grad(q - v, c4)) - (grad(q + 2 * v, c4) - grad(q - 2 * v, c4))) / (12 * h)
    return (HH + HH.T) / 2
def gauge(q):
    H, Om = unpack(q); T = []
    for a in range(N):
        for b in range(a + 1, N):
            X = np.zeros((N, N)); X[a, b] = 1; X[b, a] = -1
            T.append(pack(X @ H - H @ X, der(X, Om)))
    return np.array(T)
def group(ev, tol=1e-6):
    out = []
    for x in np.sort(ev):
        if out and abs(x - out[-1][0]) < tol: out[-1][1] += 1
        else: out.append([x, 1])
    return [(round(float(a), 6), m) for a, m in out]

splits = {'4+1': (1, 1, 1, 1, -4), '3+1+1': (0, 0, 0, 1, -1), '2+2+1': (1, 1, -1, -1, 0), '3+2': (2, 2, 2, -3, -3)}
rows = []; allspec = []
for name, x in splits.items():
    s2 = sum(v * v for v in x); s4 = sum(v ** 4 for v in x); c = Fr(s4, s2 * s2)
    t = 1 / (1 + c); E = c / (1 + c) - Fr(7, 37)
    h = np.array(x, float) * np.sqrt(float(t) / s2)
    H = np.diag(np.repeat(h, 2)); q = pack(H, vol)
    g = np.linalg.norm(grad(q)); Hs = hess(q); ev = np.linalg.eigvalsh(Hs)
    G = gauge(q); gr = np.linalg.eigvalsh(G @ G.T); unb = int((gr < 1e-9).sum())
    ine = (int((ev < -1e-6).sum()), int((abs(ev) <= 1e-6).sum()), int((ev > 1e-6).sum()))
    kern = np.linalg.norm(Hs @ G.T)
    print(f'\n{name}: ratio {c}  t {t}  energy {E} = {float(E):.6f}  V(numeric) {V(q):.6f}  |grad| {g:.1e}')
    print('  terms', ['%.6f' % v for v in V_terms(q)])
    print('  unbroken', unb, ' inertia (neg,zero,pos)', ine, ' Hessian on gauge directions', '%.1e' % kern, ' gap next to zero: largest neg %.6f smallest pos %.6f' % (ev[ev < -1e-6].max() if ine[0] else 0, ev[ev > 1e-6].min()))
    print('  Hessian spectrum (kinetic metric):', group(ev))
    print('  gauge Gram (generators X_ab = E_ab - E_ba, a<b):', group(gr))
    rows.append([name, '(' + ', '.join(map(str, x)) + ')', str(c), str(t), str(E), '%.6f' % float(E), unb, *ine, '%.6f' % ev[0], '%.6f' % ev[ev > 1e-6].min()])
    for a, m in group(ev): allspec.append([name, a, m])
    if name == '3+2':
        # structure of the stabilizer: Killing form
        wv, UU = np.linalg.eigh(G @ G.T); K0 = UU[:, wv < 1e-9]
        pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
        S = []
        for k in range(K0.shape[1]):
            X = np.zeros((N, N))
            for co, (a, b) in zip(K0[:, k], pairs): X[a, b] += co; X[b, a] -= co
            S.append(X)
        S = np.array(S); nrm = [np.sum(s * s) for s in S]
        ad = np.zeros((12, 12, 12))
        for a in range(12):
            for b in range(12):
                C = S[a] @ S[b] - S[b] @ S[a]
                ad[a][:, b] = [np.sum(C * S[k]) / nrm[k] for k in range(12)]
                assert np.linalg.norm(C - np.tensordot(ad[a][:, b], S, 1)) < 1e-9
        kf = np.einsum('aij,bji->ab', ad, ad)
        print('  stabilizer closes; Killing form eigenvalues', group(np.linalg.eigvalsh(kf)))
        # centralizer of the stabilizer in so(10)
        rowsC = []
        for s in S:
            blk = []
            for (a, b) in pairs:
                X = np.zeros((N, N)); X[a, b] = 1; X[b, a] = -1
                blk.append((s @ X - X @ s).ravel())
            rowsC.append(np.array(blk).T)
        sv = np.linalg.svd(np.vstack(rowsC), compute_uv=False)
        print('  dimension of the centralizer of the 12 generators in so(10):', int((sv < 1e-9).sum()))
with open(os.path.join(D, 'splits_all_four.csv'), 'w', newline='') as f:
    cw = csv.writer(f); cw.writerow(['split', 'eigenvalue_ratio', 'quartic_ratio', 't_at_stationary_point', 'energy_exact', 'energy', 'surviving_generators', 'negative', 'zero', 'positive', 'lowest_eigenvalue', 'smallest_positive_eigenvalue']); cw.writerows(rows)
with open(os.path.join(D, 'hessian_spectrum.csv'), 'w', newline='') as f:
    cw = csv.writer(f); cw.writerow(['split', 'hessian_eigenvalue', 'multiplicity']); cw.writerows(allspec)

# potential along the slice for each ratio, and with the reversed sign
with open(os.path.join(D, 'energy_along_each_split.csv'), 'w', newline='') as f:
    cw = csv.writer(f); cw.writerow(['t', 'V_split_3_2', 'V_split_2_2_1', 'V_split_3_1_1', 'V_split_4_1'])
    for k in range(0, 161):
        t = k / 100
        cw.writerow([t] + ['%.6f' % ((t - 1) ** 2 + c * t * t - 7 / 37) for c in (7 / 30, 1 / 4, 1 / 2, 13 / 20)])
print('\nreversed sign, coefficient -1/2 of the sum of x^4 (that is -1/4 tr_R H^4):')
for name, c in (('3+2', Fr(7, 30)), ('2+2+1', Fr(1, 4)), ('3+1+1', Fr(1, 2)), ('4+1', Fr(13, 20))):
    a = 1 - c / 2; print('  ', name, 'min over t of (t-1)^2 - c t^2/2 =', 1 - 1 / a, '=', float(1 - 1 / a))
