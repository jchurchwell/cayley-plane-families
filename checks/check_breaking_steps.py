"""Appendix H: the steps of the proof on random fields, a random global search, Table 24 (first of the two normalizations
printed) and the additional 126 component (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    src = open('breaking_potential.py', encoding='utf8').read().split("splits = {")[0]
    exec(src)
from scipy.optimize import minimize
rng = np.random.default_rng(7)
viol = dict(rho_max=-9, rho_min=9, trrho=0, ReRho=0, comm=0, normMp=0, HJ_upper=-9, HJ_lower=1e9, Kstep=1e9, quartic=1e9)
for k in range(400):
    Om = P @ (rng.normal(size=126) + 1j * rng.normal(size=126))
    if k % 2:                                   # near a volume form, where step B is used
        Om = vol + rng.uniform(0, 0.25) * Om / np.linalg.norm(Om)
    A = rng.normal(size=(N, N)); H = (A + A.T) / 2; H -= np.trace(H) / N * np.eye(N); H *= rng.uniform(0.2, 1.6) / (np.trace(H @ H) / 2) ** .5
    M = con(Om); R = M @ M.conj().T; n = np.vdot(Om, Om).real; rho = R / n
    ev = np.linalg.eigvalsh(rho)
    viol['rho_max'] = max(viol['rho_max'], ev[-1]); viol['rho_min'] = min(viol['rho_min'], ev[0])
    viol['trrho'] = max(viol['trrho'], abs(np.trace(rho) - 5)); viol['ReRho'] = max(viol['ReRho'], abs(rho.real - np.eye(N) / 2).max())
    Jm = 2 * rho.imag; sk = np.sort(abs(np.linalg.eigvals(Jm).imag))[::2]
    HO = der(H, Om); Mp = con(HO); C = H @ R - R @ H
    viol['comm'] = max(viol['comm'], abs(C - (Mp @ M.conj().T - M @ Mp.conj().T)).max())
    viol['normMp'] = max(viol['normMp'], abs(np.sum(abs(Mp) ** 2) - 5 * np.sum(abs(HO) ** 2)))
    HJ = np.sum((H @ Jm - Jm @ H) ** 2)
    viol['HJ_upper'] = max(viol['HJ_upper'], HJ / (80 * np.sum(abs(HO) ** 2) / n))
    if sk[0] > 1e-3:
        w2, U2 = np.linalg.eigh(-Jm @ Jm); J0 = Jm @ (U2 @ np.diag(w2 ** -0.5) @ U2.T)
        L = (H - J0 @ H @ J0) / 2; K = H - L; K0 = np.trace(K @ K) / 2
        viol['HJ_lower'] = min(viol['HJ_lower'], HJ / (8 * sk[0] ** 2 * K0))
        t, tL = np.trace(H @ H) / 2, np.trace(L @ L) / 2
        viol['Kstep'] = min(viol['Kstep'], 2 * K0 - ((tL - 1) ** 2 - (t - 1) ** 2))
        viol['quartic'] = min(viol['quartic'], np.trace(H @ H @ H @ H) - np.trace(L @ L @ L @ L))
print('occupation eigenvalues of rho in [%.6f, %.6f]; |tr rho - 5| %.1e; |Re rho - I/2| %.1e' % (viol['rho_min'], viol['rho_max'], viol['trrho'], viol['ReRho']))
print('[H,R] = M\'M+ - MM\'+ : %.1e ; |M\'|^2 = 5|H5 Om|^2 : %.1e' % (viol['comm'], viol['normMp']))
print('|[H,J]|^2 / (80|H5 Om|^2/n) largest = %.4f (must be <= 1)' % viol['HJ_upper'])
print('|[H,J]|^2 / (8 s_min^2 |K|^2) smallest = %.4f (must be >= 1)' % viol['HJ_lower'])
print('2|K|^2 - [(tL-1)^2-(t-1)^2] smallest = %.4f (>= 0);  tr H^4 - tr L^4 smallest = %.4f (>= 0)' % (viol['Kstep'], viol['quartic']))
print('constants: n bound from 4(n-1)^2 <= 7/37: n >= %.4f (> 3/4);  5 - tr rho^2 <= %.4f (< 1/8); mixed term coefficient 64/80*8*(3/4)*(3/4) = %.2f (> 2)' % (1 - (7 / 148) ** .5, 7 / 37 / 4 / (1 - (7 / 148) ** .5) ** 2, 64 / 80 * 8 * 9 / 16))

print('\nrandom global search (24 starts, L-BFGS): final energy and eigenvalues of H, generators left')
res = []
for k in range(24):
    q0 = rng.normal(size=306) * 0.12
    r = minimize(V, q0, jac=grad, method='L-BFGS-B', options=dict(maxiter=4000, maxfun=6000, ftol=1e-15, gtol=1e-9))
    H, Om = unpack(r.x); G = gauge(r.x); u = int((np.linalg.eigvalsh(G @ G.T) < 1e-5).sum())
    res.append((round(r.fun, 8), u, tuple(np.round(np.linalg.eigvalsh(H)[::2] * 37 ** .5, 2))))
for x in sorted(set(res)): print('  ', x, 'times', res.count(x))

print('\nTable 24 in the coordinates |H|^2 = tr H^2/2, |Omega|^2, generators E_ab - E_ba')
for name, x in (('3+2', (2, 2, 2, -3, -3)), ('4+1', (1, 1, 1, 1, -4))):
    s2 = sum(v * v for v in x); s4 = sum(v ** 4 for v in x); t = 1 / (1 + s4 / s2 ** 2)
    q = pack(np.diag(np.repeat(np.array(x, float) * (t / s2) ** .5, 2)), vol); G = gauge(q)
    G2 = G.copy(); G2[:, :54] /= 2 ** .5
    def grp(ev):
        o = {}
        for v in ev: o[round(abs(v), 6)] = o.get(round(abs(v), 6), 0) + 1
        return o
    print('  ', name, 'half trace:', grp(np.linalg.eigvalsh(G2 @ G2.T)), ' full trace:', grp(np.linalg.eigvalsh(G @ G.T)))

# an additional 126 component at the vacuum of the first: second variation of V_H for concatenated components
h = np.array([2, 2, 2, -3, -3]) / 37 ** .5; H = np.diag(np.repeat(h, 2)); q = pack(H, vol)
M0 = con(vol); R0 = M0 @ M0.conj().T
def quad(z):                                    # coefficient of e^2 in V for (Omega_1, Omega_2) = (vol, e*w)
    w = P @ z; M = con(w); R1 = M @ M.conj().T; HO = der(H, w); m = np.vdot(w, w).real
    # n = 1 + e^2 m, R = R0 + e^2 R1
    return 4 * (10 * m - 2 * np.trace(R0 @ R1).real) + 64 * np.vdot(HO, HO).real
Q = np.zeros((126, 126), complex)
E = np.eye(126)
A5 = np.zeros((252, 126), complex)
for k in range(126): A5[:, k] = der(H, P[:, k])
RR = np.zeros((126, 126), complex)
MM = np.array([(R0 @ con(P[:, k])).ravel() for k in range(126)]); MC = np.array([con(P[:, k]).ravel() for k in range(126)])
Q = 40 * E - 8 * (MC.conj() @ MM.T) + 64 * A5.conj().T @ A5
ev = np.linalg.eigvalsh((Q + Q.conj().T) / 2)
print('\nsecond 126 component: complex eigenvalues of the form: zero', int((abs(ev) < 1e-9).sum()), 'positive', int((ev > 1e-9).sum()), '-> real', 2 * int((abs(ev) < 1e-9).sum()), 2 * int((ev > 1e-9).sum()), ' smallest positive %.4f' % ev[ev > 1e-9].min())
