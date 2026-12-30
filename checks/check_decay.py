"""Section 29: does one of the two vacua live longer?  python -B check_decay.py
Determinant law, uniform size x (inverse square) and amplitude a of the vacuum field, four-dimensional gravity. FP64, scipy.
C: Cayley plane, H: Grassmannian, both with their quartic potential; M: Cayley plane with the amplitude potential of H.
Prints the lowest pass out of the vacuum and the tunnelling exponent in units of (Planck mass times hidden length)^2."""
import warnings
import numpy as np
from scipy.integrate import solve_bvp
from scipy.optimize import minimize_scalar
warnings.filterwarnings('ignore', category=RuntimeWarning)
T = 504 * (13 / 14)**8
r2 = dict(C=1 / 3, H=5 / 18, M=1 / 3)
def pot(m, K, a):       # potential on b = 0 and its derivative
    v = K / 2 * (a * a - 1)**2 - 288 * (a * a - 1); d = 2 * K * a * (a * a - 1) - 576 * a
    if m == 'C': v = v + K / 18 * (a - 1)**3 * (3 * a + 1); d = d + K / 18 * (3 * (a - 1)**2 * (3 * a + 1) + 3 * (a - 1)**3)
    return v, d
def parts(m, K, phi, a):
    x = np.exp(phi / 6); g = 13 + x * a * a; D = 504 * x**8 * (g / 14)**8
    v, dv = pot(m, K, a); br = -288 * x - 216 + v
    U = x**8 * br + D
    Dx = 8 * D / x + 8 * D * a * a / g; Da = 16 * D * x * a / g
    Ux = 8 * x**7 * br - 288 * x**8 + Dx; Ua = x**8 * dv + Da
    return x, D, Dx * x / 6, Da, U, Ux * x / 6, Ua, r2[m] / 13 / x**8
def rhs(m, K, R, y, grav):
    phi, a, w, p = y; x, D, Dp, Da, U, Up, Ua, f = parts(m, K, phi, a)
    I = np.sqrt(np.maximum(1 - p * p / (D * D * f), 1e-9)); S = 1 / I; ap = p / (D * f * I)
    E = w * w / 2 + D * (1 - I) - U; H = np.sqrt(np.maximum(1 + R * R * E / 3, 1e-6)) if grav else np.ones_like(R)
    fp = -8 / 6 * f
    return np.vstack([w / H, ap / H, (Up + Dp * (S - 1) + D * fp * ap**2 / (2 * S)) / H - 3 * w / R, (Ua + Da * (S - 1)) / H - 3 * p / R]), H, S, D, U
def slave(m, K, phi):
    return np.array([minimize_scalar(lambda A: parts(m, K, q, A)[4], bounds=(.7, 1.3), method='bounded', options=dict(xatol=1e-11)).x for q in np.atleast_1d(phi)])
def light(m, K):
    h = 1e-3; e = lambda q: float(parts(m, K, q, slave(m, K, q)[0])[4]); return np.sqrt((e(h) + e(-h)) / h / h)
def solve(m, K=None, phi0=None, guess=None, grav=True, Kg=1156., amp=.36, tol=1e-6):
    free = K is None; Kc = K or Kg; mass = light(m, Kc); L = 17 / mass; e0 = 2e-2
    if guess is None:
        R = np.unique(np.r_[np.linspace(e0, 30, 500), np.linspace(30, L, 300)])
        ph = (phi0 or amp) / np.cosh(R / 4); a = slave(m, Kc, ph)
        w = np.gradient(ph, R); f = parts(m, Kc, ph, a); p = f[1] * f[7] * np.gradient(a, R); y = np.vstack([ph, a, w, p])
    else: R, y = guess
    R0 = R[0]
    def fun(R, y, q=None): return rhs(m, q[0] if free else K, R, y, grav)[0]
    def bc(u, v, q=None):
        g = parts(m, q[0] if free else K, u[:1], u[1:2])          # regular centre: w = U_phi R/4, p = U_a R/4
        r = [u[2] - g[5][0] * R0 / 4, u[3] - g[6][0] * R0 / 4, v[0], v[1] - 1]
        return np.array(r + [u[0] - phi0]) if free else np.array(r)
    return solve_bvp(fun, bc, R, y, p=[Kg] if free else None, tol=tol, max_nodes=60000)
def action(m, K, s, grav=True):
    R = np.linspace(s.x[0], s.x[-1], 200001); y = s.sol(R); _, H, S, D, U = rhs(m, K, R, y, grav)
    q = (R**3 * (y[2]**2 / 2 + D * (S - 1) + U) - (3 * R * (H - 1)**2 if grav else 0)) / H
    return 2 * np.pi**2 * np.sum((q[1:] + q[:-1]) / 2) * (R[1] - R[0])
def lowest_pass(m, K):
    e = lambda q: float(parts(m, K, q, slave(m, K, q)[0])[4]); out = []
    for lo, hi in ((1e-3, 3.), (-7., -1e-3)):
        q = np.linspace(lo, hi, 300); v = [e(k) for k in q]; i = int(np.argmax(v))
        if 0 < i < 299:
            out.append(-minimize_scalar(lambda k: -e(k), bounds=(q[i - 1], q[i + 1]), method='bounded', options=dict(xatol=1e-10)).fun)
    return min(out)


if __name__ == '__main__':
    good = True
    for K in (1250., 1440.):
        v = {m: lowest_pass(m, K) for m in 'CHM'}; print(f'K = {K:.0f}: lowest pass', {m: round(float(k), 6) for m, k in v.items()})
        good &= (v['C'] < v['H']) == (K == 1250.) and abs(v['M'] - v['H']) < 1e-6
    start = solve('H', phi0=.36, Kg=1156., tol=1e-4); B = {}
    for m in 'CHM':
        s = solve(m, K=1156., guess=(start.x, start.y)); good &= s.status == 0 and s.y[0, 0] > .1
        B[m] = action(m, 1156., s); print(f'K = 1156 {m}: exponent {B[m]:.4f}, amplitude at the centre {s.y[1, 0]:.4f}')
    good &= abs(B['C'] / B['H'] - .9373) < 1e-3 and abs(B['M'] / B['H'] - 1.0035) < 1e-3
    print(f"ratio to H: C {B['C'] / B['H']:.4f}, M {B['M'] / B['H']:.4f}"); print('PASS' if good else 'FAIL')
    raise SystemExit(not good)
