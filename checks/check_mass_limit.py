"""Mass relations of one 10 with equal up and down values and one 126: U = r A + x B, D = A + y B, E = A - 3 y B, |r| = 1.
python -B check_mass_limit.py          the upper limit on the muon mass, and the largest value that two free matrices reach
python -B check_mass_limit.py fit [s]  local fits, seed s: one wave in each particle channel, and two waves with the star rule
Needs numpy and scipy. Inputs: arXiv:1612.04329 Table 3, arXiv:2604.04021 Table 3, arXiv:1306.6879 Table 1. Double precision."""
import sys, time
import numpy as np
from scipy.optimize import minimize, least_squares
from scipy.integrate import solve_ivp
fit = "fit" in sys.argv
rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 39)
def haar(n=3):
    q, r = np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))
    return q*(np.diag(r)/abs(np.diag(r)))
sv = lambda m: np.linalg.svd(m, compute_uv=False)
def bound(t, c, b, s, tau, x2, R=1):
    p = np.sqrt(s*s + (b*b - s*s)*x2); z = (b + tau)/(t - R*b); return p + z*(c + R*p)
# 1 the inequality, against random matrices with hierarchies like the real ones
worst = 0; used = 0
for _ in range(0 if fit else 20000):
    B = haar()@np.diag(10.0**-np.array([0, rng.uniform(0, 3), rng.uniform(1, 5)]))@haar()
    A = haar()@np.diag(10.0**-np.array([0, rng.uniform(0, 3), rng.uniform(1, 5)]))@haar()*10**rng.uniform(-2, 1)
    r = np.exp(2j*np.pi*rng.random()); x = 10**rng.uniform(0, 2)*np.exp(2j*np.pi*rng.random()); y = 10**rng.uniform(-2, 1)*np.exp(2j*np.pi*rng.random())
    U, D, E = r*A + x*B, A + y*B, A - 3*y*B
    LU, su, _ = np.linalg.svd(U); LD, sd, _ = np.linalg.svd(D); se = sv(E)
    if su[0] <= sd[0]: continue
    x2 = abs(LU[:, 1].conj()@LD[:, 0])**2 + abs(LU[:, 2].conj()@LD[:, 0])**2
    worst = max(worst, se[1]/bound(su[0], su[1], sd[0], sd[1], se[0], x2)); used += 1
if not fit: print(f"1 inequality: {used} hierarchical cases, largest mu/bound {worst:.6f}")
# 2 the numbers
M = dict(t=74.51, c=.238, b=.994, s=.02158, tau=1.68923); mu = .0993658; Vcb, Vub = .04856, .0042
if not fit: print("2 ceiling", 1e3*bound(**M, x2=Vcb**2 + Vub**2), "MeV; needed", 1e3*mu)
# 3 the TRUE largest muon mass: U, D with the given masses and mixing, any right rotation, E = D + z(U - rD), sigma1(E) = tau
def ckm(a, b, c, d):
    s12, s23, s13 = np.sin([a, b, c]); c12, c23, c13 = np.cos([a, b, c]); e = np.exp(1j*d)
    return np.array([[c12*c13, s12*c13, s13/e], [-s12*c23 - c12*s23*s13*e, c12*c23 - s12*s23*s13*e, s23*c13],
                     [s12*s23 - c12*c23*s13*e, -c12*s23 - s12*c23*s13*e, c23*c13]])
def unitary(p):
    H = np.zeros((3, 3), complex); H[0, 0], H[1, 1], H[2, 2] = p[:3]
    for (i, j), a, b in zip(((0, 1), (0, 2), (1, 2)), p[3:6], p[6:9]): H[i, j] = a + 1j*b; H[j, i] = a - 1j*b
    w, v = np.linalg.eigh(H); return (v*np.exp(1j*w))@v.conj().T
def truemax(yu, yd, tau, V, starts=30):
    U = np.diag(yu).astype(complex); best = 0
    def E(p): D = V@np.diag(yd)@unitary(p[:9]); return D + (p[9] + 1j*p[10])*(U - np.exp(1j*p[11])*D)
    for k in range(starts):
        p0 = np.r_[rng.uniform(-3, 3, 9), rng.normal(size=2)*(yd[2] + tau)/yu[2], rng.uniform(-3, 3)]
        o = minimize(lambda p: -sv(E(p))[1]/tau*10, p0, constraints={'type': 'eq', 'fun': lambda p: sv(E(p))[0]/tau - 1}, method='SLSQP', options=dict(maxiter=400, ftol=1e-12))
        if abs(sv(E(o.x))[0]/tau - 1) < 1e-6: best = max(best, sv(E(o.x))[1])
    return best
V = ckm(.2274, np.arcsin(Vcb), np.arcsin(Vub), 1.2)
got = 0 if fit else truemax([.00045, .238, 74.51], [.00114, .02158, .994], 1.68923, V)
if not fit: print(f"3 largest muon mass that two free matrices really reach at 2e16 GeV: {1e3*got:.2f} MeV")
# 4 running, own integrator, and where the true maximum falls below the muon
g0 = np.array([.461425, .65184, 1.2143]); bb = np.array([41/10, -19/6, -7]); k = 16*np.pi**2
def rhs(t, y):
    g, Y = y[:3].real, y[3:].reshape(3, 3, 3); Hu, Hd, He = [m@m.conj().T for m in Y]; T = np.trace(3*Hu + 3*Hd + He).real; a, w, s = g**2
    I = np.eye(3)
    return np.r_[bb*g**3/k, np.array([(1.5*(Hu - Hd) + (T - 17*a/20 - 9*w/4 - 8*s)*I)@Y[0], (1.5*(Hd - Hu) + (T - a/4 - 9*w/4 - 8*s)*I)@Y[1], (1.5*He + (T - 9*(a + w)/4)*I)@Y[2]]).ravel()/k]
V0 = ckm(.2270, .04194, .00370, 1.139)
y0 = np.r_[g0, np.array([np.diag([7.09e-6, 3.55e-3, .968]), V0@np.diag([1.55e-5, 3.10e-4, .0163]), np.diag([2.77705e-6, 5.85026e-4, .009937])]).ravel()].astype(complex)
sol = solve_ivp(rhs, (0, np.log(2e16/91.1876)), y0, rtol=1e-10, atol=1e-14, dense_output=True)
def at(mu):
    Y = sol.sol(np.log(mu/91.1876))[3:].reshape(3, 3, 3); L = []; s = []
    for m in Y: l, x, _ = np.linalg.svd(m); L.append(l[:, ::-1]); s.append(x[::-1])
    return s, L[0].conj().T@L[1]
if fit:
    def obs(U, D, E):
        out = []; L = []
        for m in (U, D, E): l, s, _ = np.linalg.svd(m); L.append(l[:, ::-1]); out += list(np.log(s[::-1] + 1e-300))
        V = L[0].conj().T@L[1]
        return np.r_[out, np.log(abs(V[0, 1])), np.log(abs(V[1, 2])), np.log(abs(V[0, 2]))], np.angle(-V[0, 0]*V[0, 2].conj()*V[1, 0].conj()*V[1, 2])
    def aim(mu):
        s, V = at(mu); return np.r_[np.log(np.concatenate(s)), np.log(abs(V[0, 1])), np.log(abs(V[1, 2])), np.log(abs(V[0, 2]))], np.angle(-V[0, 0]*V[0, 2].conj()*V[1, 0].conj()*V[1, 2])
    def diff(o, a): return np.r_[o[0] - a[0], np.angle(np.exp(1j*(o[1] - a[1])))]
    def parts(p, o):
        e = np.zeros((3, 3)); d = np.zeros((3, 3)); i, j = [k for k in range(3) if k != o]
        e[np.ix_([i, j], [i, j])] = p[:4].reshape(2, 2); e[o, o] = p[4]; d[o, [i, j]] = p[5:7]; d[[i, j], o] = p[7:9]; return e, d
    def mats(p, o): e, d = parts(p, o); c = p[9:21].reshape(6, 2)@[1, 1j]; return c[0]*e + c[1]*d, c[2]*e + c[3]*d, c[4]*e + c[5]*d
    a = aim(2e16); size = np.sqrt([1e-5, 1e-3, 1.])
    def single(p, o):
        A = (p[:9] + 1j*p[9:18]).reshape(3, 3); B = (p[18:27] + 1j*p[27:36]).reshape(3, 3); x = p[36] + 1j*p[37]; y = p[38] + 1j*p[39]
        return A*np.exp(1j*p[40]) + x*B, A + y*B, A - 3*y*B
    def start_single(o): m = rng.normal(size=(4, 3, 3))*np.outer(size, size); return np.r_[.006*m[0].ravel(), .006*m[1].ravel(), m[2].ravel(), m[3].ravel(), .4, 0, rng.normal(size=2)*.005, rng.uniform(-3, 3)]
    def start_star(o):
        m = rng.normal(size=(3, 3))*np.outer(size, size); i, j = [k for k in range(3) if k != o]
        return np.r_[m[np.ix_([i, j], [i, j])].ravel(), m[o, o], m[o, [i, j]], m[[i, j], o], rng.normal(size=12)*np.repeat([.4, .4, .006, .006, .01, .01], 2)]
    for name, f, start in (('one wave in each channel, free matrices', single, start_single), ('two waves, star rule', mats, start_star)):
        t0 = time.time(); best = (9e9,); n = 0
        while time.time() - t0 < 25:
            o = n % 3; p0 = start(o); q = least_squares(lambda p: diff(obs(*f(p, o)), a), p0, x_scale=abs(p0) + 1e-9, max_nfev=400); n += 1
            if q.cost < best[0]: best = (q.cost, q.x, o)
        d = diff(obs(*f(best[1], best[2])), a); print(f"{name}: {n} starts, best residual norm {np.linalg.norm(d):.4f}, largest single {abs(d).max():.4f}")
        print("  found / measured, u c t d s b e mu tau Vus Vcb Vub:", np.exp(d[:12]).round(3), " angle", d[12].round(3))
    sys.exit()
print("4 scale GeV, needed / ceiling, needed / true maximum")
for m in (91.1876, 1e3, 1e4, 1e5, 5.69e5, 1e7, 1e10, 2e16):
    s, V = at(m); x2 = abs(V[0, 2])**2 + abs(V[1, 2])**2
    print(f"  {m:9.3g}  {s[2][1]/bound(s[0][2], s[0][1], s[1][2], s[1][1], s[2][2], x2):.4f}  {s[2][1]/truemax(s[0], s[1], s[2][2], V, 12):.4f}")
# 5 profiles and eigenvalues from representation theory: Sp(4), rho = (4,3,2,1), Ric = 36 -> eigenvalue 72 C / 20
rho = np.array([4, 3, 2, 1]); cas = lambda l: 72*np.dot(l, np.array(l) + 2*rho)/20
print("5 eigenvalues of (1,1,0,0) and (3,3,0,0):", cas([1, 1, 0, 0]), cas([3, 3, 0, 0]))
q, w = np.polynomial.legendre.leggauss(40); w = w*35/32*(1 - q*q)**3; f = 3*q; g = np.sqrt(4719)/4*(q**3 - 3*q/11)
print("  norms and overlap", w@f**2, w@g**2, w@(f*g))
# 6 CP invariant
A = np.array([[1, 1, 0], [0, 2, 1], [0, 0, 4.]]); S = np.diag([1, -1, 1.]); B = S@A@S; H = lambda m: m@m.conj().T; C = H(A + 2*B)@H(A + 1j*B); C = C - C.conj().T
print("6 Im Tr [Hu,Hd]^3 =", np.trace(C@C@C).imag)
