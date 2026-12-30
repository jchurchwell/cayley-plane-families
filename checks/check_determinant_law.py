"""Appendix I.3.3 and Section 28: laws with a stable size and no scalar wave outside the metric light cone, with normal modes.
U = 504 (13/14)^8 sqrt(det(1 + B/13)) - 216 and U = 9 tr B + (3/10)((tr B)^2 - tr B^2), at B = 1 on X, Ric = 36 g, flat exterior.
Checks: (1) matching, (2) speeds from the action, also on unequal slopes, (3) equal speeds force the determinant, (4) the shared
constraints and the reserve 36/5 |h_0|^2, (5) thresholds, (6) curvature bounds from explicit matrices, (7) dominant energy condition
at random gradients, (8) equal eigenvalues, (9) a constant field lies lower."""
import numpy as np
import sympy as sp

R = sp.Rational
rng = np.random.default_rng(3)
u = sp.symbols('u', positive=True)
T = 504*R(13, 14)**8
FD, FS = 504*((13 + u)/14)**8 - 216, 288*u + 72*(u - 1)**2
# (1)
for F in (FD, FS):
    assert [sp.diff(F, u, n).subs(u, 1) for n in range(3)] == [288, 288, 144]


# (2) second differences of the action itself: 26 scalars, 20 dimensions, wave along the first hidden axis
def det_law(B): return float(T)*np.sqrt(np.linalg.det(np.eye(20) + B/13)) - 216
def sky_law(B): return 9*np.trace(B) + 0.3*(np.trace(B)**2 - np.trace(B@B))


eta = np.diag([-1.0] + [1.0]*19)
def speeds(U, s, h=2e-3):
    J0 = np.zeros((20, 26))
    for i, v in enumerate(s): J0[4 + i, i] = np.sqrt(v)
    def second(axis, pol):
        def f(t):
            J = J0.copy(); J[axis, pol] += t
            return U(eta@J@J.T)
        return (-f(2*h) + 16*f(h) - 30*f(0) + 16*f(-h) - f(-2*h))/(12*h*h)
    return [-second(4, p)/second(0, p) for p in (0, 1, 25)]          # longitudinal, transverse, normal


assert np.allclose(speeds(det_law, [1]*16), [13/14]*3, atol=1e-6)
assert np.allclose(speeds(sky_law, [1]*16), [1, 29/30, 30/31], atol=1e-6)
s = rng.uniform(0.2, 3, 16)
assert np.allclose(speeds(det_law, s), [1/(1 + s[0]/13)]*3, atol=1e-5)
# (3) p_i = p0/(1 + g s_i) and equal mixed derivatives: A_i d_i g + A_j d_j g = 0 for every pair, hence g is constant
S = sp.symbols('s1:4', positive=True)
g, P = sp.Function('g')(*S), sp.Function('P')(*S)
A = [1 + g*x for x in S]
rule = {sp.diff(P, S[i]): P*(g/2 + S[i]*sp.diff(g, S[i]))/A[i] for i in range(3)}
for i, j in ((0, 1), (0, 2), (1, 2)):
    left = (sp.diff(P/A[i], S[j]) - sp.diff(P/A[j], S[i])).subs(rule)
    assert sp.simplify(left - P*(S[j] - S[i])/(A[i]*A[j])**2*(A[i]*sp.diff(g, S[i]) + A[j]*sp.diff(g, S[j]))) == 0
# (4) scalar harmonic f with eigenvalue E: h = 2b f g - 2p Hess f, metric q = 2b f g + 2c Hess f, motion (c + p) grad f
E, b, p, c = sp.symbols('E b p c')
a = sp.solve([4*sp.Symbol('a') + 32*b - 2*c*E, 2*b + 2*c*(36 - E) - 2*sp.Symbol('a') - 72*(c + p)], [sp.Symbol('a'), c], dict=True)[0][sp.Symbol('a')]
assert sp.simplify(a + 5*b + 12*p) == 0
H0 = -E*(12*a**2 + 120*a*b + 210*b**2) - 72*E*(4*a + 14*b)*p + 36*E*(E - 72)*p**2
assert sp.expand(H0 - 90*E*(b + R(12, 5)*p)**2 - R(48, 5)*4*E*(R(15, 16)*E - 36)*p**2) == 0
reserve = min(R(48, 5), 18, (72 - 2*20)/R(4), (72 - 2*R(108, 5))/4)
assert reserve == R(36, 5)
# (5) trace part: size response d; trace-free part: shear response k
h, N, d = sp.symbols('h N d')
tr = 36*N**2 + 72*h*N + d*(h + 2*N)**2
assert sp.simplify(tr.subs(h, sp.solve(sp.diff(tr, h), h)[0])/N**2 + 108 + 1296/d) == 0
for lam, nu, want in ((48, 16, 13824), (R(288, 5), R(144, 5), R(82944, 5))):
    assert lam*(36 + 108 + R(1296, 9)) == want and want*(16/R(lam))/4 == 1152
    for k in (R(9, 7), R(3, 5)):
        assert 36*lam + nu*((36 - 2*k)**2/(reserve - k) - 36 + 4*k) < want


# (6)
def table(n):
    if n == 1: return np.ones((1, 1, 1))
    q, m = table(n//2), n//2; t = np.zeros((n, n, n)); bar = np.array([1.0] + [-1.0]*(m - 1))
    for i in range(m):
        for j in range(m):
            t[i, j, :m] += q[i, j]; t[i, m + j, m:] += q[j, i]
            t[m + i, j, m:] += q[i, j]*bar[j]; t[m + i, m + j, :m] -= q[j, i]*bar[j]
    return t


def curvature(shapes):
    iu = [(i, j) for i in range(16) for j in range(i, 16)]; B = np.zeros((136, 16, 16))
    for n, (i, j) in enumerate(iu): B[n, i, j] = B[n, j, i] = 1 if i == j else np.sqrt(.5)
    M = sum(np.outer(y, y) - np.einsum('aij,ik,bkl,lj->ab', B, X, B, X, optimize=True)
            for X in shapes for y in [np.einsum('aij,ij->a', B, X)])
    return np.linalg.eigvalsh(M)


o, q4, Z = table(8), table(4), np.zeros((8, 8))
plane = [np.sqrt(3)*np.eye(16), np.diag([1.0]*8 + [-1.0]*8)] + [np.block([[Z, o[i].T], [o[i], Z]]) for i in range(8)]
pat = [(np.diag([1.0, -1.0]), 0), (np.array([[0, 1.0], [1, 0]]), 0)] + [(np.array([[0, 1.0], [-1, 0]]), i) for i in (1, 2, 3)]
grass = [np.sqrt(2)*np.eye(16)] + [np.kron(np.kron(m, np.eye(2)), q4[i].T) for m, i in pat] \
    + [np.kron(np.kron(np.eye(2), m), q4[:, i, :].T) for m, i in pat]
e1, e2 = curvature(plane), 9/5*curvature(grass)
assert np.allclose((e1[-1], e1[-2], e2[-1], e2[-2]), (36, 20, 36, 21.6))
# (7) energy density minus flux of the derivative part is at least T - 216 > 81/2
assert T - 216 > R(81, 2) == R(3*864**2, 4*13824) and R(5, 9)*R(5184, 5)**2/R(82944, 5) == 36
for _ in range(2000):
    m, r = rng.choice([26, 27]), rng.integers(1, 20)
    Y = rng.normal(size=(19, r))@rng.normal(size=(r, m))*10**rng.uniform(-1.5, 1)
    v = rng.normal(size=m); v *= np.sqrt(rng.uniform(0, .999)/(v@np.linalg.solve(np.eye(m) + Y.T@Y, v)))
    J = np.vstack([v, Y]); H = eta + J@J.T; D = np.sqrt(-np.linalg.det(H))
    S0 = -float(T)*D*np.linalg.inv(H) + 216*eta
    assert S0[0, 0] - np.linalg.norm(S0[0, 1:]) > float(T) - 216 - 1e-6
# (8) the Einstein equation on an unwarped product fixes s_i p_i up to a common factor
x, y, t = sp.symbols('x y t'); G = sp.Symbol('G')
f = lambda z: z*(18 - 15*G + G*(t - z))
assert sp.simplify(f(x) - f(y) - (x - y)*(18 - 15*G + G*(t - x - y))) == 0
# (9)
assert float(FD.subs(u, 0)) < 288 and FS.subs(u, 0) == 72
print('PASS: matching, speeds 13/14 and 1, 29/30, 30/31, converse, reserve 36/5, thresholds 13824 and 82944/5 for both laws,')
print('      curvature bounds 20 and 108/5, dominant energy condition, equal eigenvalues; constant field lower by %.3f and 216' % float(288 - FD.subs(u, 0)))
