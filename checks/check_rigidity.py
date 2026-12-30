"""The steps behind Theorem 5 (rigidity of the map model).

1. The weighted Weitzenboeck identity for the differential F of a map P:(X,g)->(Z,h), any map and any weight w = exp(4A):
     int w <d*_A(KF), d*_A F> = int w [ <K DF, DF> + (a/2)|DB|^2 + <KF, F(Ric_g - 4 Hess A)> - sum_ij <K F_i, R_Z(F_i,F_j)F_j> ]
   with B = F F^T and K = (1-a) + a B. Test: X = three-torus with a curved metric, Z = an ellipsoid in R^4 (Gauss
   equation), P and A trigonometric. All derivatives by Fourier transform on two grids, FP64.
2. The terms without derivatives combine to the printed sum minus 2L, L = a(16 - sum s_i^2). Exact, SymPy.
3. The trace part L of the field equations in twenty dimensions, and the constant rescalings. Exact, SymPy.
"""
import numpy as np, sympy as sp

def identity(n, a=0.37):
    x = 2*np.pi*np.arange(n)/n; X, Y, Z = np.meshgrid(x, x, x, indexing='ij'); q = np.fft.fftfreq(n, 1/n); q[n//2] = 0
    def D(f):                                                  # new first axis: derivative along x, y, z (the grid is last)
        h = np.fft.fftn(f, axes=(-3, -2, -1)); return np.stack([np.fft.ifftn(1j*q.reshape(s)*h, axes=(-3, -2, -1)).real for s in ((n, 1, 1), (1, n, 1), (1, 1, n))])
    e = lambda s, *m: np.einsum(s, *m, optimize=True)
    A = .11*np.cos(X) + .07*np.sin(Y + Z)
    g = np.zeros((3, 3) + X.shape)
    g[0, 0] = 1.3 + .3*np.cos(Y); g[1, 1] = 1.1 + .25*np.sin(X); g[2, 2] = .9 + .2*np.cos(X + Y)
    g[0, 1] = g[1, 0] = .15*np.sin(Z); g[1, 2] = g[2, 1] = .1*np.cos(X)
    gi = np.moveaxis(np.linalg.inv(np.moveaxis(g, (0, 1), (-2, -1))), (-2, -1), (0, 1)); rg = np.sqrt(np.linalg.det(np.moveaxis(g, (0, 1), (-2, -1))))
    dg = D(g)                                                  # dg[k, i, j]
    G = .5*(e('lmxyz,kimxyz->lkixyz', gi, dg) + e('lmxyz,ikmxyz->lkixyz', gi, dg) - e('lmxyz,mkixyz->lkixyz', gi, dg))   # G^l_ki
    dG = D(G)                                                  # dG[m, l, k, i]
    Ric = e('llkixyz->kixyz', dG) - e('klli...->ki...', dG) + e('llmxyz,mkixyz->kixyz', G, G) - e('lkmxyz,mlixyz->kixyz', G, G)
    dA = D(A); Hess = D(dA) - e('lkixyz,lxyz->kixyz', G, dA)
    c = np.array([1.0, 1.4, .8, 1.2])
    u = np.stack([1.6 + .3*np.cos(X), .7*np.sin(Y) + .2*np.cos(Z), .8*np.cos(Y + Z), .6*np.sin(X + Z) + .1]); u /= np.sqrt((u**2).sum(0))
    y = c[:, None, None, None]*u; F = D(y)                     # F[i, a]
    nu = y/c[:, None, None, None]**2; r = np.sqrt((nu**2).sum(0)); nu = nu/r
    one = np.eye(4)[:, :, None, None, None]; pi = one - e('axyz,bxyz->abxyz', nu, nu); S = -e('acxyz,c,cbxyz->abxyz', pi, 1/c**2, pi)/r
    B = e('ijxyz,iaxyz,jbxyz->abxyz', gi, F, F); K = (1 - a)*pi + a*B
    w = np.exp(4*A); m = w*rg
    def codiff(s): return -e('abxyz,iibxyz->axyz', pi, D(m*e('ijxyz,jbxyz->ibxyz', gi, s)))/m
    KF = e('abxyz,ibxyz->iaxyz', K, F); left = (m*e('axyz,axyz->xyz', codiff(KF), codiff(F))).sum()
    DF = e('abxyz,kibxyz->kiaxyz', pi, D(F)) - e('lkixyz,laxyz->kiaxyz', G, F)
    DB = e('acxyz,kcdxyz,dbxyz->kabxyz', pi, D(B), pi)
    t1 = e('klxyz,ijxyz,kiaxyz,abxyz,ljbxyz->xyz', gi, gi, DF, K, DF); t2 = a/2*e('klxyz,kabxyz,labxyz->xyz', gi, DB, DB)
    t3 = e('ikxyz,jlxyz,klxyz,iaxyz,jaxyz->xyz', gi, gi, Ric - 4*Hess, KF, F)
    SB = e('acxyz,cbxyz->abxyz', S, B); BK = e('acxyz,cbxyz->abxyz', B, K)
    t4 = e('abxyz,baxyz->xyz', S, BK)*e('aaxyz->xyz', SB) - e('abxyz,bcxyz,caxyz->xyz', SB, S, BK)
    right = (m*(t1 + t2 + t3 - t4)).sum(); f = (2*np.pi/n)**3
    print('   grid %d^3: left %.10f, right %.10f, relative difference %.1e; without the Hessian of A: %.1e, without the curvature of Z: %.1e' % (n, left*f, right*f,
          abs(left - right)/abs(left), abs(left - right - 4*(m*e('ikxyz,jlxyz,klxyz,iaxyz,jaxyz->xyz', gi, gi, Hess, KF, F)).sum())/abs(left), abs(left - right - (m*t4).sum())/abs(left)))
print('1. weighted Weitzenboeck identity'); identity(16); identity(28)

a, n = sp.Symbol('a'), 16; s = sp.symbols('s0:16'); v = [x*(1 - a + a*x) for x in s]; L = a*(n - sum(x*x for x in s))
# sum kappa_ij v_i s_j = 36 sum v_i s_i - sum_{i<j} kappa_ij (s_i-s_j)(v_i-v_j), because every row of kappa has the sum 36
T = sp.expand(36*sum(x*(x - y) for x, y in zip(v, s)) + L*sum(v))
R = sp.expand(a*sum((s[i] + s[j])*(s[i] - s[j])*(v[i] - v[j]) for i in range(n) for j in range(i)) + a*sum((x - 1)**2*(2 + (20 - 16*a)*x + 20*a*x*x) for x in s))
print('2. sum v_i(36 v_i + L) - sum kappa_ij v_i s_j = printed sum - 2L:', sp.expand(T - R + 2*L) == 0)
z = sp.Symbol('z'); print('   last bracket minus 2 for 0 < a <= 1 and z >= 0:', sp.factor((20 - 16*a)*z + 20*a*z**2), '>= 0')
trB, Q = sp.symbols('trB Q'); U = 18*trB + 9*a*(Q - 2*trB + 16)        # sigma = 36, eta = 18 a, Q = tr B^2
print('3. L = (2U - 36 tr KB)/18 =', sp.factor(sp.expand((2*U - 36*((1 - a)*trB + a*Q))/18)))
x, l = sp.symbols('x l'); print('   constant rescalings g = h/x:', sp.solve([l - 16*a*(1 - x**2), l - 36*a*x*(1 - x)], [x, l], dict=True), ' at a = 1/2:', (sp.Rational(4, 5), 16*sp.Rational(1, 2)*(1 - sp.Rational(16, 25))))
half, x0 = sp.Rational(1, 2), sp.Rational(4, 5); at = {a: half, **{t: x0 for t in s}}
print('   there: printed sum', R.subs(at), ', 2L', (2*L).subs(at), ', difference', (R - 2*L).subs(at))
