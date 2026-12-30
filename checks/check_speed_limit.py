"""Appendix I.3.3: an energy law with a stable size and no hidden wave outside the metric light cone.
U = sum u(s_i) + w(tr B) at B = 1 on a 16-dimensional X, Ric = 36 g, flat exterior; b = u'(1) + w' = 18, d = u''(1), e = w''(16).
Checks: (1) the two harmonic scalar equations close, (2) at e = 0 they agree with the matrix printed in I.3.3 (c = 2d, tau = 36),
(3) the closed form for the Skyrme combination, (4) the three speeds from the law itself, (5) the window for d and e."""
import numpy as np
import sympy as sp

E, d, e, g = sp.symbols('E d e g', positive=True)
A, C = sp.symbols('A C')
K, p = d + 16*e, -(A + 5*C)/12
q = p*E + 16*C
boxA = E*A - sp.Rational(2, 9)*K*q
boxC = E*C + 4*d*C + 4*e*q - sp.Rational(2, 9)*K*q
# (1) shear constraint sigma = (2A + 16C)/E and the traceless internal equation box sigma = -14C - 4A - 4p(18 + d)
assert sp.simplify((2*boxA + 16*boxC)/E - (-14*C - 4*A - 4*p*(18 + d))) == 0
S = sp.Matrix([[sp.expand(x).coeff(y) for y in (A, C)] for x in (boxA, boxC)])
# (2) the matrix of I.3.3 at l = 0, x = 1
c, tau, rho = 2*d, 36, 36
CE = 15*E/16 - rho
P = (E + 2*c)*sp.eye(2) - sp.diag(32*c/18, 0) + 2*c/tau*sp.Matrix([[E/16, -sp.sqrt(E*CE)/4], [-sp.sqrt(E*CE)/4, CE]])
S0 = S.subs(e, 0)
assert sp.simplify(S0.trace() - P.trace()) == 0 and sp.simplify(sp.expand(S0.det() - P.det())) == 0
# (3) (18 - 15g) tr B + g((tr B)^2 - tr B^2)/2
G = S.subs({d: -g, e: g}, simultaneous=True)
root = g/3*sp.sqrt(10*E + 100)
assert sp.simplify(G.trace() - 2*(E + 10*g/3)) == 0 and sp.simplify(sp.expand(G.det() - ((E + 10*g/3)**2 - root**2))) == 0
low = E + 10*g/3 - root
assert sp.simplify(sp.diff(low, E).subs(E, 48).subs(g, sp.Rational(6, 5))) > 0 and low.subs({E: 48, g: sp.Rational(6, 5)}) > 42
assert sp.simplify(sp.Rational(4, 9)*K.subs({d: -g, e: g}) - 20*g/3) == 0
# (4) speeds by second differences of the law
def law(M, G0):
    s = np.linalg.eigvalsh(M.T @ M)
    return (18 - 15*G0)*s.sum() + G0/2*(s.sum()**2 - (s**2).sum())
for G0 in (0.3, 0.6, 1.2):
    M0 = np.zeros((17, 17)); M0[:16, 1:] = np.eye(16); h = 1e-3          # column 0 outside, row 16 a normal axis
    def f(a, i):
        D = np.zeros((17, 17)); D[a, i] = h
        return (law(M0 + D, G0) - 2*law(M0, G0) + law(M0 - D, G0))/h**2
    got = (f(0, 2)/f(0, 0), f(0, 1)/f(0, 0), f(16, 1)/f(16, 0))
    assert np.allclose(got, (1 - G0/18, 1, 18/(18 + G0)), atol=2e-4), got
# (5) size stable and no fast tangential wave: exactly -d/16 < e <= -d
for dv in np.linspace(-3, 3, 61):
    for ev in np.linspace(-3, 3, 61):
        a = dv + 16*ev > 1e-9 and dv <= 1e-9 and dv + ev <= 1e-9
        assert a == (dv <= 1e-9 and -dv/16 + 1e-10 < ev <= -dv + 1e-9)
print('PASS: closed system, agreement with the printed matrix at e = 0, m^2 = E + 10g/3 +- (g/3) sqrt(10E + 100), size 20g/3,')
print('      squared speeds 1 - g/18, 1, 18/(18 + g), window -d/16 < e <= -d')
