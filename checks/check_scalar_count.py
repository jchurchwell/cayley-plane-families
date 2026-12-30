"""Section 29: how many scalar directions the fermions allow, and the vacuum with six families and 27 scalars.
1 the 26 generators on 4,096 components. 2 signatures by localization and the bounds 10 and 12. 3 both spaces inside
their flat matrix spaces: Ricci tensor, Laplacian, field equations, second derivative of the potential on the normals.
4 size and amplitude together, exact. 5 the completed square of the second variation. 6 the potential far from the vacuum.
Exact where marked, otherwise FP64 with fixed seeds, a few seconds."""
import itertools
import numpy as np, scipy.sparse as sp, mpmath as mp, sympy as sy
from albert_algebra import T, GRAM
rng = np.random.default_rng(29)

# 1. The exterior algebra of C^13 has 8,192 dimensions. Creation and annihilation operators give 26 Hermitian generators.
n = 13; N = 1 << n; idx = np.arange(N)
def parity(x):
    x = x.copy()
    for s in (16, 8, 4, 2, 1): x ^= x >> s
    return x & 1
G = []
for k in range(n):
    sign = 1 - 2 * parity(idx & ((1 << k) - 1)); to = idx ^ (1 << k); occ = (idx >> k) & 1
    G.append(sp.csr_matrix((sign.astype(complex), (to, idx)), (N, N)))
    G.append(sp.csr_matrix((1j * sign * (1 - 2 * occ), (to, idx)), (N, N)))
one = sp.identity(N, format='csr'); worst = 0.
for i, j in itertools.combinations_with_replacement(range(26), 2):
    d = G[i] @ G[j] + G[j] @ G[i] - (2 * (i == j)) * one
    worst = max(worst, abs(d).max() if d.nnz else 0)
even = np.flatnonzero(parity(idx) == 0); odd = np.flatnonzero(parity(idx) == 1)
q = rng.normal(size=26); A = sum(q[a] * G[a] for a in range(26))[odd][:, even]
d = A.conj().T @ A - (q @ q) * sp.identity(4096)
print(f'1. 26 generators: largest anticommutator error {worst:.1e}; block {A.shape}, |A*A - q^2| = {abs(d).max():.1e}')

# 2. Signatures from the fixed points of a torus: sum over the points of prod coth(w/2) over the eight weights w.
mp.mp.dps = 120
eps = mp.mpf(10) ** -9; t = [eps * v for v in (1, mp.mpf('2.3'), mp.mpf('4.1'), mp.mpf('7.7'))]
def coth_product(ws):
    p = mp.mpf(1)
    for w in ws: p *= mp.coth(w / 2)
    return p
gr = mp.mpf(0)
for S in itertools.combinations(range(4), 2):
    gr += coth_product([t[a] + e * t[b] for a in S for b in range(4) if b not in S for e in (1, -1)])
base = [np.array((1, a, b, c)) for a in (1, -1) for b in (1, -1) for c in (1, -1)]                # twice the weights
reflect = lambda w, r: w - r * int(2 * (w @ r)) // int(r @ r)
points = [base] + [[reflect(w, np.array(r)) for w in base] for r in ((1, 1, 1, 1), (1, 1, 1, -1))]
op = sum(coth_product([sum(int(c) * v for c, v in zip(w, t)) / 2 for w in ws]) for ws in points)
for name, s in (('Cayley plane', op), ('Grassmannian', gr)):
    r = abs(int(mp.nint(s))); two = 16 * r; e = 0
    while two % 2 == 0: two //= 2; e += 1
    print(f'2. {name}: |signature| {r} (rounding {float(abs(abs(s) - r)):.0e}), index 16*{r} = {16 * r}, so floor((m-1)/2) <= {e} and m <= {2 * e + 2}')
print('   at one point: 4096 = 2^12, so m <=', 2 * 12 + 2)

# 3. Shapes of the two immersions. II(X,Y) = (1 - 2 L_P)(XY + YX) for tangent X, Y at a projector P.
def report(name, basis, product, unit, P, c, U, grad_scale, expected):
    """basis: orthonormal vectors of the flat space, product: symmetrized product XY+YX, inner product (.,.) = ip"""
    ip = report.ip; half = lambda x, y: product(x, y) / 2
    tang = [b for b in basis if np.allclose(product(P, b), b)]
    norm = [b for b in basis if np.allclose(half(P, b), b) or np.allclose(half(P, b), 0 * b)]
    rest = len(basis) - len(tang) - len(norm)
    if rest:                                  # the radial direction mixes the two diagonal parts
        rad = P - unit * ip(P, unit) / ip(unit, unit); rad = rad / np.sqrt(ip(rad, rad))
        norm = [m for m in norm] + [rad]
    II = lambda x, y: product(x, y) - 2 * half(P, product(x, y))
    sh = np.array([[[ip(II(x, y), m) for y in tang] for x in tang] for m in norm])
    gram = np.array([[ip(a, b) for b in norm] for a in norm])
    ric = sum(np.trace(a) * a - a @ a for a in sh)
    Q0 = np.sqrt(c) * (P - unit * ip(P, unit) / ip(unit, unit)); lap = sum(II(x, x) for x in tang) / np.sqrt(c)
    mu = -ip(lap, Q0) / ip(Q0, Q0)
    form = np.linalg.eigvalsh(np.einsum('aij,bij->ab', sh, sh)) / c
    print(f'3. {name}: {len(tang)} tangent and {len(norm)} normal directions (orthonormal to {abs(gram - np.eye(len(norm))).max():.0e})')
    print(f'   Ricci tensor {ric[0, 0] / c:.10f} times the metric (deviation {abs(ric - ric[0, 0] * np.eye(16)).max() / c:.0e}); '
          f'Laplacian of Q is -{mu:.6f} Q (deviation {np.sqrt(abs(ip(lap + mu * Q0, lap + mu * Q0))):.0e})')
    print(f'   |A_N|^2 on unit normals: {np.round(form, 6)}')
    full = tang + norm; h = 1e-4
    F = lambda v: U(Q0 + v)
    g = np.array([(F(h * b) - F(-h * b)) / (2 * h) for b in full]); want = np.array([36 * ip(lap, b) for b in full])
    H = np.array([[(F(h * a + h * b) - F(h * a - h * b) - F(h * b - h * a) + F(-h * a - h * b)) / (4 * h * h) for b in norm] for a in norm])
    print(f'   gradient of U against 36 Laplacian Q: {abs(g - want).max():.1e} of {abs(want).max():.0f}; U at the solution {U(Q0):.1e}')
    print(f'   second derivative of U on the normals: {np.round(np.linalg.eigvalsh(H), 1)}, expected beta - {grad_scale} = {expected:.1f}')
    print(f'   threshold 288 * {form[-1]:.6f} = {288 * form[-1]:.4f}')
    return sh, form[-1]

beta = 20736.; far = {}
qu = [np.eye(2, dtype=complex), np.array([[1j, 0], [0, -1j]]), np.array([[0, 1], [-1, 0]], complex), np.array([[0, 1j], [1j, 0]])]
def H8(rows):                                  # quaternionic 4x4 matrix as a complex 8x8 matrix
    M = np.zeros((8, 8), complex)
    for (i, j), v in rows.items(): M[2*i:2*i+2, 2*j:2*j+2] += sum(v[k] * qu[k] for k in range(4))
    return M
basis = []
for i, j in itertools.combinations(range(4), 2):
    for k in range(4):
        v = np.zeros(4); v[k] = 1; w = v.copy(); w[1:] *= -1
        basis.append(H8({(i, j): v, (j, i): w}))
report.ip = lambda a, b: .25 * np.trace(a @ b).real      # (1/2) Re Tr over the quaternions
for dv in ((1, -1, 0, 0), (0, 0, 1, -1), (1, 1, -1, -1)):
    M = H8({(i, i): np.array([dv[i], 0, 0, 0.]) for i in range(4)}); basis.append(M / np.sqrt(report.ip(M, M)))
I8 = np.eye(8, dtype=complex); c = 5 / 9; ip4 = report.ip
def U27(Q):
    R = Q @ Q - 5 / 36 * I8
    return 9 * beta / 10 * ip4(R, R) - 5184 / 5 * (ip4(Q, Q) - 5 / 18)
shape, top = report('Grassmannian, 27 components', basis, lambda x, y: x @ y + y @ x, I8, np.diag([1, 1, 1, 1, 0, 0, 0, 0]).astype(complex), c, U27,
                    '10368/5', beta - 10368 / 5)

Qg = np.sqrt(c) * (np.diag([1, 1, 1, 1, 0, 0, 0, 0]) - .5 * I8); far['Grassmannian'] = lambda v: U27(np.sqrt(v) * Qg)

Tf = T.astype(float); g27 = GRAM / 2.                                 # (1/2) tr(x o y)
report.ip = lambda a, b: float(np.sum(g27 * a * b)); ipa = report.ip
prod = lambda x, y: np.einsum('a,b,abc->c', x, y, Tf)                 # x y + y x
unit = np.zeros(27); unit[:3] = 1; P1 = np.zeros(27); P1[0] = 1
alb = [np.eye(27)[k] / np.sqrt(g27[k]) for k in range(3, 27)]
for dv in ((0, 1, -1), (2, -1, -1)):
    v = np.zeros(27); v[:3] = dv; alb.append(v / np.sqrt(ipa(v, v)))
def U26(Q):
    R = prod(Q, Q) / 2 - Q / 3 - 2 / 9 * unit
    return beta / 2 * ipa(R, R) - 864 * (ipa(Q, Q) - 1 / 3)
report('Cayley plane, 26 components', alb, prod, unit, P1, 1., U26, '1728', beta - 1728)
far['Cayley plane'] = lambda v: U26(np.sqrt(v) * (P1 - unit / 3))

# 4. Size and amplitude: metric g/x, field sqrt(s) Q. Potential x^8 [288(x-1)(s-1) + 72(xs-1)^2 + W(s)], where W is the term
# of U with the factor beta. Exact.
x, s, b, m2 = sy.symbols('x s beta m2', positive=True)
for name, W, kin in (('Grassmannian', 5 * b * (s - 1)**2 / 144, sy.Rational(5, 4)),
                     ('Cayley plane', b * ((s - sy.sqrt(s))**2 + 2 * (s - 1)**2) / 54, sy.Rational(3, 2))):
    f = x**8 * (288 * (x - 1) * (s - 1) + 72 * (x * s - 1)**2 + W); at = {x: 1, s: 1}
    Hm = sy.hessian(f, (x, s)).subs(at); K = sy.diag(36, kin)
    masses = [sy.N(v, 9) for v in sy.solve((Hm.subs(b, 20736) - m2 * K).det(), m2)]
    print(f'4. {name}: first derivatives {[sy.simplify(sy.diff(f, v).subs(at)) for v in (x, s)]}, determinant vanishes at beta = {sy.solve(Hm.det(), b)}, '
          f'squared masses at beta = 20736: {masses}')
    check = max(abs(float(W.subs({b: beta, s: v}) - 288 * (v - 1)) - far[name](v)) for v in (.3, .8, 1.7, 2.5))
    print(f'   W(s) - 288(s-1) against U on the matrices: {check:.0e}')
    print(f'   at s = 0: {sy.expand(f.subs(s, 0))}, which has no lower bound')

# 5. The completed square, for random symmetric h and normal N, and the bound |A|^2 <= (288/5)|N|^2.
w = 0
for _ in range(500):
    h = rng.normal(size=(16, 16)); h += h.T; v = rng.normal(size=11); AN = np.einsum('a,aij->ij', v, shape) / np.sqrt(c); g2 = rng.random() * 50
    left = 36 * (g2 + (AN**2).sum()) + (beta - 10368 / 5) * (v @ v) + 72 * (h * AN).sum() + 9 * ((h + 2 * AN)**2).sum()
    right = 9 * ((h + 6 * AN)**2).sum() + 36 * g2 + (beta - 10368 / 5) * (v @ v) - 252 * (AN**2).sum(); w = max(w, abs(left - right) / abs(left))
print(f'5. completed square: largest relative difference {w:.1e}')
print(f'   positive if beta > 10368/5 + 252*288/5 = {sy.Rational(10368, 5) + sy.Rational(252 * 288, 5)} = {(10368 + 252 * 288) / 5}')
