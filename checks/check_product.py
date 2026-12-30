"""Which spaces of real dimension sixteen can carry the product of two particle spinors in their tangent directions?
Numerical linear algebra in FP64 with the gaps printed, and exact counting. Spin(10) is built from Pauli matrices.
1 the symmetric square of the 16 is 10 + 126. 2 the splits that admit sixteen real directions. 3 one curvature tensor
each (666 and 210 unknowns), the metric among the ten forms or not, the smallest product of a unit direction with
itself. 4 Euler number six for the quaternionic planes in H^4, and three for the quotient by the exchange."""
import itertools as it, numpy as np
from math import comb
rng = np.random.default_rng(3)
s0 = np.eye(2); sx = np.array([[0, 1], [1, 0]]); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1, -1])
def kron(*a):
    r = np.eye(1)
    for m in a: r = np.kron(r, m)
    return r
gam = []
for k in range(5):
    for p in (sx, sy): gam.append(kron(*([sz]*k + [p] + [s0]*(4 - k))))
chi = kron(*[sz]*5); idx = np.where(np.diag(chi).real > 0)[0]
gen = [np.array((gam[a]@gam[b]/2)[np.ix_(idx, idx)]) for a, b in it.combinations(range(10), 2)]     # spin(10) on the 16
def null(A, tol=1e-9):
    u, s, vh = np.linalg.svd(A); r = int((s > tol*s[0]).sum())
    return vh[r:].conj().T, (s[r - 1]/s[0], (s[r]/s[0] if r < len(s) else 0.0))
# 1. symmetric square: the ten forms are the part of Sym2 with the Casimir of the vector
sym = [(i, j) for i in range(16) for j in range(i, 16)]
def onsym(X):
    M = np.zeros((136, 136), complex)
    for c, (i, j) in enumerate(sym):
        E = np.zeros((16, 16), complex); E[i, j] = E[j, i] = 1
        F = -(X.T@E + E@X)
        for r, (a, b) in enumerate(sym): M[r, c] = F[a, b]
    return M
C = sum(onsym(X)@onsym(X) for X in gen); w, V = np.linalg.eig(-C)
vals, cnt = np.unique(np.round(w.real, 6), return_counts=True); print('1. Sym2(16): Casimir and size', dict(zip(vals.tolist(), cnt.tolist())))
W = V[:, np.abs(w.real - 9) < 1e-6]; forms = []
for c in W.T:
    E = np.zeros((16, 16), complex)
    for v, (i, j) in zip(c, sym): E[i, j] = E[j, i] = v
    forms.append(E)
# 2. real slices: antiunitary J = U K commuting with so(t) + so(10 - t)
for t in (1, 3, 5, 7, 9):
    keep = [X for (a, b), X in zip(it.combinations(range(10), 2), gen) if (a < t) == (b < t)]
    A = np.vstack([np.kron(X, np.eye(16)) - np.kron(np.eye(16), X.conj().T) for X in keep])    # X U = U conj(X)
    N, gap = null(A)
    U = N[:, 0].reshape(16, 16); U = U/np.sqrt(np.abs(np.linalg.eigvalsh(U@U.conj().T)).max()); sq = U@U.conj()
    print('2. split', t, 10 - t, ' dim of algebra', len(keep), ' antiunitary maps', N.shape[1], ' square', np.round(sq[0, 0].real, 6), ' is +-1:', np.allclose(sq, sq[0, 0]*np.eye(16)))
# 3. curvature tensors with values in the two algebras: kernel of Sym2(k) -> Lambda4
def realbasis(U):                       # columns span the fixed space of v -> U conj(v)
    c = []
    for i in range(16):
        for z in (1, 1j):
            e = np.zeros(16, complex); e[i] = z; c.append(e + U@e.conj())
    M = np.array(c).T; R = np.vstack([M.real, M.imag]); q, s, _ = np.linalg.svd(R, full_matrices=False)
    q = q[:, :16]; return (q[:16] + 1j*q[16:])*np.sqrt(1)
quad = np.array(list(it.combinations(range(16), 4)))
def bianchi(k):
    cols = []; a, b, c, d = quad.T
    for i in range(len(k)):
        for j in range(i, len(k)):
            p, q = k[i], k[j]
            cols.append(p[a, b]*q[c, d] + q[a, b]*p[c, d] - p[a, c]*q[b, d] - q[a, c]*p[b, d] + p[a, d]*q[b, c] + q[a, d]*p[b, c])
    G = np.array(cols); s = np.linalg.eigvalsh(G@G.T); return len(cols), int((s < 1e-9*s[-1]).sum()), s[:2]/s[-1]
for t in (1, 5):
    keep = [X for (a, b), X in zip(it.combinations(range(10), 2), gen) if (a < t) == (b < t)]
    N, _ = null(np.vstack([np.kron(X, np.eye(16)) - np.kron(np.eye(16), X.conj().T) for X in keep]))
    U = N[:, 0].reshape(16, 16); sq = (U@U.conj())[0, 0].real; U = U/np.sqrt(sq)
    B = realbasis(U); k = [np.linalg.lstsq(B, X@B, rcond=None)[0] for X in keep]
    im = max(np.abs(x.imag).max() for x in k); k = [x.real for x in k]; k = [(x - x.T)/2 for x in k]
    print('3. split', t, 10 - t, ' imaginary part', '%.1e' % im, ' (columns, kernel, two smallest)', bianchi(k))
    f = [B.T@E@B for E in forms]; M = np.array([np.concatenate([x.real.ravel(), x.imag.ravel()]) for g in f for x in (g, 1j*g)])
    # real forms inside the complex ten-plane
    R = np.array([g.imag.ravel() for h in f for g in (h, 1j*h)]).T; nn, _ = null(R)
    real = [sum(c*g for c, g in zip(v, [x for h in f for x in (h, 1j*h)])).real for v in nn.T]
    tr = np.array([np.trace(g) for g in real]); P = np.array([g.ravel() for g in real]); r = np.linalg.matrix_rank(np.vstack([P, np.eye(16).ravel()]), 1e-8)
    best = 9
    for _ in range(6):                  # smallest sum of squares of the ten outputs over unit vectors
        o = np.linalg.qr(P.T)[0].T.reshape(-1, 16, 16); x = rng.normal(size=16); x /= np.linalg.norm(x)
        for it_ in range(4000):
            y = np.einsum('aij,j->ai', o, x); g = 4*np.einsum('a,ai->i', y@x, y); g -= x*(x@g); x = x - .2*g; x /= np.linalg.norm(x)
        best = min(best, float((np.einsum('aij,i,j->a', o, x, x)**2).sum()))
    print('   real forms', len(real), ' metric among them', r == len(real), ' largest trace', '%.2e' % np.abs(tr).max(), ' smallest output of a unit direction', '%.2e' % best)
# 4. the space of quaternionic planes in H^4 and its half
print('4. Euler number of Gr2(H^4)', comb(4, 2), ' = |W(C4)|/|W(C2)|^2 =', 384//64)
# cohomology ring Q[q1,q2,r1,r2]/((1+q1+q2)(1+r1+r2)=1); swap q <-> r.  Basis 1; q1; q1^2, q2; q1*q2; q2^2
import sympy as sp
q1, q2 = sp.symbols('q1 q2'); r1 = -q1; r2 = sp.expand(q1**2 - q2)
rel = [sp.expand(q1*r2 + q2*r1), sp.expand(q2*r2)]; G = sp.groebner(rel, q2, q1, order='grevlex')
red = lambda e: G.reduce(sp.expand(e))[1]; tot = 0
for deg, basis in ((0, [1]), (4, [q1]), (8, [q1**2, q2]), (12, [q1*q2]), (16, [q2**2])):
    M = []
    nb = [red(b) for b in basis]; mons = sorted({m for b in nb for m in sp.Poly(b, q1, q2).monoms()})
    A = sp.Matrix([[sp.Poly(b, q1, q2).coeff_monomial(q1**m[0]*q2**m[1]) for b in nb] for m in mons])
    for b in basis:
        im = red(sp.sympify(b).subs({q1: r1, q2: r2}, simultaneous=True)); v = sp.Matrix([sp.Poly(im, q1, q2).coeff_monomial(q1**m[0]*q2**m[1]) for m in mons]); M.append((A.T*A).inv()*A.T*v)
    T = sum(M[i][i] for i in range(len(basis))); tot += T
    print('   degree', deg, 'classes', len(basis), 'trace of the exchange', T, ' classes left in the half', (len(basis) + T)/2)
print('   Lefschetz number', tot, '(0: no fixed plane)')
