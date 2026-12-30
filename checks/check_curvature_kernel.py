"""Theorem 4, the step from the symmetry algebra to one curvature tensor, in exact integer arithmetic.

The ten forms are written as integer matrices on R^16: for the plane 1 and nine anticommuting involutions, for the
Grassmannian two commuting sets of five. Products of two forms of the same set span so(9) and so(5)+so(5).
1. The skew matrices that preserve the ten-plane are exactly these algebras (rank modulo a prime).
2. A curvature tensor with values in the algebra is a symmetric form on it with vanishing alternation. Its unknowns are
   666 and 210. A rank modulo a prime is at most the rank over the rational numbers, so the kernel has dimension at
   most one. The sum of the squares of an orthogonal basis, with one weight for each simple factor, lies in the kernel.
"""
import itertools as it, numpy as np
from functools import reduce
PR = 2147483629                                                  # a prime below 2^31
def rank_mod(M):
    M = np.array(M, dtype=np.int64)%PR; r = 0
    for c in range(M.shape[1]):
        p = np.nonzero(M[r:, c])[0]
        if len(p) == 0: continue
        p = p[0] + r; M[[r, p]] = M[[p, r]]
        M[r, c:] = M[r, c:]*pow(int(M[r, c]), PR - 2, PR)%PR
        o = np.nonzero(M[:, c])[0]; o = o[o > r]
        if len(o): M[o, c:] = (M[o, c:] - M[o, c][:, None]*M[r, c:]%PR)%PR
        r += 1
        if r == M.shape[0]: break
    return r
kr = lambda *m: reduce(np.kron, m)
s0 = np.eye(2, dtype=np.int64); X = np.array([[0, 1], [1, 0]]); Z = np.diag([1, -1]); E = np.array([[0, 1], [-1, 0]]); I8 = np.eye(8, dtype=np.int64)
im7 = [kr(E, s0, X), kr(E, s0, Z), kr(X, E, s0), kr(Z, E, s0), kr(s0, X, E), kr(s0, Z, E), kr(E, E, E)]
nine = [kr(Z, I8), kr(X, I8)] + [kr(E, m) for m in im7]
ql = [kr(E, s0), kr(X, E)]; ql.append(ql[0]@ql[1])               # left multiplication by i, j, k on H = R^4
qr = [kr(s0, E), kr(E, X)]; qr.append(qr[0]@qr[1])               # the commuting right multiplications
assert all((p@q == q@p).all() for p in ql for q in qr)
I4 = np.eye(4, dtype=np.int64)
fiveL = [kr(Z, s0, I4), kr(X, s0, I4)] + [kr(E, s0, q) for q in ql]  # Hermitian quaternionic 2x2 from the left ...
fiveR = [kr(s0, Z, I4), kr(s0, X, I4)] + [kr(s0, E, q) for q in qr]  # ... and from the right on 2x2 matrices over H
for S in (nine, fiveL, fiveR):
    assert all((m == m.T).all() for m in S) and all(((p@q + q@p) == 2*(i == j)*np.eye(16, dtype=np.int64)).all() for i, p in enumerate(S) for j, q in enumerate(S))
assert all((p@q == q@p).all() for p in fiveL for q in fiveR)
quad = np.array(list(it.combinations(range(16), 4))); a, b, c, d = quad.T
def alt(p, q):                                                   # alternation of p.q + q.p, on the 1820 four-subsets
    return p[a, b]*q[c, d] + q[a, b]*p[c, d] - p[a, c]*q[b, d] - q[a, c]*p[b, d] + p[a, d]*q[b, c] + q[a, d]*p[b, c]
for name, forms, parts in (('plane, 1 + 9', [np.eye(16, dtype=np.int64)] + nine, [nine]), ('Grassmannian, 5 + 5', fiveL + fiveR, [fiveL, fiveR])):
    K = [[p@q for p, q in it.combinations(S, 2)] for S in parts]; alg = sum(K, [])
    # 1. stabilizer: rows are skew matrices X, columns the part of X^T m + m X outside the span of the forms (the forms are orthogonal, norm 16)
    F = np.array([m.ravel() for m in forms]); rows = []
    for i, j in it.combinations(range(16), 2):
        x = np.zeros((16, 16), dtype=np.int64); x[i, j], x[j, i] = 1, -1
        r = np.array([(x.T@m + m@x).ravel() for m in forms]); rows.append((16*r - (r@F.T)@F).ravel())
    rows = np.array(rows); print(name, ': metric among the forms', rank_mod(np.vstack([F, np.eye(16, dtype=np.int64).ravel()])) == 10, ' traces', sorted({int(np.trace(m)) for m in forms}))
    ok = all(((16*(r := np.array([(x.T@m + m@x).ravel() for m in forms])) - (r@F.T)@F) == 0).all() for x in alg)
    print('   stabilizer of the ten-plane: 120 - rank =', 120 - rank_mod(rows[:, np.unique(np.nonzero(rows)[1])]), ', the products of two forms lie in it', ok, 'and have rank', rank_mod([x.ravel() for x in alg]))
    # 2. curvature
    M = np.array([alt(alg[i], alg[j])//(2 if i == j else 1) for i in range(len(alg)) for j in range(i, len(alg))])
    r = rank_mod(M); print('   curvature: unknowns %d, equations %d, rank modulo %d at least %d, so the kernel has dimension at most %d' % (len(M), M.shape[1], PR, r, len(M) - r))
    sq = [sum(alt(x, x)//2 for x in k) for k in K]
    wts = (1,) if len(sq) == 1 else next((1, t) for t in (1, -1))
    tot = sum(t*s for t, s in zip(wts, sq)); print('   element of the kernel: weights', wts, ' all alternations vanish', not tot.any(), ' each factor alone:', [not s.any() for s in sq])
