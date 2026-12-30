"""Checks for the rigidity theorem of the map model and for the two products.
1 the identity behind the proof, on random data. 2 the trace of the field equations in twenty dimensions and the
constant rescalings. 3 both products written as real matrices, and a metric recovered from all products."""
import itertools as it, numpy as np, sympy as sp
rng = np.random.default_rng(22)
# 1. identity (*) of the rigidity proof, random data
worst = 0; low = 9e9
for _ in range(4000):
    n = 16; a = rng.uniform(0.01, 1); s = rng.gamma(1.0, 1.0, n)*rng.choice([.1, 1, 4]); s[rng.random(n) < .1] = 0
    k = rng.random((n, n)); k = k + k.T; np.fill_diagonal(k, 0)
    for _ in range(300):
        d = np.sqrt(36/k.sum(1)); k = k*d[:, None]*d[None, :]
    h = 1 - a + a*s; v = s*h; L = a*(16 - (s**2).sum())
    T = (v*(36*v + L - k@s)).sum()
    d = lambda x: x[:, None] - x[None, :]
    R = np.triu((k + a*(s[:, None] + s[None, :]))*d(s)*d(v), 1).sum() + a*((s - 1)**2*(2 + (20 - 16*a)*s + 20*a*s*s)).sum()
    worst = max(worst, abs(T + 2*L - R)/(1 + abs(R))); low = min(low, R - 2*a*((s - 1)**2).sum())
print('1. identity (*): largest relative error %.1e in 4000 random cases; R - 2a sum (s-1)^2 is never below %.1e' % (worst, low))

# 2. field equations: trace part in 20 dimensions
B, Q, a = sp.symbols('B Q a'); U = 18*B + 9*a*(Q - 2*B + 16); print('2. L =', sp.factor(sp.expand((2*U - 36*((1 - a)*B + a*Q))/18)))
x, l = sp.symbols('x l'); print('   constant rescalings:', sp.solve([l - 16*a*(1 - x**2), l - 36*a*x*(1 - x)], [x, l], dict=True))
# 3. two real products, written with Pauli matrices and quaternions; reconstruction G = mean(A G^-1 A)
s0 = np.eye(2); X = np.array([[0, 1.], [1, 0]]); Z = np.diag([1., -1]); E = np.array([[0, 1.], [-1, 0]])
kr = lambda *m: __import__('functools').reduce(np.kron, m)
im7 = [kr(E, s0, X), kr(E, s0, Z), kr(X, E, s0), kr(Z, E, s0), kr(s0, X, E), kr(s0, Z, E), kr(E, E, E)]     # seven anticommuting real skew 8x8
G9 = [np.kron(Z, np.eye(8)), np.kron(X, np.eye(8))] + [np.kron(E, m) for m in im7]
S1 = [np.eye(16)] + G9
qi = [np.eye(4), kr(E, s0), kr(X, E), kr(Z, E)]                                # left multiplication by 1, i, j, k
if not np.allclose(qi[1]@qi[2], qi[3]): qi[3] = qi[1]@qi[2]
qr = [np.eye(4), kr(s0, E), kr(E, X), kr(E, Z)]                                # commuting right multiplications
assert all(np.allclose(p@q, q@p) for p in qi for q in qr)
if not np.allclose(qr[1]@qr[2], -qr[3]): qr[3] = -qr[1]@qr[2]
def five(q, side):                                                             # traceless Hermitian 2x2 quaternionic, on 2x2 matrices over H
    out = []
    for u in range(5):
        M = np.zeros((16, 16))
        for r in range(2):
            for c in range(2):
                blk = np.eye(4) if u < 2 else q[u - 1]
                if u == 0: val = np.eye(4)*(1 if r == 0 else -1) if r == c else 0
                else: val = (blk if (r, c) == (0, 1) else blk.T if (r, c) == (1, 0) else 0)
                E_ = np.zeros((2, 2)); E_[r, c] = 1
                M += kr(E_, np.eye(2), val) if side == 'L' and not np.isscalar(val) else kr(np.eye(2), E_, val) if not np.isscalar(val) else 0
        out.append(M)
    return out
S2 = five(qi, 'L') + five(qr, 'R')
for nm, S in (('9+1', S1), ('5+5', S2)):
    ok = all(np.allclose(m, m.T) and np.allclose(m@m, np.eye(16)) for m in S)
    if nm == '5+5': ok = ok and all(np.allclose(p@q + q@p, 0) for g in (S[:5], S[5:]) for p, q in it.combinations(g, 2)) and all(np.allclose(p@q, q@p) for p in S[:5] for q in S[5:])
    else: ok = ok and all(np.allclose(p@q + q@p, 0) for p, q in it.combinations(S[1:], 2))
    P = []
    for i in range(16):
        for j in range(i, 16):
            H = np.zeros((16, 16)); H[i, j] = H[j, i] = 1; P.append(H/np.linalg.norm(H))
    M = np.array([[np.sum(p*(q + sum(m@q@m for m in S)/10)) for q in P] for p in P]); w = np.round(np.linalg.eigvalsh(M), 8)
    G = np.diag(rng.uniform(.2, 5, 16)); W = rng.normal(size=(16, 16)); G = W@G@W.T/16
    for _ in range(4000): G = (G + sum(m@np.linalg.inv(G)@m for m in S)/10)/2
    tr = [abs(np.trace(m)) for m in S]
    print('3.', nm, 'relations hold', ok, ' second variation', dict(zip(*[z.tolist() for z in np.unique(w, return_counts=True)])), ' iteration from a random metric ends at 1: %.1e' % np.abs(G - np.eye(16)).max(), ' largest trace', max(tr))
