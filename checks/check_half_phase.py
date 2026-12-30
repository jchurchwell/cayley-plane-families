"""The half unit on the two quotients of the Grassmannian. Needs numpy. Run: python -B -X utf8 check_half_phase.py

  A  the involutions are differentiated numerically on the tangent space, and the axes they reverse are counted;
  B  real Stiefel-Whitney classes of the ambient 16-plane bundle instead of Chern classes for the degree-eight test;
  C  spin lifts of the particle signs as products of Clifford matrices;
  D  the allowed numbers of reversed axes from w2 alone, with the sum rule and with the difference rule.
"""
from math import comb
import itertools
import numpy as np

rng = np.random.default_rng(34)
I2 = np.eye(2)
UNITS = [np.eye(2, dtype=complex), np.array([[1j, 0], [0, -1j]]), np.array([[0, 1], [-1, 0]], dtype=complex),
         np.array([[0, 1j], [1j, 0]])]


def ok(what, good):
    print('ok  ' if good else 'BAD ', what)
    assert good, what


def quat(shape):
    """A random quaternionic matrix as a complex matrix with 2 by 2 blocks."""
    n, m = shape
    return np.block([[sum(rng.normal() * u for u in UNITS) for _ in range(m)] for _ in range(n)])


def plane(n, k):
    a = quat((n, k))
    q = a @ np.linalg.inv(np.linalg.cholesky(a.conj().T @ a).conj().T)
    return q @ q.conj().T


R = np.kron(np.diag([-1.0, 1, 1, 1]), I2)
E = np.eye(8)

# Both moves are free: distance between a plane and its partner over many random planes.
for name, r in (('ordinary', E), ('rotated', R)):
    d = min(np.linalg.norm(p - r @ (E - p) @ r) for p in (plane(4, 2) for _ in range(4000)))
    ok(f'{name}: no plane among 4000 is its own partner, least distance {d:.2f}', d > 1.0)

# A  Tangent space along the probe that both halves share. Ordinary: B + B. Rotated: (1,1)H + B.
def basis(p):
    """Real orthonormal basis of the tangent space at P: quaternionic Hermitian matrices that swap P and 1-P."""
    out = []
    for i, j in itertools.product(range(4), repeat=2):
        for u in UNITS:
            m = np.zeros((8, 8), complex)
            m[2 * i:2 * i + 2, 2 * j:2 * j + 2] = u
            c = (E - p) @ m @ p
            out.append(c + c.conj().T)
    a = np.array([np.concatenate([x.real.ravel(), x.imag.ravel()]) for x in out])
    u, s, vt = np.linalg.svd(a, full_matrices=False)
    k = int((s > 1e-9).sum())
    return vt[:k], k


def line(x):
    """The projector on the quaternionic line of H^2 that belongs to the point x of the four-sphere."""
    q = sum(x[1 + a] * UNITS[a] for a in range(4))
    h = np.block([[x[0] * I2, q], [q.conj().T, -x[0] * I2]])
    return (np.eye(4) + h) / 2


def probe(kind, x):
    b = line(x)
    p = np.zeros((8, 8), complex)
    p[4:, 4:] = b
    p[:4, :4] = b if kind == 'ordinary' else np.kron(np.full((2, 2), .5), I2)
    return p


def loop_turn(kind, steps=240):
    """Transport a tangent frame along a half circle from x to -x and close it with the move: the turn g of the loop,
    and the turn after the full circle on the cover."""
    r = E if kind == 'ordinary' else R
    x, y = np.eye(5)[1], np.eye(5)[2]
    p = probe(kind, x)
    f, k = basis(p)
    start = f.copy()
    for s in range(1, 2 * steps + 1):
        t = np.pi * s / steps
        p = probe(kind, np.cos(t) * x + np.sin(t) * y)
        n, _ = basis(p)
        w = f @ n.T @ n
        u, _, vt = np.linalg.svd(w, full_matrices=False)
        f = u @ vt
        if s == steps:
            half = f.copy()
    def move(v):
        m = (v[:64] + 1j * v[64:]).reshape(8, 8)
        m = -r @ m @ r
        return np.concatenate([m.real.ravel(), m.imag.ravel()])
    g = np.array([move(v) for v in start]) @ half.T
    full = start @ f.T
    return k, g, full


for kind in ('ordinary', 'rotated'):
    k, g, full = loop_turn(kind)
    ev = np.linalg.eigvals(g)
    minus, plus = int((abs(ev + 1) < 1e-6).sum()), int((abs(ev - 1) < 1e-6).sum())
    other = 16 - plus - minus
    print(f'      {kind}: the loop turns {plus} axes by +1, {minus} by -1 and {other} by other angles', np.round(np.sort(np.angle(ev[(abs(ev - 1) > 1e-6) & (abs(ev + 1) > 1e-6)], deg=True)), 1))
    ok(f'{kind}: 16 dimensions, orientable', k == 16 and abs(np.linalg.det(g) - 1) < 1e-6)
    # The blocks. Ordinary: three times T(RP4), +1 -1 -1 -1, and once T(RP4) with a sign, -1 +1 +1 +1.
    # Rotated: one block with one reversed axis, one T(RP4), and eight axes that can be turned back.
    ok(f'{kind}: agrees with the blocks', (plus, minus, other) == ((6, 10, 0) if kind == 'ordinary' else (4, 4, 8)))
    ok(f'{kind}: the loop twice is the full circle on the cover', min(np.abs(g @ g - x).max() for x in (full, full.T)) < 1e-6)

# w2 of the quotients is settled with spin lifts (check_half_space_spin.py): one internal spinor -1, two +1.
W2 = 1

# B  The ambient bundle H^4 with the move as transition, real rank 16: w = (1+a)^(4 s), s the number of reversed quaternionic axes.
def w(n, d):
    return comb(n, d) % 2


for name, s in (('ordinary', 0), ('rotated', 1)):
    # 2P-1 is an isomorphism of E with E times the sign line: (1+a)^(4s) = (1+a)^(16-4s)
    forced = [d for d in range(1, 17) if w(4 * s, d) != w(16 - 4 * s, d)]
    print(f'      {name}: powers of a that this forces to vanish: {forced}')
    ok(f'{name}: a^4 is not forced to vanish', 4 not in forced)
    ok(f'{name}: a^8 is {"not " if s == 0 else ""}forced to vanish', (8 in forced) == (s == 1))

# On the ordinary half a^5 is seen by a five-sphere of planes; antipodes are partners.
for _ in range(200):
    v = rng.normal(size=6); v /= np.linalg.norm(v)
    q = sum(v[1 + a] * UNITS[a] for a in range(4))
    h = np.block([[v[0] * I2, q], [q.conj().T, -v[0] * I2]])
    D = np.block([[h, v[5] * np.eye(4)], [v[5] * np.eye(4), -h]])
    assert np.allclose(D @ D, E) and abs(np.trace(D)) < 1e-12
ok('five-sphere of planes on the ordinary half, 200 points', True)

# C  Particle signs: product of m Clifford matrices squares to (-1)^(m(m-1)/2) times (+1)^m
s1, s2, s3 = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
gam = []
for j in range(5):
    for s in (s1, s2):
        m = np.array([[1]])
        for i in range(5):
            m = np.kron(m, s3 if i < j else s if i == j else np.eye(2))
        gam.append(m)
allowed = []
for m in range(0, 11, 2):
    p = np.eye(32, dtype=complex)
    for g in gam[:m]:
        p = p @ g
    sq = p @ p
    if np.allclose(sq, np.eye(32)): allowed.append(m)
    else: assert np.allclose(sq, -np.eye(32))
ok(f'numbers of flips whose lift squares to one: {allowed}', allowed == [0, 4, 8])

# D  Degree four. Everything is modulo two there, H^4 = Z2, and q1 reduces to w4 for a spin bundle.
two_u = W2 * W2 % 2                     # w4(U+U) = w2(U)^2
rows = {}
for m in allowed:
    wm = w(m, 4)
    rows[m] = ((two_u + wm) % 2, wm)
    print(f'      {m} flips: sum {rows[m][0]}/2, difference {rows[m][1]}/2')
ok('sum rule leaves only 4', [m for m in allowed if rows[m][0] == 0] == [4])
ok('difference rule leaves 0 and 8', [m for m in allowed if rows[m][1] == 0] == [0, 8])
energy_order = [0, 8, 4]                 # from check_loop_energy.py
print('      cheapest loop that each rule leaves:', {'no rule': energy_order[0],
      'sum': next(m for m in energy_order if rows[m][0] == 0), 'difference': next(m for m in energy_order if rows[m][1] == 0)})
print('ALL PASS')
