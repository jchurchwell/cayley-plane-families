"""Exact tests for the compact Cayley plane model. Python 3.10+, no dependencies.

All weight vectors below are in doubled orthonormal coordinates. We compute
both signs of the kernel by homogeneous Dirac induction. A second calculation
uses the isolated fixed points of a maximal torus to check the signed F4
character. The optional curvature calculation checks a stricter kinetic law.
Run without -O so that the consistency assertions are active.
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from math import prod

ZERO = (0, 0, 0, 0)
RHO_K = (7, 5, 3, 1)   # K = Spin(9)
RHO_G = (11, 5, 3, 1)  # G = F4
HALF = [(1,) + t for t in product((-1, 1), repeat=3)]
ROOT_K = [tuple(2 * (i == j) for i in range(4)) for j in range(4)]
ROOT_K += [tuple(2 * (i == j) + 2 * s * (i == k) for i in range(4))
           for j, k in combinations(range(4), 2) for s in (-1, 1)]
ROOT_G = ROOT_K + HALF
SIMPLE = [(0, 2, -2, 0), (0, 0, 2, -2), (0, 0, 0, 2), (1, -1, -1, -1)]


def add(x, y):
    return x[0]+y[0], x[1]+y[1], x[2]+y[2], x[3]+y[3]


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y))


def dot(a, b):
    return sum(i*j for i, j in zip(a, b))


def tensor(left, right):
    out = Counter()
    for x, m in left.items():
        for y, n in right.items():
            out[add(x, y)] += m*n
    return out


def dimension(shifted, rho, roots):
    ans = prod(Fraction(dot(shifted, a), dot(rho, a)) for a in roots)
    assert ans.denominator == 1
    return int(ans)


def decompose_k(char):
    """Apply the B4 alternating Weyl sum to a K character."""
    out = Counter()
    for w, m in char.items():
        x = add(w, RHO_K)
        z = list(map(abs, x))
        if 0 in z or len(set(z)) < 4:
            continue
        inversions = sum(z[i] < z[j] for i, j in combinations(range(4), 2))
        sign = (-1)**(sum(t < 0 for t in x) + inversions)
        out[sub(sorted(z, reverse=True), RHO_K)] += sign*m
    assert all(m >= 0 for m in out.values())
    assert sum(n * dimension(add(w, RHO_K), RHO_K, ROOT_K)
               for w, n in out.items()) == sum(char.values())
    return +out


def spin_character(signed=False):
    """Restrict the full Spin(16) spinor to K. Optionally use its supertrace."""
    char = Counter()
    for eps in product((-1, 1), repeat=len(HALF)):
        x = tuple(sum(e*w[i] for e, w in zip(eps, HALF)) for i in range(4))
        assert all(t % 2 == 0 for t in x)
        char[tuple(t//2 for t in x)] += prod(eps) if signed else 1
    return char


def reflect(x, a):
    q, rem = divmod(2*dot(x, a), dot(a, a))
    assert rem == 0
    return sub(x, tuple(q*k for k in a))


def fold_g(x):
    """Fold shifted weight into the dominant F4 chamber, tracking sign."""
    sign = 1
    while True:
        v = [dot(x, a) for a in SIMPLE]
        if 0 in v:
            return None
        if min(v) > 0:
            return sub(x, RHO_G), sign
        x = reflect(x, SIMPLE[v.index(min(v))])
        sign *= -1


def kernel(twisting_char):
    """Slebarski's formula, with total and first-factor grading separated."""
    signed_reps = Counter()
    total, active = Counter(), Counter()
    for w, n in decompose_k(twisting_char).items():
        result = fold_g(add(w, RHO_K))
        if result is None:
            continue
        high, spin_sign = result
        # The Spin(9) central element acts by -1 on half-integral weights.
        twist_sign = (-1)**w[0]
        sign = spin_sign*twist_sign
        size = dimension(add(high, RHO_G), RHO_G, ROOT_G)
        total[sign] += n*size
        active[spin_sign] += n*size
        signed_reps[high] += n*sign
    return total, active, signed_reps


def fixed_point_character(r):
    """Alternate route via the equivariant Lefschetz formula for r >= 2.

    The tangent determinant equals delta squared. Each fixed point
    contributes delta^(r-2), transported by the indicated Weyl coset.
    Signed multiplicities are compared as characters, not just dimensions.
    """
    assert r >= 2
    delta = spin_character(signed=True)
    weight_sum = Counter({ZERO: 1})
    for _ in range(r-2):
        weight_sum = tensor(weight_sum, delta)
    values = Counter()
    for x, n in weight_sum.items():
        for y in (x, reflect(x, SIMPLE[-1]), reflect(x, (1, 1, 1, 1))):
            values[y] += n
    for v, n in tuple(values.items()):
        assert all(values[reflect(v, a)] == n for a in SIMPLE)
    out = Counter()
    for w, n in values.items():
        result = fold_g(add(w, RHO_G))
        if result:
            high, sign = result
            out[high] += n*sign
    return out


def invariant_forms():
    """Direct verification of the degree distribution without spin induction."""
    weights = list(product((-1, 1), repeat=4))
    char = [Counter({ZERO: 1})] + [Counter() for _ in weights]
    for i, w in enumerate(weights):
        for j in range(i, -1, -1):
            for x, m in char[j].items():
                char[j+1][add(x, w)] += m
    return [decompose_k(c)[ZERO] for c in char]


def count_modes():
    assert tuple(sum(t)//2 for t in zip(*ROOT_G)) == RHO_G
    assert tuple(sum(t)//2 for t in zip(*ROOT_K)) == RHO_K
    sig = spin_character()
    assert sum(sig.values()) == 256
    signed = spin_character(signed=True)
    assert all(signed[w] == (-1)**w[0]*m for w, m in sig.items())
    print("Spin(9) constituents of one spin module:", sorted(
        dimension(add(w, RHO_K), RHO_K, ROOT_K) for w in decompose_k(sig).elements()))
    degrees = invariant_forms()
    print("Invariant forms by degree:", degrees)
    twist = Counter({ZERO: 1})
    print("r | total parity (+,-) | net | first spinor only (+,-) | parallel states")
    for r in range(1, 5):
        total, active, reps = kernel(twist)
        twist = tensor(twist, sig)
        parallel = decompose_k(twist)[ZERO]
        net = total[1]-total[-1]
        print(r, (total[1], total[-1]), net, (active[1], active[-1]), parallel, sep=" | ")
        assert total[1]+total[-1] == active[1]+active[-1]
        assert reps[ZERO] == parallel
        if r >= 2:
            assert reps == fixed_point_character(r)
        assert net == (sum(degrees) if r == 2 else 0)
        if r == 2:
            assert total[1] == sum(degrees[::2]) and total[-1] == sum(degrees[1::2])
    print("All dimension and equivariant index tests passed.")


N = 16
A = range(N)

def mul(a, b):
    return [[sum(u*v for u,v in zip(row,col)) for col in zip(*b)] for row in a]


def cayley_curvature():
    """Real symmetric 16x16 Clifford matrices via left octonion multiplication."""
    fano = [(1,2,3), (1,4,5), (1,7,6), (2,4,6), (2,5,7), (3,4,7), (3,6,5)]
    octs = range(8)
    times = {(j,0):(1,j) for j in octs}
    for j in octs:
        times[0,j] = (1,j)
        if j:
            times[j,j] = (-1,0)
    for i,j,k in fano:
        for a,b,c in ((i,j,k),(j,k,i),(k,i,j)):
            times[a,b] = (1,c)
            times[b,a] = (-1,c)
    P = [[[int(i==j)*(1 if i<8 else -1) for j in A] for i in A]]
    for i in octs:
        m = [[0]*N for _ in A]
        for j in octs:
            s,k = times[i,j]
            m[k][j+8] = m[j+8][k] = s
        P.append(m)
    for i,j in product(range(len(P)),repeat=2):
        xy = mul(P[i],P[j])
        assert all(xy[a][b]+xy[b][a] == 2*(a==b)*(i==j) for a,b in product(A,repeat=2))
    matrices = [mul(x,y) for x,y in combinations(P,2)]
    # Each skew generator is a signed permutation. Sum outer products exactly.
    R = Counter()
    for m in matrices:
        assert all(m[a][b] == -m[b][a] for a,b in product(A,repeat=2))
        nz = [(a,b,m[a][b]) for a,b in product(A,repeat=2) if m[a][b]]
        for a,b,s in nz:
            for c,d,t in nz:
                R[a,b,c,d] += s*t
    R = Counter({k:v for k,v in R.items() if v})
    for a,b,c,d in product(A,repeat=4):
        assert R[a,b,c,d] == R[c,d,a,b] == -R[b,a,c,d] == -R[a,b,d,c]
        assert R[a,b,c,d]+R[a,c,d,b]+R[a,d,b,c] == 0
    ric = [[sum(R[a,b,a,d] for a in A) for d in A] for b in A]
    assert all(ric[b][d] == (b==d)*ric[0][0] for b,d in product(A,repeat=2))
    print("Ricci eigenvalue, scalar curvature, |R|^2:",ric[0][0],
          sum(ric[i][i] for i in A),sum(t*t for t in R.values()))
    return R


def blade(word):
    """Reduce a Clifford word to sign and support with gamma_i^2=1."""
    bits, sign = 0, 1
    for j in word:
        if (bits >> (j+1)).bit_count() % 2:
            sign = -sign
        bits ^= 1 << j
    return sign, bits


def mixed(R, r):
    # 4 times the mixed anticommutator, up to curvature sign convention.
    polynomial = Counter()
    for (a,b,c,d), z in R.items():
        for i in range(r):
            s, bitmask = blade((a,N+b,N*i+c,N*i+d))
            polynomial[bitmask] += s*z
    polynomial = {w:c for w,c in polynomial.items() if c}
    # Clifford monomials are orthogonal in the normalized matrix trace.
    norm2 = Fraction(sum(x*x for x in polynomial.values()),16)
    print("r =",r,"  nonzero Clifford monomials =",len(polynomial),"  normalized squared norm =",norm2)
    assert all(w.bit_count()==4 and w >> (2*N) for w in polynomial)
    assert norm2 == Fraction((r-2)*sum(x*x for x in R.values()),8)

if __name__ == "__main__":
    count_modes()
    print("Independent curvature test")
    curvature = cayley_curvature()
    for count in range(2, 7):
        mixed(curvature, count)
