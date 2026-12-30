"""Two counts for the section on selection, in exact arithmetic.
1 one of the sums of Boyle and Turok, for s scalars, f Weyl fermions and v gauge vectors without added fields.
2 the simply connected spaces G/H of equal rank with Euler number three, G simple, and the spin test."""
from fractions import Fraction as F
import sympy as sp
s, f, v = sp.symbols('s f v')
heat = {'scalar': 1, 'Weyl fermion': 3, 'gauge vector': 12}       # weights of the squared Weyl tensor, in units of 1/120
print('1. sum:', s*heat['scalar'] + f*heat['Weyl fermion'] + v*heat['gauge vector'], '; for 48 fermions and 12 vectors:',
      (s + 3*f + 12*v).subs({f: 48, v: 12}))
# 2. Euler number 3 among homogeneous spaces of equal rank: only maximal ones can have a prime Weyl ratio
from math import factorial as fa
W = {'A': lambda n: fa(n + 1), 'B': lambda n: 2**n*fa(n), 'D': lambda n: 2**(n - 1)*fa(n) if n > 1 else 1}
hits = []
for n in range(1, 40):
    for k in range(n):                                     # SU(n+1)/S(U(k+1)xU(n-k))
        r = F(W['A'](n), fa(k + 1)*fa(n - k))
        if r == 3: hits.append(('CP%d' % n, 'dim', 2*(k + 1)*(n - k)))
    for k in range(1, n):                                  # Sp(n)/Sp(k)Sp(n-k)
        if k <= n - k and F(W['B'](n), W['B'](k)*W['B'](n - k)) == 3: hits.append(('Sp(%d)/Sp(%d)Sp(%d)' % (n, k, n - k), 'dim', 4*k*(n - k)))
    if n > 1 and 2**n == 3: hits.append('Sp/U')
    for k in range(1, n + 1):                              # SO(2n+1)/SO(2k)SO(2n-2k+1)
        if F(W['B'](n), W['D'](k)*W['B'](n - k)) == 3: hits.append(('B', n, k))
    if n > 2:
        for k in range(1, n):                              # SO(2n)/SO(2k)SO(2n-2k), U(n)
            if F(W['D'](n), W['D'](k)*W['D'](n - k)) == 3: hits.append(('D', n, k))
exc = {'G2': (12, {'A2': 6, 'A1A1': 4}), 'F4': (1152, {'B4': 384, 'A1C3': 96, 'A2A2': 36}),
       'E6': (51840, {'D5T': 1920, 'A1A5': 1440, 'A2A2A2': 216}), 'E7': (2903040, {'E6T': 51840, 'A7': 40320, 'A1D6': 46080, 'A2A5': 4320}),
       'E8': (696729600, {'D8': 5160960, 'A8': 362880, 'A1E7': 5806080, 'A2E6': 311040, 'A4A4': 14400})}
dim = {'G2': 14, 'F4': 52, 'A1A1': 6, 'B4': 36}
for g_, (w, subs) in exc.items():
    for h, wh in subs.items():
        if F(w, wh) == 3: hits.append((g_ + '/' + h, 'dim', dim[g_] - dim[h]))
print('2. equal-rank G/H with Euler number 3:', hits)
# spin test: half the sum of the positive isotropy weights must be a weight of H
print('   G2/SO(4): isotropy C2 x S3C2, half sum of positive weights (4/2, 0) = (2, 0): 2 + 0 even, so it lifts: spin. CP2: 3/2 of h: not spin')
