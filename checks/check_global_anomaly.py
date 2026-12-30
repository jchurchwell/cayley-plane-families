"""Appendix A.1: branching of the half-spinor of Spin(26), form degrees, real and quaternionic structures.
Exact, by weights and Pauli strings."""
from itertools import product
from collections import Counter
from fractions import Fraction as F
import csv
# --- branching -------------------------------------------------------------
sp9=[tuple(F(s,2) for s in sg) for sg in product((1,-1),repeat=4)]            # 16 weights of S
pos=[w for w in sp9 if w>tuple([F(0)]*4)]; assert len(pos)==8                    # 8 rotation planes of the real 16
def half(parity):
    c=Counter()
    for sg in product((1,-1),repeat=8):
        if (sg.count(-1)%2)==parity: c[tuple(sum(s*w[i] for s,w in zip(sg,pos))/2 for i in range(4))]+=1
    return c
def e(i,s): return tuple(F(s) if k==i else F(0) for k in range(4))
vec=[e(i,s) for i in range(4) for s in (1,-1)]+[tuple([F(0)]*4)]
add=lambda a,b: tuple(x+y for x,y in zip(a,b)); z=tuple([F(0)]*4)
r44=Counter(add(vec[i],vec[k]) for i in range(9) for k in range(i,9)); r44[z]-=1
r84=Counter(add(add(vec[i],vec[k]),vec[l]) for i in range(9) for k in range(i+1,9) for l in range(k+1,9))
r128=Counter(add(v,s) for v in vec for s in sp9); r128.subtract(Counter(sp9)); r128+=Counter()
h=[half(0),half(1)]; s=[r44+r84,r128]
k=0 if h[0]==s[0] else 1
print('dims',sum(r44.values()),sum(r84.values()),sum(r128.values()),'| half-spinor of Spin(16) = 44+84:',h[k]==s[0],', the other = 128:',h[1-k]==s[1])
print('dimension of the half-spinor of Spin(26):',(44+84)*16+128*16,'= 2^12 =',2**12)
for s1,s2,s3 in product((1,-1),repeat=3): print('signs',(s1,s2,s3),'signed dimension',44*s1+84*s2+128*s3)
# --- Clifford structures: Pauli strings (x,z,phase i^k), hermitian generators ---
def mul(a,b): # (x,z,k): i^k X^x Z^z
    return (a[0]^b[0],a[1]^b[1],(a[2]+b[2]+2*bin(a[1]&b[0]).count('1'))%4)
def conj(a): return (a[0],a[1],(-a[2])%4)
def gens(n):
    m=n//2; g=[]
    for i in range(m):
        low=(1<<i)-1
        g.append(((1<<i),low,0)); g.append(((1<<i),low|(1<<i),1))   # X_i Z_<i , Y_i Z_<i
    if n%2: g.append((0,(1<<m)-1,0))
    return g
def structure(n):
    g=gens(n)
    for i,a in enumerate(g):
        assert mul(a,a)==(0,0,0)
        for b in g[:i]: assert (mul(a,b)[2]-mul(b,a)[2])%4==2
    res=[]
    # J = C o conj, C a product of a subset; J gamma J^-1 = s gamma for all: C conj(gamma) = s gamma C
    for want in (0,2):
        im=[a for a in g if conj(a)!=a]; re=[a for a in g if conj(a)==a]
        for sel in (im,re):
            C=(0,0,0)
            for a in sel: C=mul(C,a)
            if all((mul(C,conj(a))[2]-mul(a,C)[2])%4==want for a in g):
                sq=mul(C,conj(C)); assert sq[0]==sq[1]==0
                r=(('commutes' if want==0 else 'anticommutes'),{0:1,2:-1}[(sq[2])%4])
                if r not in res: res.append(r)
    return res   # relation to hermitian gamma, sign of J^2
rows=[]
for n in range(1,27):
    for rel,sq in structure(n):
        cl={'commutes':'anticommutes','anticommutes':'commutes'}[rel]     # c = i gamma, c^2=-1, J i = -i J
        rows.append((n,n%8,sq,'real' if sq==1 else 'quaternionic',cl))
for r in rows:
    if r[0] in (1,3,5,7,9,13,17,21,25): print('dimension',r[0],'mod 8 =',r[1],'J^2 =',r[2],r[3],'; with c(v)^2=-|v|^2 it',r[4],'with Clifford multiplication')
with open('data/spinor_structures.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['dimension','dimension_mod_8','square_of_structure','type','relation_to_clifford_multiplication_c_squared_minus_one']); w.writerows(rows)
# --- form degrees of ch(half spin) * Ahat --------------------------------
with open('data/anomaly_form_degrees.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['form_degree','even_product_cosh_times_Ahat_present','odd_product_sinh_times_Ahat_present'])
    for d in range(0,33,2): w.writerow([d,int(d%4==0),int(d>=26 and (d-26)%4==0)])
print('degree 22: even part present',22%4==0,', odd part present',22>=26)
