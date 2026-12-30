"""Appendix F.2: exact verification of the identity (F.2) with fourteen squares, of (F.3), (F.4) and of Table 21.
Integers and fractions only."""
from fractions import Fraction as Fr
from itertools import combinations, permutations
from math import comb, gcd
from collections import defaultdict
def C(n,k): return comb(n,k) if 0<=k<=n else 0
def K(n,k,j): return sum((-1)**d*C(j,d)*C(n-j,k-d) for d in range(0,j+1))
NT,NG=16,9
grades=[(a,p) for a in range(0,17,2) for p in range(0,9,2) if (a+p)%4==0]
# --- brute-force tests of the two counting formulas on small spaces
def h(A,r):
    v=1
    for q in range(r): v*=((2*q in A)-(2*q+1 in A))
    return v
bad=0; n=0
for N in (5,6,7):
    subs=[[set(c) for c in combinations(range(N),a)] for a in range(N+1)]
    for a in range(N+1):
        for b in range(N+1):
            for r in range(0,3):
                acc=defaultdict(int)
                for A in subs[a]:
                    for B in subs[b]: acc[len(A&B)]+=h(A,r)*h(B,r)
                for i in range(0,min(a,b)+1):
                    f=2**r*C(N-2*r,a-r)*sum((-1)**d*C(r,d)*C(a-r,i-r+d)*C(N-a-r,b-i-d) for d in range(r+1)) if a>=r else 0
                    n+=1; bad+= f!=acc[i]
            for c in range(N+1):
                for l in range(max(0,a+c-N),min(a,c)+1):
                    A=set(range(a)); Cc=set(range(l))|set(range(a,a+c-l))
                    acc=defaultdict(int)
                    for B in subs[b]: acc[len(A&B)]+=(-1)**len(B&Cc)
                    for i in range(max(0,a+b-N),min(a,b)+1):
                        n+=1; bad+= acc[i]!=K(a,i,l)*K(N-a,b-i,c-l)
print('brute force tests of (F.4) and the signed count: cases',n,'failures',bad)
# --- orbit variables: triples of grades (A,B,A^B), up to permutation and complementing an even number of tangent entries
def canon(t):
    best=None
    for flips in ((0,0,0),(1,1,0),(1,0,1),(0,1,1)):
        u=[((NT-a) if f else a,p) for (a,p),f in zip(t,flips)]
        for q in permutations(u):
            if best is None or q<best: best=q
    return best
def triple(a,b,i,p,q,j): return ((a,p),(b,q),(a+b-2*i,p+q-2*j))
orb={}
def var(t):
    c=canon(t); return orb.setdefault(c,len(orb))
rows=[]; seen=set(); nrow=0
allpairs=[]
for (a,p) in grades:
    for (b,q) in grades:
        for i in range(max(0,a+b-NT),min(a,b)+1):
            for j in range(max(0,p+q-NG),min(p,q)+1):
                if (i+j)%2==0: allpairs.append((a,p,b,q,i,j)); var(triple(a,b,i,p,q,j))
print('orbit variables:',len(orb),'(paper 133)')
def relation(a,p,c,s,l,m):   # A=(a,p), C=(c,s), |I_A n I_C|=l, |J_A n J_C|=m
    row=defaultdict(int); row[var(triple(a,c,l,p,s,m))]+=4096
    for (b,q) in grades:
        for i in range(max(0,a+b-NT),min(a,b)+1):
            kt=K(a,i,l)*K(NT-a,b-i,c-l)
            if kt==0: continue
            for j in range(max(0,p+q-NG),min(p,q)+1):
                if (i+j)%2: continue
                kg=K(p,j,m)*K(NG-p,q-j,s-m)
                if kg: row[var(triple(a,b,i,p,q,j))]-=kt*kg
    return row
rel=[]
for (a,p,c,s,l,m) in allpairs:
    if a<=8 and c<=8: rel.append(relation(a,p,c,s,l,m))
print('relations with tangent sizes <=8:',len(rel),'(paper 647)')
# --- squares
names={'A':(0,4),'B':(0,8),'D':(2,2),'H':(2,6),'J':(4,0),'Z':(0,0)}
T=[((0,0),{'A':1,'B':-2},24481244942),((0,1),{'A':1,'B':-2},48246202134),((0,1),{'A':1,'D':-2},26727875190),
((0,1),{'A':1,'H':-1},4501713924),((0,1),{'B':2,'D':-1},21987915984),((0,2),{'A':2,'D':-1},179091630585),
((0,3),{'A':2,'H':-1},40214401290),((1,1),{'H':1},67334409000),((1,2),{'D':1},38769944369310),((1,3),{'H':1},255727489500),
((0,0),{'D':1,'Z':-36},23190949456),((0,0),{'D':2,'A':1,'Z':-72},1429646194),((0,0),{'D':2,'B':1,'Z':-72},266452888),
((0,0),{'J':1,'D':2,'Z':-79},382039200)]
DEN=1148739092424
def pairsum(N,r,a,b,i):
    if a<r or b<r: return 0
    return 2**r*C(N-2*r,a-r)*sum((-1)**d*C(r,d)*C(a-r,i-r+d)*C(N-a-r,b-i-d) for d in range(r+1))
def square(rs,vec):
    r,s=rs; row=defaultdict(int)
    for x,cx in vec.items():
        a,p=names[x]
        for y_,cy in vec.items():
            b,q=names[y_]
            for i in range(max(0,a+b-NT),min(a,b)+1):
                pt=pairsum(NT,r,a,b,i)
                if not pt: continue
                for j in range(max(0,p+q-NG),min(p,q)+1):
                    if (i+j)%2: continue
                    pg=pairsum(NG,s,p,q,j)
                    if pg: row[var(triple(a,b,i,p,q,j))]+=cx*cy*pt*pg
    return row
sq=[square(rs,v) for rs,v,_ in T]
n=len(orb)
def reduce_(row,piv,tag):
    row=list(row); tag=list(tag)
    for c,(pr,pt) in piv.items():
        if row[c]!=0:
            f=row[c]
            row=[x-f*y for x,y in zip(row,pr)]; tag=[x-f*y for x,y in zip(tag,pt)]
    return row,tag
def rank_basis(rows,tags,piv):
    indep=0
    for row,tag in zip(rows,tags):
        row,tag=reduce_(row,piv,tag)
        c=next((k for k,x in enumerate(row) if x!=0),None)
        if c is None: continue
        f=row[c]; row=[x/f for x in row]; tag=[x/f for x in tag]
        piv[c]=(row,tag); indep+=1
        # keep previous pivots untouched: order matters, reduce_ goes in insertion order, so back-substitute
        for k in list(piv):
            if k!=c and piv[k][0][c]!=0:
                g=piv[k][0][c]; piv[k]=([x-g*y for x,y in zip(piv[k][0],row)],[x-g*y for x,y in zip(piv[k][1],tag)])
    return indep
dense=lambda d:[Fr(d.get(k,0)) for k in range(n)]
piv={}
z14=[Fr(0)]*14
print('rank of the relations:',rank_basis([dense(x) for x in rel],[z14]*len(rel),piv),'(paper 118); number of unknowns',n)
print('independent squares modulo the relations:',rank_basis([dense(x) for x in sq],[[Fr(int(k==l)) for k in range(14)] for l in range(14)],piv))
obj=defaultdict(int); obj[var(((0,0),(0,0),(0,0)))]+=36; obj[var(((0,0),(2,2),(2,2)))]-=comb(16,2)*comb(9,2)
row,tag=reduce_(dense(obj),piv,z14)
print('objective: leftover nonzero entries',sum(x!=0 for x in row))
w=[-x for x in tag]
ok=True
for l,(x,(rs,v,nl)) in enumerate(zip(w,T),1):
    same=(x==Fr(nl,DEN)); ok&=same
    print(' l=%2d (r,s)=%s  weight*%d = %s   paper %d  %s'%(l,rs,DEN,x*DEN,nl,'same' if same else 'DIFFERENT'))
den=1
for x in w: den=den*x.denominator//gcd(den,x.denominator)
print('least common denominator of the weights:',den,'; all positive:',all(x>0 for x in w),'; all equal to Table 21:',ok)
# direct check: with Table 21 weights the identity is in the row space
chk=[a-sum(Fr(T[l][2],DEN)*Fr(sq[l].get(k,0)) for l in range(14)) for k,a in enumerate(dense(obj))]
piv2={}; rank_basis([dense(x) for x in rel],[z14]*len(rel),piv2)
print('Table 21 identity modulo relations, leftover entries:',sum(x!=0 for x in reduce_(chk,piv2,z14)[0]))
print('4320 =',comb(16,2)*comb(9,2),' 2^14*2^8 = 2048^2:',2**22==2048**2)
