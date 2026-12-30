"""Appendix A.4: the added content is the only one built from singlets, B and its two-index tensors (exact).
Appendix A.1: the spectrum of a Dirac operator twisted by a real bundle in dimension 5 = 21 mod 8 is symmetric, with a
complex bundle as control (FP64, on a small torus)."""
import os
os.environ['OMP_NUM_THREADS']='2'
import itertools, math, random
from fractions import Fraction as F
import numpy as np
random.seed(2)
def el(ws,k): # multiset weights as numbers -> list of subset sums
    return [sum(c) for c in itertools.combinations(ws,k)]
def density_moments(ws): return [len(ws),sum(w**2 for w in ws),sum(w**4 for w in ws)]
# conditions for a one-bundle virtual representation of rank d: rank, sum w^2, sum w^4 vanish for every root choice
def table(d):
    rows=[]
    for _ in range(4):
        r=[random.randint(1,9) for _ in range(d//2)]; B=[s*x for x in r for s in (1,-1)]
        m1=B; s=lambda k: sum(w**k for w in B)
        # characters by power sums: L2 = (ch^2-ch(2))/2, S2 = (ch^2+ch(2))/2, L3 = (ch^3-3 ch ch(2)+2 ch(3))/6 ; moments by expansion
        L2=el(B,2); S2=L2+[2*w for w in B]; L3=el(B,3)
        rows.append([density_moments(x) for x in ([0],B,L2,S2,L3)])
    M=[]
    for q in rows:
        for k in range(3): M.append([F(v[k]) for v in q])
    return M
def nullspace(M):
    M=[r[:] for r in M]; n=len(M[0]); piv=[]; rk=0
    for c in range(n):
        p=next((i for i in range(rk,len(M)) if M[i][c]!=0),None)
        if p is None: continue
        M[rk],M[p]=M[p],M[rk]; M[rk]=[a/M[rk][c] for a in M[rk]]
        for i in range(len(M)):
            if i!=rk and M[i][c]!=0: f=M[i][c]; M[i]=[a-f*b for a,b in zip(M[i],M[rk])]
        piv.append(c); rk+=1
    out=[]
    for c in range(n):
        if c in piv: continue
        v=[F(0)]*n; v[c]=F(1)
        for i,p in enumerate(piv): v[p]=-M[i][c]
        l=math.lcm(*[x.denominator for x in v]); v=[int(x*l) for x in v]; g=math.gcd(*v); out.append([x//g for x in v])
    return out
for d in (20,26): print('rank',d,': anomaly-free virtual content in (1, B, L2 B, S2 B, L3 B):',nullspace(table(d)))
# (b) twisted Dirac operator on T^5, modes |k_i|<=1, spinor 4, real SO(3) bundle against a complex U(3) one
X=np.array([[0,1],[1,0]],complex); Y=np.array([[0,-1j],[1j,0]]); Z=np.diag([1,-1]).astype(complex); I=np.eye(2)
gam=[np.kron(X,I),np.kron(Y,I),np.kron(Z,X),np.kron(Z,Y),np.kron(Z,Z)]
modes=list(itertools.product((-1,0,1),repeat=5)); ix={k:i for i,k in enumerate(modes)}; m=3; n=len(modes)
rng=np.random.default_rng(4)
def dirac(real):
    D=np.zeros((n*4*m,n*4*m),complex)
    for k,i in ix.items():
        D[i*4*m:(i+1)*4*m,i*4*m:(i+1)*4*m]=np.kron(sum(k[a]*gam[a] for a in range(5)),np.eye(m))
    # connection A_a = sum over a few wave vectors; hermitian i*A
    for q in [(1,0,0,0,0),(0,1,0,0,0),(0,0,1,0,0),(0,0,0,1,0),(0,0,0,0,1),(1,1,0,0,0),(0,0,1,1,0),(0,0,0,0,0)]:
        for a in range(5):
            if real:   # i times (real antisymmetric function): coefficient at -q is minus-conjugate structure
                c=rng.normal(size=(m,m))+1j*rng.normal(size=(m,m)); c=c-c.T
                if q==(0,)*5: c=c.real.astype(complex)
                H=1j*c*0.5; Hm=1j*c.conj()*0.5         # field = sum c e^{iqx}+cbar e^{-iqx}, real antisymmetric
            else:
                H=0.5*(rng.normal(size=(m,m))+1j*rng.normal(size=(m,m))); Hm=H.conj().T
                if q==(0,)*5: H=(H+Hm)/2; Hm=H
            for k,i in ix.items():
                for s,M in ((1,H),(-1,Hm)):
                    if q==(0,)*5 and s==-1: continue
                    l=tuple(x+s*y for x,y in zip(k,q))
                    if l in ix:
                        j=ix[l]; D[j*4*m:(j+1)*4*m,i*4*m:(i+1)*4*m]+=np.kron(gam[a],M)
    assert np.abs(D-D.conj().T).max()<1e-12
    return D
for real in (True,False):
    w=np.linalg.eigvalsh(dirac(real)); w.sort()
    print('real SO(3) bundle' if real else 'control: complex U(3) bundle','size',len(w),'largest |w_i + w_(n-i)| =',np.abs(w+w[::-1]).max(),' smallest |w| =',np.abs(w).min(),' count + minus count - =',int((w>0).sum()-(w<0).sum()))
