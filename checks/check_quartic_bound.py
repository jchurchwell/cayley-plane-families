"""Appendix G: the bound (G.1) on random and structured curvatures and on the canonical curvature (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, itertools, sys
from clifford16 import *
rng=np.random.default_rng(11)
prs=list(itertools.combinations(range(16),2)); gp=list(itertools.combinations(range(9),2)); quads=list(itertools.combinations(range(16),4))
qi={q:k for k,q in enumerate(quads)}
sub=plus; G=np.array([(c[i]@c[j])[np.ix_(sub,sub)] for i,j in prs])
# wedge table: 2-form x 2-form -> 4-form
W=[]
for (a,(i,j)) in enumerate(prs):
    for (b,(k,l)) in enumerate(prs):
        if len({i,j,k,l})==4:
            seq=[i,j,k,l]; inv=sum(seq[x]>seq[y] for x in range(4) for y in range(x+1,4)); W.append((qi[tuple(sorted(seq))],a,b,(-1)**inv))
W=np.array(W); wq,wa,wb,ws=W.T
def full(F):   # F (120,36) -> (120,9,9)
    X=np.zeros((120,9,9));
    for k,(a,b) in enumerate(gp): X[:,a,b]=F[:,k]; X[:,b,a]=-F[:,k]
    return X
def h2(X):
    s=0
    for a in range(9):
        for b in range(a,9):
            v=np.zeros(1820); pr=np.einsum('nc,nc->n',X[wa,a,:],X[wb,:,b]); np.add.at(v,wq,ws*pr); s+=(v@v)*(1 if a==b else 2)
    return s
def Kmat(X): return np.einsum('nij,nab->iajb',G,X,optimize=True).reshape(1152,1152)
def data(F):
    X=full(F); f2=(X**2).sum(); h=np.sqrt(h2(X)); e=np.linalg.eigvalsh(Kmat(X)); return f2,h,e[0],e[-1]
rows=[]
def rec(kind,F):
    f2,h,lo,hi=data(F); k=max(-lo,hi); rows.append((kind,h/f2,k*k/f2,8/9*(1+np.sqrt(252)*h/f2),lo,hi,f2,h)); return rows[-1]
def show(q): print('%-34s h/f^2=%.6f  k^2/f^2=%.6f  (G.1) right side=%.6f  holds:%s'%(q[0],q[1],q[2],q[3],q[2]<=q[3]+1e-9),flush=True)
I=lambda i,j: prs.index((i,j)); A=lambda a,b: gp.index((a,b))
F=np.zeros((120,36));
for a,b in gp: F[I(a,b),A(a,b)]=1
show(rec('e_a^e_b on nine directions',F))
for m in (2,3,5,7):
    F=np.zeros((120,36))
    for a,b in itertools.combinations(range(m),2): F[I(a,b),A(a,b)]=1
    show(rec('e_a^e_b, rank %d'%m,F))
F=np.zeros((120,36));
for k in range(8): F[I(2*k,2*k+1),A(0,1)]=1
show(rec('eight planes, one gauge plane',F))
for s in (1,2,4):
    F=np.zeros((120,36))
    for k in range(s): F[I(2*k,2*k+1),A(0,1)]=1
    show(rec('%d planes, one gauge plane'%s,F))
# canonical curvature: F_ij^{ab} proportional to <e_i, P_a P_b e_j> on the tangent space R^16
F=np.array([[ (P[a]@P[b])[i,j] for a,b in gp] for i,j in prs]); X=full(F); lam=np.sqrt(2304/(X**2).sum()); F=F*lam
q=rec('canonical',F); show(q); print('   canonical: factor',lam,' f^2=',q[6],' h^2=',q[7]**2,' lowest and highest eigenvalue of K_V',q[4],q[5],' scalar R/4=144')
for t in range(6): show(rec('random',rng.standard_normal((120,36))))
for t in range(4):
    F=np.outer(rng.standard_normal(120),rng.standard_normal(36)); show(rec('random, rank one tensor',F))
for t in range(4):
    v=rng.standard_normal((16,9)); F=np.array([[v[i,a]*v[j,b]-v[j,a]*v[i,b] for a,b in gp] for i,j in prs]); show(rec('random simple v_a^v_b',F))
print('largest ratio left/right of (G.1):',max(q[2]/q[3] for q in rows))
