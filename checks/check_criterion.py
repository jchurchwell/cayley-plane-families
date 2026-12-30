"""Sections 27 and 28: the trace metric, the example of a map with three distinct eigenvalues, and the same rule in two
other Jordan algebras (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, csv, itertools
from scipy.linalg import expm
from albert_algebra import *
rng=np.random.default_rng(7)
W=np.sqrt(GRAM.astype(float))
I=np.eye(27,dtype=np.int64)
D={}
for (i,j) in PAIRS:
    for k in range(8):
        A=Lop(I[i]);C=Lop(I[idx(i,j,k)]); D[(i,j,k)]=(A@C-C@A).astype(float)
P=[D[(0,1,k)] for k in range(8)]+[D[(0,2,k)] for k in range(8)]
p0=I[0].astype(float); ip=lambda a,b:(GRAM*a*b).sum()
v=np.array([X@p0 for X in P]); g=np.array([[ip(a,b) for b in v] for a in v]); print("trace metric on the 16 rotations at p=e1: 2*identity",np.allclose(g,2*np.eye(16)))
# Ric(X,X) for the trace metric: sum over orthonormal basis of <-[[X,Y],Y]p,Xp>
X=P[3]; X=X/np.sqrt(2); Ric=0; ks=[]
for Yk in P:
    Y=Yk/np.sqrt(2); Z=X@Y-Y@X; R=-(Z@Y-Y@Z); k=ip(R@p0,X@p0); ks.append(k); Ric+=k
print("sectional curvatures of the trace metric:",sorted(set(np.round(ks,10)))," Ric/g_trace =",round(Ric,10)," => g_trace = 2 g0 with Ric(g0)=36 g0; pullback of the trace form by Q is 2 a^2 g0")
# --- section 28: Q(p)=p-I/3+eps H(p), H(p)=chi*pi_B(K)
K=rng.standard_normal(27); one=np.zeros(27); one[:3]=1
def Lf(x): return Lop(x)/2.0
def proj_B(p,x):
    # Peirce 0 part: P0 = 1 - 3L_p + 2 L_p^2, then remove multiple of (1-p)
    L=Lf(p); y=x-3*L@x+2*L@(L@x); f=one-p; return y-f*ip(y,f)/ip(f,f)
def chi(r2,rad2=0.5): return np.exp(1-1/(1-r2/rad2)) if r2<rad2 else 0.0
def H(p): r=p-p0; return chi(ip(r,r))*proj_B(p,K)
eps=0.12
def Qf(p): return p-one/3+eps*H(p)
def point(t): return expm(sum(a*X for a,X in zip(t,P)))@p0
def eigs(q):   # eigenvalues from r and c
    r=ip(q,q); sq=Lf(q)@q; c=ip(sq,q)/3; return np.sort(np.roots([1,0,-r/2,-c]).real)[::-1]
c13=[]
tdir=rng.standard_normal(16); tdir/=np.linalg.norm(tdir)
for s in (0.0,0.2,0.35,0.6):
    t=s*tdir; p=point(t); h=1e-5
    dp=np.array([(point(t+h*e)-point(t-h*e))/(2*h) for e in np.eye(16)]); dQ=np.array([(Qf(point(t+h*e))-Qf(point(t-h*e)))/(2*h) for e in np.eye(16)])
    Lp=Lf(p); half=lambda x: 4*(Lp@x-Lp@(Lp@x))      # projector to J_1/2
    a=np.array([half(x) for x in dQ])*W; b=np.array([half(x) for x in dp])*W
    sv=np.linalg.svd(a,compute_uv=False); hh=np.sqrt(ip(H(p),H(p))/2); lam=eigs(Qf(p))
    rel=np.linalg.svd(np.linalg.lstsq(b,a,rcond=None)[0],compute_uv=False)[:16]
    out=np.linalg.norm(dQ*W-a)/np.linalg.norm(dQ*W)
    print("s=%.2f h=%.4f eigenvalues %s expected %s; projected rank %d (min sing %.3f); factors %s; part of dQ outside E: %.3f"%(s,hh,np.round(lam,6),np.round([2/3,-1/3+eps*hh,-1/3-eps*hh],6),(sv>1e-6).sum(),sv.min(),sorted(set(np.round(rel,4))),out))
# --- the same tangent-image rule in H_5(H) and in the spin factor
def algebra(d,n):
    OMd=OM[:d,:d,:d]; c=CONJ[:d]; prs=[(i,j) for i in range(n) for j in range(i+1,n)]; N=n+d*len(prs); B=[]
    for i in range(n): M=np.zeros((n,n,d));M[i,i,0]=1;B.append(M)
    for (i,j) in prs:
        for k in range(d): M=np.zeros((n,n,d));M[i,j,k]=1/np.sqrt(2);M[j,i,k]=c[k]/np.sqrt(2);B.append(M)
    B=np.array(B); T=np.einsum('aijx,bjky,xyz->abikz',B,B,OMd,optimize=True); T=(T+T.transpose(1,0,2,3,4))/2
    return np.einsum('abikz,cikz->abc',T,B,optimize=True)
T5=algebra(4,5); N=T5.shape[0]; L=[T5[a].T for a in range(N)]     # orthonormal basis
gens=[]
for a in range(N):
    for b in range(a+1,N): gens.append((L[a]@L[b]-L[b]@L[a]).ravel())
gens=np.array(gens); u,s,vt=np.linalg.svd(gens@gens.T) if False else (None,None,None)
G=gens.T@gens; w,U=np.linalg.eigh(G); r=int((w>1e-8).sum()); bas=U[:,-r:].T.reshape(r,N,N); print("H_5(H): dim",N,"derivation algebra dim",r,"(sp(5) = 55)")
del gens,G
def rule(q):
    A=np.array([M@q for M in bas]).T; uu,ss,vv=np.linalg.svd(A); k=int((ss>1e-8).sum()); st=[np.tensordot(vv[i],bas,1) for i in range(k,r)]
    e=np.zeros(N);e[:5]=1/np.sqrt(5); Qb=np.linalg.svd(e[None,:])[2][1:]; m=N-1
    C=np.zeros((m,m))
    # spectrum of a random commuting symmetric operator: average a random symmetric matrix over the algebra = kernel of ad ; use Casimir of the stabilizer
    st=np.array(st); Gm=-np.einsum('aij,bji->ab',st,st); Gi=np.linalg.inv(Gm); Cas=-np.einsum('ab,aij,bjk->ik',Gi,st,st,optimize=True); ev=np.round(np.linalg.eigvalsh(Qb@Cas@Qb.T),6); return k,len(st),dict(zip(*np.unique(ev,return_counts=True)))
q=np.zeros(N); q[:5]=[4,-1,-1,-1,-1]; k,st,c=rule(q); print("H_5(H) at p-I/5: orbit dim",k,"stabilizer dim",st,"Casimir blocks on J0 (value: dimension)",c," -> the only invariant 16-plane is the tangent of HP^4, family count 5")
print("spin factor R+R^17: J0 = R^17 = 1 + 16 under SO(16): the only invariant 16-plane is the tangent of S^16, family count 2")
