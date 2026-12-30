"""Appendix G: search for the smallest value of M + d f^2 + e h^2 - k over all curvatures (vector twist, FP64).
A curvature with a value <= 0 shows that the pointwise test fails at that r."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, itertools, time
import scipy.sparse as sps
from scipy.optimize import minimize
from clifford16 import *
prs=list(itertools.combinations(range(16),2)); gp=list(itertools.combinations(range(9),2)); quads=list(itertools.combinations(range(16),4)); qi={q:k for k,q in enumerate(quads)}
G=np.array([(c[i]@c[j])[np.ix_(plus,plus)] for i,j in prs]); pp=np.argmax(np.abs(G),axis=1); ss=np.take_along_axis(G,pp[:,None,:],axis=1)[:,0,:]
W=[]
for a,(i,j) in enumerate(prs):
    for b,(k,l) in enumerate(prs):
        if len({i,j,k,l})==4:
            q=[i,j,k,l]; inv=sum(q[x]>q[y] for x in range(4) for y in range(x+1,4)); W.append((qi[tuple(sorted(q))],a,b,(-1)**inv))
wq,wa,wb,ws=np.array(W).T; nw=len(wq)
S=sps.csr_matrix((ws.astype(float),(wq,np.arange(nw))),shape=(1820,nw)); Sa=sps.csr_matrix((np.ones(nw),(wa,np.arange(nw))),shape=(120,nw)); Sb=sps.csr_matrix((np.ones(nw),(wb,np.arange(nw))),shape=(120,nw))
ga=np.array([a for a,b in gp]); gb=np.array([b for a,b in gp])
def full(F): X=np.zeros((120,9,9)); X[:,ga,gb]=F; X[:,gb,ga]=-F; return X
def h2g(X):
    R=S@(X[wa]@X[wb]).reshape(nw,81); H=(R**2).sum(); GW=(S.T@R).reshape(nw,9,9)
    g=2*(Sa@(GW@X[wb].transpose(0,2,1)).reshape(nw,81)+Sb@(X[wa].transpose(0,2,1)@GW).reshape(nw,81)); return H,g.reshape(120,9,9)
def Kpsi(X,ps):   # ps (128,9)
    out=np.zeros((128,9));
    for n in range(120):
        t=ps*ss[n][:,None]; out[pp[n]]+=t@X[n].T
    return out
def expX(ps):
    X=np.empty((120,9,9))
    for n in range(120):
        t=np.empty_like(ps); t[pp[n]]=ps*ss[n][:,None]; X[n]=ps.T@t
    return X
def obj(v,M,d,e,sc):
    F=v[:4320].reshape(120,36)*sc; ps=v[4320:].reshape(128,9); n2=(ps**2).sum()
    X=full(F); H,gH=h2g(X); E=expX(ps)/n2; k=(X*E).sum()      # expectation of K (sign choice: maximise)
    val=M+d*(X**2).sum()+e*H-k
    gX=2*d*X+e*gH-E; gF=(gX[:,ga,gb]-gX[:,gb,ga])*sc
    gp_=-2*(Kpsi(X,ps)-k*ps)/n2
    return val,np.concatenate([gF.ravel(),gp_.ravel()])
par=lambda r,b:(8*(3+b)*(2+r),(6-b)*(1-r)/144,(3-b)*r/59136)
P=lambda r,b:(lambda M,d,e:M-2/(9*d)-252*d*d/(4*e))(*par(r,b))
rng=np.random.default_rng(5)
# gradient check
M,d,e=par(.925,1); v=rng.standard_normal(4320+1152); dv=rng.standard_normal(v.size); f0,g0=obj(v,M,d,e,1.); ep=1e-6
print('gradient check',(obj(v+ep*dv,M,d,e,1.)[0]-obj(v-ep*dv,M,d,e,1.)[0])/(2*ep),g0@dv)
F0=np.zeros((120,36));
for a,b in gp: F0[prs.index((a,b)),gp.index((a,b))]=1.
X0=full(F0); K0=np.einsum('nij,nab->iajb',G,X0,optimize=True).reshape(1152,1152); ev,U=np.linalg.eigh(K0);
sgn=1 if ev[-1]>7.9 else -1; print('eigenvalues of the example: lowest',ev[0],' highest',ev[-1]);
if sgn<0: F0=-F0
sel=np.abs(np.abs(ev)-8)<1e-9; B=U[:,sel]; print('degeneracy',B.shape[1])

from scipy.optimize import brentq
def val_at(v,t,r,b,k=None):
    M,d,e=par(r,b); X=full(v[:4320].reshape(120,36)*t); f2=(X**2).sum(); H=h2g(X)[0]
    if k is None: k=np.abs(np.linalg.eigvalsh(np.einsum('nij,nab->iajb',G,X,optimize=True).reshape(1152,1152))).max()
    return M+d*f2+e*H-k,f2,H,k
t0=time.time()
for b,lo in ((1.0,.9312),(1.5,.9321)):
    r=lo; xs=None
    for step in range(4):
        M,d,e=par(r,b); t=4/(72*d)
        if xs is None:
            ps=B@rng.standard_normal(B.shape[1]); ps/=np.linalg.norm(ps); xs=np.concatenate([F0.ravel()+0.02*rng.standard_normal(4320),ps])
        q=minimize(obj,xs,args=(M,d,e,t),jac=True,method='L-BFGS-B',options=dict(maxiter=900,maxfun=1000)); xs=q.x
        v,f2,H,k=val_at(xs,t,r,b)
        # for this fixed curvature the expression is affine in r: its zero
        r1=.90; r2=.99; g=lambda rr:(lambda M,d,e:M+d*f2+e*H-k)(*par(rr,b)); z=brentq(g,r1,r2) if g(r1)*g(r2)<0 else None
        print('b=%.1f r=%.8f value=%.6f  this curvature gives zero at r=%s  f^2=%.4f h=%.4f k=%.6f  %.0fs'%(b,r,v,z,f2,np.sqrt(H),k,time.time()-t0),flush=True)
        if z: r=z
