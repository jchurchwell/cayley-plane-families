"""Appendices F and G: tests with explicit matrices of the two sharp constants 4 and 9/2, of (F.1), of the four-form
identity |Omega(x)|^2=28 and (G.2), with both equality examples (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, itertools
from clifford16 import *
rng=np.random.default_rng(7)
prs=list(itertools.combinations(range(16),2)); gp=list(itertools.combinations(range(9),2))
def half(sub):
    G=np.array([ (c[i]@c[j])[np.ix_(sub,sub)] for i,j in prs]); return G
for sg,sub in (('+',plus),('-',minus)):
    G=half(sub); print('=== chirality',sg,' generators',G.shape,' skew:',np.abs(G+G.transpose(0,2,1)).max())
    # permutation form for speed
    pp=np.argmax(np.abs(G),axis=1); ss=np.take_along_axis(G,pp[:,None,:],axis=1)[:,0,:]
    def ap(X):  # returns (120,128,cols) with G X
        out=np.empty((120,)+X.shape);
        for k in range(120): out[k,pp[k]]=X*ss[k][:,None]
        return out
    # (F.1): eigenvalues of D(x)=sum (Gx)(Gx)^t ; partial sums <= 4(k+1)
    worst=np.zeros(20)
    x0=None
    # special vector: common eigenvector of G12G34,...
    M=np.zeros((128,128));
    r0=[c[2*k]@c[2*k+1] for k in range(8)]
    for k in range(1,8): M+= (k+0.1*k*k)*(r0[0]@r0[k])[np.ix_(sub,sub)]
    ev,U=np.linalg.eigh(M); xs=U[:,0]
    for t in range(60):
        x=xs if t==0 else rng.standard_normal(128);
        if t>40: x=xs+rng.standard_normal(128)*0.02*(t-40)/4
        x=x/np.linalg.norm(x); GX=ap(x[:,None])[:,:,0]; e=np.sort(np.linalg.eigvalsh(GX.T@GX))[::-1]
        cs=np.cumsum(e)[:20]; worst=np.maximum(worst,cs)
        if t==0: print(' special x: top eigenvalues of D',np.round(e[:10],6),' trace',round(e.sum(),6))
    print(' max partial sums k=1..8 :',np.round(worst[:8],6),' bound 4(k+1):',[4*(k+1) for k in range(1,9)])
    # uphill search for C_V^2 : alternate F<-Psi, Psi<-top eigenvector of K(F)
    def CV2(Psi): GP=ap(Psi); X=np.einsum('ka,nkb->nab',Psi,GP); return (X**2).sum(),X
    best=0; vals=[]
    for t in range(25):
        Psi=rng.standard_normal((128,9)); Psi/=np.linalg.norm(Psi)
        for it in range(400):
            v,X=CV2(Psi);
            # K(X) Psi : component a = sum_b X_ab G psi_b ; power step with shift
            GP=ap(Psi); KP=np.einsum('nab,nkb->ka',X,GP); N=KP/np.linalg.norm(KP)+0.0*Psi; Psi=N/np.linalg.norm(N)
        vals.append(CV2(Psi)[0])
    print(' C_V^2 uphill: max %.9f  min %.6f over %d starts (paper 4)'%(max(vals),min(vals),len(vals)))
    z=r0[0][np.ix_(sub,sub)]@xs; Psi=np.zeros((128,9)); Psi[:,0]=xs/np.sqrt(2); Psi[:,1]=z/np.sqrt(2); print(' equality example value',round(CV2(Psi)[0],12))
    # C_S^2
    PP=[P[a]@P[b] for a,b in gp]
    def A22(psi):
        GP=ap(psi).reshape(120,-1); R=np.array([(psi@Q.T).ravel() for Q in PP]); m=GP@R.T*(-1); return (m**2).sum(),m   # <G psi, (1xPP) ...> up to sign
    vals=[]
    for t in range(10):
        psi=rng.standard_normal((128,16)); psi/=np.linalg.norm(psi)
        for it in range(500):
            v,m=A22(psi); GP=ap(psi); W=np.einsum('ng,gab->nab',m,np.array(PP)); g=np.einsum('nkb,nab->ka',GP,W);
            g/=np.linalg.norm(g);
            if (g*psi).sum()<0: g=-g
            psi=g
        vals.append(A22(psi)[0])
    print(' A22 uphill: max %.9f min %.6f over %d starts (paper 36); C_S^2=%.9f'%(max(vals),min(vals),len(vals),max(vals)/8))
    # equality example: common eigenvector of c_i c_9 x P_i P_9 with eigenvalue -1
    psi=rng.standard_normal((128,16))
    for i in range(8):
        B=(c[i]@c[8])[np.ix_(sub,sub)]; Q=P[i]@P[8]; psi=(psi-B@psi@Q.T)/2
    nn=np.linalg.norm(psi); psi/=nn
    sg36=[ (psi*((c[a]@c[b])[np.ix_(sub,sub)]@psi@(P[a]@P[b]).T)).sum() for a,b in gp]
    print(' example F_ab=t e_a^e_b, spin twist: the 36 expectations',sorted(set(np.round(sg36,9))),' sum',round(sum(sg36),9),' k_S^2/f^2=',(0.5*sum(sg36))**2/72)
    # four-form identities
    x=rng.standard_normal(128); x/=np.linalg.norm(x); y=rng.standard_normal(128); y-=x*(x@y); y/=np.linalg.norm(y)
    full=lambda v: np.eye(256)[:,sub]@v
    def Om(v):
        V=full(v); g=np.array([(c[i]@(c[j]@V)) for i,j in prs]); ix={q:k for k,q in enumerate(prs)}
        # <v,c_i c_j c_k c_l v> = <(c_i c_j)^t v, c_k c_l v> = -<c_i c_j v, c_k c_l v>
        return np.array([-(g[ix[(I[0],I[1])]]@g[ix[(I[2],I[3])]]) for I in itertools.combinations(range(16),4)])
    ox,oy=Om(x),Om(y); print(' |Omega(x)|^2=',ox@ox)
    d=ox@oy; GY=ap(y[:,None])[:,:,0]; print(' (G.2): lhs',((GY@x)**2).sum(),' rhs 1+d/4 =',1+d/4)
    GX=ap(x[:,None])[:,:,0]; D=GX.T@GX; print(' tr D^2 =',(D*D).sum(),'(paper 288)')
