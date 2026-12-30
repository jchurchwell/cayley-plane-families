"""Theorem 6: the quaternionic Grassmannian of planes in H^4 needs 27 flat dimensions, the Cayley plane 26.
FP64 numpy, fixed seeds, about one minute.
1 curvature from the Lie algebra sp(4). 2 the projector immersion in R^27 and its eleven normal directions.
3 the lemma of the proof: random search for six-planes V with R(V,V)X = 0. 4 least-squares fit of the Gauss equation
with ten and eleven normals, no symmetry assumed, and the Cayley plane as a control. 5 ranks of the linear conditions.
6 the field equation of the ambient model by finite variation. 7 the A-hat number of the Cayley plane.
The searches are evidence. The proof is in the text."""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="6"
import numpy as np
rng=np.random.default_rng(1228)
# quaternions as 2x2 complex matrices; H^{m x n} as 2m x 2n complex
q=[np.eye(2,dtype=complex),np.array([[1j,0],[0,-1j]]),np.array([[0,1],[-1,0]],dtype=complex),np.array([[0,1j],[1j,0]])]
def E(i,j,u,m=2,n=2):
    M=np.zeros((2*m,2*n),dtype=complex); M[2*i:2*i+2,2*j:2*j+2]=q[u]; return M
basis=[E(i,j,u) for i in range(2) for j in range(2) for u in range(4)]          # order: a(4) b(4) zbar(4) d(4)
ip=lambda A,B: 0.5*np.real(np.trace(A.conj().T@B))                              # Re Tr over H
vec=lambda M: np.array([ip(b,M) for b in basis])
mat=lambda v: sum(x*b for x,b in zip(v,basis))
assert np.allclose([[ip(a,b) for a in basis] for b in basis],np.eye(16))
# 1. curvature from the Lie algebra sp(4) alone: R(A,B)X = -[[A,B],X] in p
def lift(M): Z=np.zeros((8,8),dtype=complex); Z[4:,:4]=M; Z[:4,4:]=-M.conj().T; return Z
br=lambda P,Q: P@Q-Q@P
R=np.zeros((16,)*4)
L=[lift(b) for b in basis]
for i in range(16):
    for j in range(i):
        K=br(L[i],L[j])
        for k in range(16):
            r=-br(K,L[k])[4:,:4]; v=vec(r); R[i,j,k]=v; R[j,i,k]=-v             # R[i,j,k,l]=<R(ei,ej)ek,el>
ric=np.einsum('ijjk->ik',R)
F=np.zeros_like(R)
for i,A in enumerate(basis):
    for j,B in enumerate(basis):
        l=A@B.conj().T-B@A.conj().T; d=A.conj().T@B-B.conj().T@A
        for k,X in enumerate(basis): F[i,j,k]=vec(l@X-X@d)
print("1. curvature from sp(4) brackets against R(A,B)X = (AB*-BA*)X - X(A*B-B*A): max difference %.1e; Ricci = %.6f times the metric (spread %.1e)"%(abs(R-F).max(),ric[0,0],abs(ric-ric[0,0]*np.eye(16)).max()))
# 2. projector form h0 and the Gauss equation
def h0(X,Y):
    Z=np.zeros((8,8),dtype=complex); Z[:4,:4]=-(X.conj().T@Y+Y.conj().T@X); Z[4:,4:]=X@Y.conj().T+Y@X.conj().T; return Z
H=np.array([[h0(a,b) for b in basis] for a in basis]); ipn=lambda A,B:0.25*np.real(np.einsum('...ij,...ji',A,B))
G=np.real(np.einsum('abij,cdji->abcd',H,H))*0.25
gau=np.einsum('iljk->ijkl',G)-np.einsum('ikjl->ijkl',G)
sv=np.linalg.svd(G.reshape(256,256),compute_uv=False)
print("2. Gauss equation of the projector: max difference %.1e; normal directions used: %d"%(abs(gau-R).max(),(sv>1e-9).sum()))
# 3. search for six-planes V with R(V,V)X=0 at X=diag(x1,x2)
def planes(x1,x2,dim,starts,seed):
    r=np.random.default_rng(seed); X=vec(E(0,0,0)*x1+E(1,1,0)*x2)
    M=np.einsum('ijkl,k->lij',R,X); iu=np.triu_indices(dim,1); sol=[]
    for s in range(starts):
        Q,_=np.linalg.qr(r.normal(size=(16,dim))); lam=1.0
        def res(Q): return np.einsum('ia,lij,jb->lab',Q,M,Q)[:,iu[0],iu[1]].ravel()
        f=res(Q); c=f@f
        for it in range(150):
            U=np.linalg.svd(Q)[0][:,dim:]; S=np.einsum('lij,jb->lib',M,Q)       # l,16,dim
            US=np.einsum('ip,lib->lpb',U,S); J=np.zeros((16,dim,dim,16-dim,dim))
            for a in range(dim):
                J[:,a,:,:,a]+=np.transpose(US,(0,2,1)); J[:,:,a,:,a]-=np.transpose(US,(0,2,1))
            J=J[:,iu[0],iu[1]].reshape(len(f),-1); A=J.T@J; g=J.T@f
            ok=False
            for t in range(8):
                Y=-np.linalg.solve(A+lam*np.eye(len(g)),g).reshape(16-dim,dim); Qn,_=np.linalg.qr(Q+U@Y); fn=res(Qn); cn=fn@fn
                if cn<c: ok=True; break
                lam*=4
            if not ok: break
            Q,f=Qn,fn; done=c-cn<1e-15*c; c=cn; lam=max(lam/5,1e-14)
            if c<1e-26 or done: break
        sol.append((c,Q))
    return sol,M
D0=np.zeros((16,6));
for n,k in enumerate([1,2,3,13,14,15]): D0[k,n]=1
for x1,x2 in [(2,1),(1,.3),(1.05,1)]:
    sol,M=planes(x1,x2,6,150,7); z=[Q for c,Q in sol if c<1e-20]; nz=[c for c,Q in sol if c>=1e-20]
    dist=[np.linalg.norm(Q@Q.T-D0@D0.T) for Q in z]
    print("3. X=diag(%g,%g): %d of %d random starts reach an exact six-plane; farthest from D0 %.1e; best value of the others %.2e"%(x1,x2,len(z),len(sol),max(dist) if dist else -1,min(nz) if nz else 0))
sol,M=planes(2,1,5,80,8); z=[Q for c,Q in sol if c<1e-20]
ins=[np.linalg.norm(Q-D0@(D0.T@Q)) for Q in z]
print("   control, five-planes at diag(2,1): %d of %d starts reach one, %d of them not inside D0 (so the search does find other kinds when they exist)"%(len(z),len(sol),sum(i>1e-4 for i in ins)))
sol,M=planes(2,1,7,60,9); print("   seven-planes: best value %.3f (none may exist)"%min(c for c,Q in sol))
# 4. least squares Gauss(h)=R0 with r normals, no symmetry assumed
I2=[(i,j) for i in range(16) for j in range(i,16)]; pos={}
for n,(i,j) in enumerate(I2): pos[i,j]=pos[j,i]=n
P=[(i,j) for i in range(16) for j in range(i+1,16)]
quad=np.array([(i,j,k,l) for n,(i,j) in enumerate(P) for (k,l) in P[n:]]); i,j,k,l=quad.T
idx=np.vectorize(lambda a,b:pos[a,b])
a1,a2,a3,a4=idx(i,l),idx(j,k),idx(i,k),idx(j,l); N=len(quad); row=np.arange(N)
def fit(Rt,r,seed,iters,h=None):
    b=Rt[i,j,k,l]; g=np.random.default_rng(seed); h=g.normal(size=(r,136))*0.8 if h is None else h; lam=1.0
    f=(h[:,a1]*h[:,a2]-h[:,a3]*h[:,a4]).sum(0)-b; c=f@f
    for it in range(iters):
        J=np.zeros((N,r*136))
        for s in range(r):
            o=s*136; np.add.at(J,(row,o+a1),h[s,a2]); np.add.at(J,(row,o+a2),h[s,a1]); np.add.at(J,(row,o+a3),-h[s,a4]); np.add.at(J,(row,o+a4),-h[s,a3])
        A=J.T@J; gr=J.T@f; ok=False
        for t in range(6):
            st=np.linalg.solve(A+lam*np.eye(len(gr)),-gr).reshape(r,136); hn=h+st; fn=(hn[:,a1]*hn[:,a2]-hn[:,a3]*hn[:,a4]).sum(0)-b; cn=fn@fn
            if cn<c: ok=True; break
            lam*=5
        if not ok: break
        stop=(c-cn)<1e-7*c; h,f,c=hn,fn,cn; lam=max(lam/4,1e-12)
        if c<1e-18 or stop: break
    return np.sqrt(c/(b@b)),abs(h).max(),h
def h0vec():
    w,U=np.linalg.eigh(G.reshape(256,256)); B=(U[:,-11:]*np.sqrt(w[-11:])).T.reshape(11,16,16); return np.array([[B[s,p,q_] for (p,q_) in I2] for s in range(11)])
Rl=np.einsum('ijkl->ijkl',R)
h11=h0vec(); g=np.random.default_rng(5)
v,m,_=fit(Rl,11,0,40,h11+g.normal(size=h11.shape)*0.3); print("4. eleven normals, start near the projector (30%% noise): relative misfit %.1e"%v)
best=[fit(Rl,10,s,60)[:2] for s in range(5)]
best+= [fit(Rl,10,0,60,h11[g.permutation(11)[:10]]+g.normal(size=(10,136))*0.1)[:2] for s in range(3)]
print("   ten normals, 8 starts: relative misfits",["%.3f"%b[0] for b in best],"largest entry of h",["%.1f"%b[1] for b in best])
# control: the Cayley plane with ten normals, nine Clifford involutions and one radial form
def oct_mult():
    t=[(1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)]; C=np.zeros((8,8,8)); C[0]=np.eye(8)
    for a in range(1,8): C[a,0,a]=1; C[a,a,0]=-1
    for a,b_,c_ in t:
        for x,y,z_ in [(a,b_,c_),(b_,c_,a),(c_,a,b_)]: C[x,y,z_]=1; C[y,x,z_]=-1
    return C                                                                  # e_x e_y = C[x,y,z] e_z
C=oct_mult(); S=[np.sqrt(3)*np.eye(16),np.diag([1.]*8+[-1.]*8)]
for u in range(8): A=np.zeros((16,16)); A[:8,8:]=C[u]; A[8:,:8]=C[u].T; S.append(A)
S=np.array(S); print("   octonion shapes anticommute:",np.allclose([S[a]@S[b]+S[b]@S[a] for a in range(1,10) for b in range(1,10)],[2*(a==b)*np.eye(16) for a in range(1,10) for b in range(1,10)]))
RC=np.einsum('sil,sjk->ijkl',S,S)-np.einsum('sik,sjl->ijkl',S,S); rc=np.einsum('ijjk->ik',RC); print("   Cayley Ricci %.3f"%rc[0,0])
hc=np.array([[s[p,q_] for (p,q_) in I2] for s in S])
print("   control: Cayley plane, ten normals near the projector: %.1e; nine normals, 3 random starts: %s"%(fit(RC,10,0,40,hc+g.normal(size=hc.shape)*0.3)[0],["%.3f"%fit(RC,9,s,60)[0] for s in range(3)]))
# 5. ranks, with random quaternionic frames
def sp2():
    A=sum(rng.normal()*b for b in basis); U,_,Vh=np.linalg.svd(A)
    M=np.zeros((4,4),dtype=complex); c1=A[:,:2]; c1=c1/np.sqrt(np.real(np.trace(c1.conj().T@c1))/2); c2=A[:,2:]; c2=c2-c1@(c1.conj().T@c2); c2=c2/np.sqrt(np.real(np.trace(c2.conj().T@c2))/2)
    M[:,:2]=c1; M[:,2:]=c2; return M
U=sp2(); assert np.allclose(U.conj().T@U,np.eye(4))
rows=[]; X=2*E(0,0,0)+E(1,1,0); Ds=[E(0,0,u) for u in (1,2,3)]+[E(1,1,u) for u in (1,2,3)]
for n in range(60):
    U,V=sp2(),sp2(); x=vec(U@X@V.conj().T)
    for d in Ds:
        y=vec(U@d@V.conj().T); m=np.outer(x,y); m=m+m.T; rows.append([m[p,q_]*(0.5 if p==q_ else 1) for p,q_ in I2])
s=np.linalg.svd(np.array(rows),compute_uv=False); print("5. rank of the kernel conditions on one component: %d of 136, so at most eleven independent components"%(s>1e-9*s[0]).sum())
B=h11.reshape(11,136); Bm=np.zeros((11,16,16))
for n,(p,q_) in enumerate(I2): Bm[:,p,q_]=B[:,n]; Bm[:,q_,p]=B[:,n]
cols=[]
for a in range(11):
    for b in range(a,11):
        t=Bm[a][i,l]*Bm[b][j,k]-Bm[a][i,k]*Bm[b][j,l]; t2=Bm[b][i,l]*Bm[a][j,k]-Bm[b][i,k]*Bm[a][j,l]; cols.append(t if a==b else t+t2)
s=np.linalg.svd(np.array(cols).T,compute_uv=False); print("   rank of the Gauss equations for the normal Gram matrix: %d of 66"%(s>1e-9*s[0]).sum())
# 6. the field equation by finite variation of the action density in 20 dimensions
def dens(Ginv,Cm,V): B=Ginv@Cm; return 18*np.trace(B)+4.5*(np.trace(B@B)-2*np.trace(B)+16)+V
A=rng.normal(size=(20,20)); Gm=A@A.T/20+np.eye(20); Gi=np.linalg.inv(Gm); A=rng.normal(size=(20,16)); Cm=A@A.T/40; V=.7; num=np.zeros((20,20)); e=1e-5
for a in range(20):
    for b in range(20):
        dG=np.zeros((20,20)); dG[a,b]+=e/2; dG[b,a]+=e/2; num[a,b]=(dens(Gi+dG,Cm,V)-dens(Gi-dG,Cm,V))/(2*e)
u=dens(Gi,Cm,V); T=2*num-Gm*u; Rmix=Gi@(T-Gm*np.trace(Gi@T)/18); Bx=Gi@Cm; th=18*(Bx+Bx@Bx)+((16-np.trace(Bx@Bx))/2+V/9)*np.eye(20)
print("6. trace-reversed field equation against 18 s(1+s) + L in twenty dimensions: max difference %.1e (values up to %.0f)"%(abs(Rmix-th).max(),abs(th).max()))
print("7. A-hat number of the Cayley plane from p2=6u, p4=39u^2: 208*36-192*39 =",208*36-192*39)
