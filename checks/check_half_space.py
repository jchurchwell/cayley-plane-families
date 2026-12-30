"""Section 29: the exchange of a quaternionic plane with its complement, and the example with 69 scalars.
python -B check_half_space.py   Exact cohomology (sympy); exterior algebra, orbit, Hessian and metric mixing in FP64 (numpy, scipy)."""
import numpy as np, sympy as sp, itertools
from scipy.linalg import expm
rng=np.random.default_rng(3); res=[]
def ok(n,c): res.append(bool(c)); print(('ok   ' if c else 'FAIL ')+n)
# ---- cohomology of the space of planes and the exchange of a plane with its complement
a,b=sp.symbols('a b'); G=sp.groebner([a**3-2*a*b,a**4-3*a**2*b+b**2],b,a,order='grevlex',domain='QQ')
rd=lambda p:sp.expand(G.reduce(sp.expand(p))[1])
C=lambda p:sp.expand(p).subs({a:-a,b:a**2-b},simultaneous=True)
even=[sp.Integer(1),a**2,a**4]; odd=[a,2*b-a**2,a**3]
ok('exchange: 1, a^2, a^4 stay; a, 2b-a^2, a^3 change sign',all(rd(C(p)-p)==0 for p in even) and all(rd(C(p)+p)==0 for p in odd))
ok('six classes are nonzero; a^4 = 2 b^2; a^5 = 0',all(rd(p)!=0 for p in even+odd) and rd(a**4-2*b**2)==0 and rd(a**5)==0 and rd((2*b-a**2)**2-a**4)==0)
# ---- spin lift: explicit gamma matrices in 16 dimensions
s=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.+0j,-1])]
s_=list(s)
def kron(l):
    r=np.eye(1)
    for m in l: r=np.kron(r,m)
    return r
gam=[kron([s[2]]*i+[s[k]]+[np.eye(2)]*(7-i)) for i in range(8) for k in(0,1)]
qu=[np.eye(2,dtype=complex),1j*s[0],1j*s[1],1j*s[2]]           # quaternion units as 2x2
bas=[np.kron(np.eye(2)[:,[i]]@np.eye(2)[[j],:],q)/np.sqrt(2) for i in range(2) for j in range(2) for q in qu]
Tm=np.array([[np.trace(x.conj().T@(-y.conj().T)).real for y in bas] for x in bas])   # Z -> -Z^dagger on M2(H)
w,v=np.linalg.eigh(Tm); neg=v[:,w<0].T; 
lift=np.eye(256,dtype=complex)
for n in neg: lift=lift@sum(c*g for c,g in zip(n,gam))
okL=all(np.allclose(lift@sum(c*g for c,g in zip(Tm[:,j],gam)),gam[j]@lift) for j in range(16))
ok(f'exchange turns {len(neg)} of 16 directions; its lift to spinors squares to {np.round((lift@lift)[0,0].real,9)}',len(neg)==6 and okL and np.allclose(lift@lift,-np.eye(256)))
# ---- exterior forms
i2=list(itertools.combinations(range(8),2)); i4=list(itertools.combinations(range(8),4)); p4={c:k for k,c in enumerate(i4)}
def sgn(t): return -1 if sum(t[i]>t[j] for i in range(4) for j in range(i+1,4))%2 else 1
W=np.zeros((70,28,28))
for i,x in enumerate(i2):
    for j,y in enumerate(i2):
        if not set(x)&set(y): W[p4[tuple(sorted(x+y))],i,j]=sgn(x+y)
om=np.zeros(28); [om.__setitem__(i2.index((2*i,2*i+1)),1.) for i in range(4)]
Jq=np.kron(np.eye(4),np.array([[0,-1],[1,0]]))   # e->f, f->-e, then complex conjugation
def ext(M,idx): return np.array([[np.linalg.det(M[np.ix_(r,c)]) for c in idx] for r in idx])
J2,J4=ext(Jq,i2),ext(Jq,i4)
def realbasis(P,Jm):   # real orthonormal basis of the fixed points of v -> Jm conj(v) inside the range of P
    out=[]
    for k in range(P.shape[0]):
        for ph in(1,1j):
            v=P@(ph*np.eye(P.shape[0])[:,k]); v=v+Jm@v.conj()
            for o in out: v=v-np.vdot(o,v).real*o
            for o in out: v=v-np.vdot(o,v).real*o
            if np.linalg.norm(v)>1e-8: out.append(v/np.linalg.norm(v))
    return np.array(out)
P2=np.eye(28)-np.outer(om,om)/4; L=np.einsum('kij,i->kj',W,om); P4=np.eye(70)-L@np.linalg.pinv(L)
Eb,Fb=realbasis(P2,J2),realbasis(P4,J4); ok(f'dimensions {len(Eb)} and {len(Fb)}',(len(Eb),len(Fb))==(27,42))
N3=np.sqrt(3)/2*np.einsum('ck,kij,ai,bj->cab',Fb.conj(),W,Eb,Eb); ok('product is real',abs(N3.imag).max()<1e-12); N3=N3.real
D=lambda x:np.einsum('cab,a,b->c',N3,x,x)
u0=np.array([.5,.5,-.5,-.5]); uf=np.zeros(28); [uf.__setitem__(i2.index((2*i,2*i+1)),u0[i]) for i in range(4)]
u=(Eb.conj()@uf).real; ok('|D(u)| = |u| = 1',np.isclose(u@u,1) and np.isclose(D(u)@D(u),1))
# norm identity on dense random elements, through the eigenvalues of the matrix behind x
O=np.zeros((8,8)); [O.__setitem__((2*i,2*i+1),1.) or O.__setitem__((2*i+1,2*i),-1.) for i in range(4)]
worst=0
for _ in range(20):
    x=rng.normal(size=27); form=x@Eb; A=np.zeros((8,8),complex)
    for k,(i,j) in enumerate(i2): A[i,j]=form[k]; A[j,i]=-form[k]
    ev=np.sort(np.linalg.eigvals(np.linalg.inv(O)@A).real)[::2]; ss=(ev**2).sum()
    worst=max(worst,abs(D(x)@D(x)-(ss**2-3*((ev**2-ss/4)**2).sum()))/ss**2, abs(ss-x@x)/ss)
ok(f'norm identity (2) on 20 dense random elements, worst {worst:.1e}',worst<1e-10)
Hc=2*N3; ok('cubic is harmonic',np.allclose(np.einsum('caa->c',N3),0))
# ---- the orbit: Lie algebra sp(4) acting on both blocks
gens=[]
for _ in range(60):
    M=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)); M=M-M.conj().T; M=(M+Jq@M.conj()@Jq.T)/2   # commutes with the quaternionic structure
    gens.append(M)
def act(M,idx,p):
    n=len(idx); R=np.zeros((n,n),complex); pos={c:k for k,c in enumerate(idx)}
    for c,I in enumerate(idx):
        for q in range(p):
            for r in range(8):
                t=list(I); t[q]=r
                if len(set(t))<p: continue
                sg=-1 if sum(t[i]>t[j] for i in range(p) for j in range(i+1,p))%2 else 1
                R[pos[tuple(sorted(t))],c]+=sg*M[r,I[q]]
    return R
lam=288/5; d=36*lam
def run(k):
    eps=d/(2*k); t=np.sqrt(5/18/(3.5+eps)); r=np.sqrt(2+eps)*t; v=D(u); Q=np.concatenate([r*u,t*v]); s0=Q@Q
    G=[]
    for M in gens[:44]:
        g=np.zeros((69,69)); g[:27,:27]=(Eb.conj()@act(M,i2,2)@Eb.T).real; g[27:,27:]=(Fb.conj()@act(M,i4,4)@Fb.T).real; G.append(g)
    alg=[]   # orthonormal basis of the algebra (trace form on R^69)
    for g in G:
        for o in alg: g=g-np.sum(o*g)*o
        for o in alg: g=g-np.sum(o*g)*o
        if np.linalg.norm(g)>1e-7: alg.append(g/np.linalg.norm(g))
    T=np.array([g@Q for g in alg]).T; U,S,Vt=np.linalg.svd(T,full_matrices=True); rk=int((S>1e-9).sum())
    m=[sum(Vt[i,j]/S[i]*alg[j] for j in range(len(alg))) for i in range(rk)]; tang=U[:,:rk]; nor=U[:,rk:]    # m[i] moves Q with unit speed along tang[:,i]
    # second fundamental form: normal part of the second derivative, symmetrized (symmetric space: exp(m) are geodesics)
    II=np.array([[nor.T@(m[i]@m[j]+m[j]@m[i])@Q/2 for j in range(rk)] for i in range(rk)])
    H=np.einsum('iik->k',II); Ric=np.einsum('ijk,k->ij',II,H)-np.einsum('iak,jak->ij',II,II)
    x,y=Q[:27],Q[27:]; ss=Q@Q
    def V(q): return k*r*r+(k-d/2)*(q@q-s0)+k/(4*t*t)*(q@q-s0)**2-k/t*(q[27:]@D(q[:27]))
    gradJ=np.concatenate([2*np.einsum('cab,c,b->a',N3,y,x),D(x)]); grad=2*(k-d/2)*Q-k/t*gradJ
    lap=nor@H; tl=np.abs(tang.T@sum(mm@mm for mm in m)@Q).max()
    HJ=np.zeros((69,69)); HJ[:27,:27]=2*np.einsum('cab,c->ab',N3,y); HJ[:27,27:]=2*np.einsum('cab,b->ac',N3,x); HJ[27:,:27]=HJ[:27,27:].T
    HV=(2*k-d)*np.eye(69)+2*k/t**2*np.outer(Q,Q)-k/t*HJ
    e=rng.normal(size=69)*1e-3; num=(V(Q+e)+V(Q-e)-2*V(Q)); 
    print(f'k={k}: algebra {len(alg)}, orbit {rk}, V {V(Q):.1e}, |II|^2 {np.sum(II**2):.4f}, Ricci {np.diag(Ric).min():.6f}..{np.diag(Ric).max():.6f}, field eq. {np.abs(grad-36*lap).max():.1e}, Hessian test {abs(num/(e@HV@e)-1):.1e}')
    ok('orbit 16, Ricci 36, V=0, field equation',(len(alg),rk)==(36,16) and np.allclose(Ric,36*np.eye(16)) and abs(V(Q))<1e-6 and np.abs(grad-36*lap).max()<1e-6 and tl<1e-9)
    hn=nor.T@HV@nor; ev=np.linalg.eigvalsh(hn); vals,cnt=np.unique(np.round(ev,1),return_counts=True); print('  normal Hessian:',list(zip(vals,cnt)))
    # quadratic form in metric change h (136) and normal N (53): lower bound of the intrinsic form, normal derivative dropped
    sym=[]
    for i in range(16):
        for j in range(i,16): z=np.zeros((16,16)); z[i,j]=z[j,i]=1/np.sqrt(1 if i==j else 2); sym.append(z)
    sym=np.array(sym); tr=np.einsum('aii->a',sym)/4; Ptr=np.outer(tr,tr); Ptf=np.eye(136)-Ptr
    Am=np.einsum('aij,ijk->ak',sym,II)
    hh=(36/5-9/7)*Ptf+9*Ptr; hN=(36-18/7)*Ptf@Am+(36+18)*Ptr@Am; NN=hn+36*Am.T@Am+36*Am.T@Ptr@Am-36/7*Am.T@Ptf@Am
    full=np.block([[hh,hN],[hN.T,NN]]); sch=NN-hN.T@np.linalg.solve(hh,hN); m1=np.linalg.eigvalsh(full)[0]; m2=np.linalg.eigvalsh(sch)[0]
    print(f'  smallest eigenvalue {m1:.4f}; after removing the metric {m2:.4f}'); ok('positive',m1>0 and m2>0)
    # lowest potential at fixed length, by direct search against the closed form
    best=1e9
    for th in np.linspace(.6,1.0,2001):
        for zz in np.linspace(.9,1.25,141):
            q=zz*np.sqrt(3)*t; best=min(best,k*r*r+(k-d/2)*(q*q-s0)+k/(4*t*t)*(q*q-s0)**2-k/t*q**3*np.sin(th)*np.cos(th)**2)
    print(f'  lowest potential {best:.3f}, reserve -62.58'); ok('energy reserve',best>-62.58)
    return m2
m=run(10368.); ok('16765.36',abs(m-16765.36)<.05); run(103680.)
# ---- the older 27-field potential is even, so it also lives on the half space with a sign on the field
# ---- a sign on the loop: -1 on four of the ten particle directions
g10=[kron([s_[2]]*i+[s_[k]]+[np.eye(2)]*(4-i)) for i in range(5) for k in(0,1)]
chi=(-1j)**5*np.linalg.multi_dot(g10); wl=np.linalg.multi_dot(g10[:4]); pr=(np.eye(32)+chi)/2
ok('its lift squares to one and splits the 16 into 8 and 8',np.allclose(wl@wl,np.eye(32)) and np.isclose(np.trace(pr@wl).real,0) and np.isclose(np.trace(pr).real,16))
print('PASS' if all(res) else 'FAIL'); raise SystemExit(not all(res))
