"""Section 18, Appendix I.6: the Hessian of the frame potential (337 real coordinates), the Hessian of the Higgs
potential (306 real coordinates) and an orthogonal 126 component (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, itertools, scipy.sparse as sps
exec(open('cayley_curvature.py',encoding='utf8').read().split("pairs=list")[0].replace('print(','(lambda *a,**k:None)('))
def count(w,tol=1e-7): m=np.abs(w).max(); return int((w<-tol*m).sum()),int((np.abs(w)<=tol*m).sum()),int((w>tol*m).sum())
print('--- frame potential at A=I9, C=I16: linear parts of the squares, Hessian = 2 sum |linear|^2')
def lin(a,c,lam):
    return np.concatenate([np.sqrt(lam)*(a+a.T).ravel(),np.sqrt(lam)*(c+c.T).ravel()]+[(c.T@G[i]+G[i]@c-np.einsum('j,jmn->mn',a[i],G)).ravel() for i in range(9)])
for lam in (27/20,207/100):
    cols=[]
    for k in range(337):
        z=np.zeros(337); z[k]=1; cols.append(lin(z[:81].reshape(9,9),z[81:].reshape(16,16),lam))
    Mx=np.array(cols).T; w,v=np.linalg.eigh(2*Mx.T@Mx); print(' lambda_Z',lam,'negative, zero, positive =',count(w),' smallest positive',w[w>1e-8].min())
nul=v[:,w<1e-8]; sk=[np.abs(nul[:81,i].reshape(9,9)+nul[:81,i].reshape(9,9).T).max()+np.abs(nul[81:,i].reshape(16,16)+nul[81:,i].reshape(16,16).T).max() for i in range(nul.shape[1])]
print(' zero modes are skew: ',max(sk)<1e-10,' rank of their vector part',np.linalg.matrix_rank(nul[:81]))
prods=[np.eye(16)]+[ (lambda m:m)(np.linalg.multi_dot([G[i] for i in c]) if len(c)>1 else G[c[0]]) for r in (1,2,3,4) for c in itertools.combinations(range(9),r)]
print(' products through degree four:',len(prods),' rank',np.linalg.matrix_rank(np.array(prods).reshape(len(prods),-1)))
s=np.linspace(0,1,3); f=lambda s:6*s**2-8*s**3+3*s**4; print(' f(0),f(1)=',f(0.),f(1.),"  f'(1)=",12-24+12,"  f''(1)=",12-48+36,' s at A=I,C=I:',(9+16)/25)
print('--- frame at zero: quadratic part 16|A|^2 - 2 lam(|A|^2+|C|^2), L=-(1/2)|dA|^2-V  -> m^2 shifts 32-4lam, -4lam')
a=np.random.default_rng(0).normal(size=(9,9)); print(' sum_i |sum_j A_ij Gamma_j|^2/|A|^2 =',(np.einsum('ij,jmn->imn',a,G)**2).sum()/(a**2).sum())
for lam in (27/20,207/100): print('  lambda_Z',lam,' bounds: A',16+32-4*lam,' C',12-4*lam)
print('--- Higgs potential')
five=list(itertools.combinations(range(10),5)); fi={t:k for k,t in enumerate(five)}; fourI=list(itertools.combinations(range(10),4)); f4={t:k for k,t in enumerate(fourI)}
def sgn(p):
    s=1
    for x in range(len(p)):
        for y in range(x):
            if p[y]>p[x]: s=-s
    return s
# iota: (10*210) x 252
r=[];c=[];v=[]
for t,k in fi.items():
    for q,i in enumerate(t):
        rest=t[:q]+t[q+1:]; r.append(i*210+f4[rest]);c.append(k);v.append((-1)**q)
Iota=sps.csr_matrix((v,(r,c)),shape=(2100,252))
# derivation E_ij: replaces index j by i   (E_ij w)=e_i ^ iota_j w
def Eij(i,j):
    r=[];c=[];v=[]
    for t,k in fi.items():
        if j in t and (i==j or i not in t):
            l=list(t); l[l.index(j)]=i; r.append(fi[tuple(sorted(l))]);c.append(k);v.append(sgn(l))
    return sps.csr_matrix((v,(r,c)),shape=(252,252))
Es={(i,j):Eij(i,j) for i in range(10) for j in range(10)}
star=np.zeros((252,252))
for t,k in fi.items():
    co=tuple(x for x in range(10) if x not in t); star[fi[co],k]=sgn(t+co)
# complex volume form omega=(e1+i e2)^(e3+i e4)^... normalised
om=np.zeros(252,complex)
for ch in itertools.product((0,1),repeat=5): om[fi[tuple(2*k+x for k,x in enumerate(ch))]]=1j**sum(ch)
om/=np.linalg.norm(om); lamst=np.vdot(om,star@om); print(' star omega = ',np.round(lamst,6),'omega')
P=(np.eye(252)+star/lamst)/2; w_,V_=np.linalg.eigh(P); bas=V_[:,w_>.5]; print(' complex dimension of the chiral five forms',bas.shape[1])
hd=np.array([2,2,2,-3,-3])/np.sqrt(37); H0=np.diag(np.repeat(hd,2))
# basis of real symmetric traceless 10x10 with |h|^2=tr h^2
sb=[]
for i in range(10):
    for j in range(i): m=np.zeros((10,10)); m[i,j]=m[j,i]=1/np.sqrt(2); sb.append(m)
for k in range(1,10):
    m=np.diag([1.]*k+[-k]+[0]*(9-k)); sb.append(m/np.linalg.norm(m))
sb=np.array(sb);
def Hop(H):
    o=sps.csr_matrix((252,252))
    for i in range(10):
        for j in range(10):
            if H[i,j]: o=o+H[i,j]*Es[i,j]
    return o
def Rm(x,y): a=(Iota@x).reshape(10,210); b=(Iota@y).reshape(10,210); return a@b.conj().T     # iota_i x . conj iota_j y
n0=1.; R0=Rm(om,om); print(' R eigenvalues',np.round(np.linalg.eigvalsh(R0),6),' n=',np.vdot(om,om).real,' V at vacuum =',4*(5-np.trace(R0@R0).real)+64*np.linalg.norm(Hop(H0)@om)**2+(np.trace(H0@H0)/2-1)**2+np.trace(np.linalg.matrix_power(H0,4))/2-7/37)
def hess(H0,om,active=True):
    """2x quadratic part (i.e. Hessian) in orthonormal real coordinates; five form coordinates first"""
    cb=np.concatenate([bas,1j*bas],axis=1); m=252
    Hh=Hop(H0); nn=np.vdot(om,om).real; R_=Rm(om,om)
    ns=(2*np.real(cb.conj().T@om)) if active else np.zeros(m)               # first order n
    R1=np.array([Rm(cb[:,k],om)+Rm(om,cb[:,k]) for k in range(m)]) if active else None
    q=np.zeros((m,m)); n2=np.real(cb.conj().T@cb)
    IB=(Iota@cb).reshape(10,210,m)
    R2=np.real(np.einsum('iKa,jKb,ji->ab',IB,IB.conj(),R_))                  # tr(R0 R(x,x))
    # V=4(n-1)^2+4(5n^2-trR^2)+64|Hw|^2 ; second order part
    q+=4*2*(nn-1)*n2+4*(10*nn*n2-2*(R2+R2.T)/2)
    if active: q+=4*np.outer(ns,ns)+4*(5*np.outer(ns,ns)-np.real(np.einsum('aij,bji->ab',R1,R1)))
    HB=Hh@cb; q+=64*np.real(HB.conj().T@HB)
    if not active: return 2*q
    k=len(sb); Hom=np.array([Hop(h)@om for h in sb]).T; Q=np.zeros((m+k,m+k)); Q[:m,:m]=q
    Q[m:,m:]+=64*np.real(Hom.conj().T@Hom); h0w=Hh@om
    # cross 64*2Re<H0 x, h om> (+ 64*2Re<H0 om, h x>)
    cr=64*2*np.real(HB.conj().T@Hom)+64*2*np.array([[np.real(np.vdot(h0w,Hop(h)@cb[:,a])) for h in sb] for a in range(m)]) if np.linalg.norm(h0w)>1e-12 else 64*2*np.real(HB.conj().T@Hom)
    Q[:m,m:]+=cr/2; Q[m:,:m]+=cr.T/2
    t=np.trace(H0@H0)/2; t1=np.array([np.trace(H0@h) for h in sb]); H2=H0@H0
    q4=np.array([[0.5*(4*np.trace(H2@x@y)+2*np.trace(H0@x@H0@y)) for y in sb] for x in sb])
    Q[m:,m:]+=np.outer(t1,t1)+2*(t-1)*np.eye(k)/2+q4
    return 2*Q
w=np.linalg.eigvalsh(hess(H0,om)); print(' 306 Hessian at 3+2: negative, zero, positive =',count(w),' smallest positive',w[w>1e-6].min())
# stationarity check
w2=np.linalg.eigvalsh(hess(H0,om,False)); print(' orthogonal 126 (252 real): negative, zero, positive =',count(w2),' smallest positive',w2[w2>1e-6].min())
hh=np.array([1,1,1,1,-4.]);
t_=1/(1+13/20); H1=np.diag(np.repeat(hh,2)); H1*=np.sqrt(2*t_/np.trace(H1@H1));
print(' 4+1: V =',(np.trace(H1@H1)/2-1)**2+np.trace(np.linalg.matrix_power(H1,4))/2-7/37,' inertia',count(np.linalg.eigvalsh(hess(H1,om))))
