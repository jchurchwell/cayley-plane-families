"""Section 29: the two quartic interactions of the example with 27 scalars, and their one-loop form.
python -B check_quartic_ratio.py   FP64 matrices (numpy), exact algebra (sympy), determinants with 60 digits (mpmath)."""
import numpy as np, sympy as sp, mpmath as mp, itertools
mp.mp.dps=60; R=sp.Rational; res=[]
def ok(n,c): res.append(bool(c)); print(('ok   ' if c else 'FAIL ')+n)
# ---- 27 traceless Hermitian quaternionic 4x4 matrices as complex 8x8; <v,w> = tr(vw)/4
one=np.eye(2); qi=[np.array([[1j,0],[0,-1j]]),np.array([[0,1],[-1,0]],complex),np.array([[0,1j],[1j,0]])]
E=lambda i,j:np.eye(4)[:,[i]]@np.eye(4)[[j],:]
B=[np.kron(np.diag(d),one)*np.sqrt(2/np.dot(d,d)) for d in ([1,-1,0,0],[1,1,-2,0],[1,1,1,-3])]
for i,j in itertools.combinations(range(4),2):
    B.append(np.kron(E(i,j)+E(j,i),one)); B+= [np.kron(E(i,j)-E(j,i),u) for u in qi]
B=np.array(B); ip=lambda v,w:np.trace(v@w).real/4
ok('27 orthonormal matrices',len(B)==27 and np.allclose([[ip(v,w) for w in B] for v in B],np.eye(27)) and all(np.allclose(v,v.conj().T) for v in B))
def hess(q,a,b):   # of a s^2 + b (Y - s^2/2)
    c=np.array([ip(q,v) for v in B]); s=c@c; q2=q@q
    HS=4*s*np.eye(27)+8*np.outer(c,c)
    HY=np.array([[(4*np.trace(q2@(v@w+w@v)).real+4*np.trace(q@v@q@w).real)/4 for w in B] for v in B])
    return (a-b/2)*HS+b*HY, s, ip(q2,q2)
rng=np.random.default_rng(1); worst=0
for _ in range(6):
    c=rng.normal(size=27); q=np.tensordot(c,B,1); a,b=rng.normal(size=2)
    H,s,Y=hess(q,a,b); A=Y-s*s/2
    worst=max(worst,abs(np.trace(H@H)/((560*a*a+320*a*b+160*b*b)*s*s+(192*a*b-16*b*b)*A)-1))
ok(f'Tr H^2 on six dense random matrices, worst error {worst:.1e}',worst<1e-10)
a,b=sp.symbols('a b'); TS=560*a**2+320*a*b+160*b**2; TA=192*a*b-16*b**2
ok('no other ratio stays fixed: a TA - b TS, discriminant -479',sp.expand(a*TA-b*TS+16*b*(23*a**2+21*a*b+10*b**2))==0 and 21**2-4*230==-479)
# ---- stiffness at the vacuum
P4=np.kron(np.diag([1,1,0,0]),one); q0=np.sqrt(5)/3*(P4-np.eye(8)/2)
def full(a_,b_,h=1036.8,s0=5/18):
    H,s,Y=hess(q0,a_,b_); return H-(2*a_*s0+h)*2*np.eye(27)
ev=np.linalg.eigvalsh(full(9331.2,9331.2)); cnt=lambda x:int(np.sum(abs(ev-x)<1e-6))
ok('stiffness: radial 20736, ten at 10368, sixteen at 0, all minus 2073.6',(cnt(20736-2073.6),cnt(10368-2073.6),cnt(-2073.6))==(1,10,16))
ok('thresholds 7464.96 and 3429216/575',R(9,20)*288*R(288,5)==R(746496,100) and R(9,10)*(36*R(288,5)+R(3636,23)*R(144,5))==R(3429216,575))
# ---- full determinant: 20 diagonal metric entries coupled to every scalar, 190 others alone
T=504*mp.mpf(13)/14*(mp.mpf(13)/14)**7; Z=T/13
def L(model,d,t,order):
    d=[mp.mpf(x) for x in d]; nrm=mp.sqrt(sum(x*x for x in d)/2); d=[x/nrm for x in d]; N=len(d); mult=4 if N==4 else 8
    be=mp.mpf(20736)
    def U(e,x):
        s=sum(y*y for y in x)/2
        if model==6: return T-216+be*9/10*sum((y*y-mp.mpf(5)/36)**2 for y in x)/2-mp.mpf(5184)/5*(s-mp.mpf(5)/18)
        return T-216+be/2*sum((y*y-y/3-mp.mpf(2)/9)**2 for y in x)/2-864*(s-mp.mpf(1)/3)
    f=(lambda y:be*9/20*(y*y-mp.mpf(5)/36)**2) if model==6 else (lambda y:be/4*(y*y-y/3-mp.mpf(2)/9)**2)
    f1=(lambda y:be*9/5*(y*y-mp.mpf(5)/36)*y) if model==6 else (lambda y:be/2*(y*y-y/3-mp.mpf(2)/9)*(2*y-mp.mpf(1)/3))
    lin=mp.mpf(5184)/5 if model==6 else mp.mpf(864)
    def f2(y): return be*9/5*(3*y*y-mp.mpf(5)/36) if model==6 else be/2*((2*y-mp.mpf(1)/3)**2+2*(y*y-y/3-mp.mpf(2)/9))
    # orthonormal traceless diagonal directions
    basis=[]
    for k in range(1,N):
        v=[mp.mpf(1)]*k+[-mp.mpf(k)]+[mp.mpf(0)]*(N-1-k); n_=mp.sqrt(sum(x*x for x in v)/2); basis.append([x/n_ for x in v])
    def det(e):
        x=[e*y for y in d]; u=U(e,x); g=t-2*u; M=mp.matrix(20+N-1,20+N-1)
        for i in range(20):
            for j in range(20): M[i,j]=g*((1 if i==j else 0)-mp.mpf(1)/2)
        for k,v in enumerate(basis):
            gr=sum(v[i]*(f1(x[i])-lin*x[i]) for i in range(N))
            for i in range(20): M[i,20+k]=M[20+k,i]=gr
            for l,w in enumerate(basis): M[20+k,20+l]=sum(v[i]*w[i]*(f2(x[i])-lin) for i in range(N))+(Z*t if k==l else 0)
        r=mp.log(mp.det(M)/D0) if D0 else mp.det(M)
        if D0:
            r+=190*mp.log(g/(t-2*U(0,[0]*N)))
            for i in range(N):
                for j in range(i+1,N):   # exact second derivative of a spectral function on an off-diagonal unit direction
                    dx=x[i]-x[j]; F=lambda y:f1(y)-lin*y
                    sec=(F(x[i])-F(x[j]))/dx if abs(dx)>mp.mpf(10)**-40 else f2(x[i])-lin
                    r+=mult*mp.log((Z*t+2*sec)/(Z*t+2*(f2(mp.mpf(0))-lin)))   # the pair (i,j) and (j,i): twice
        return r
    D0=None; D0=det(mp.mpf(0))
    # Cauchy integral for the Taylor coefficient
    n=32; rho=mp.mpf('0.02'); tot=mp.mpc(0)
    for k in range(n):
        z=mp.expjpi(mp.mpf(2*k)/n); tot+=det(rho*z)/z**order
    return (tot/n/rho**order).real
for t,want in ((10000,(-1265.8850,-765.6051,0,111.4419)),(27000,(-342.1974,-184.3698,0,10.9224))):
    got=(L(6,(1,-1,0,0),t,4),L(6,(1,1,-1,-1),t,4),L(3,(1,-1,0),t,4)-L(3,(2,-1,-1),t,4),L(3,(1,-1,0),t,6)-L(3,(2,-1,-1),t,6))
    print('t',t,[mp.nstr(x,9) for x in got]); ok('fourth and sixth degree of the determinant',all(abs(x-w)<6e-5 for x,w in zip(got,want)))
# ---- logarithm in twenty dimensions
y=sp.symbols('y'); TT=504*R(13,14)**8; ZZ=TT/13; U0=TT-216+1008; mu=-R(124416,10); bb=R(9,10)*20736; r=R(20,9); n=210
g=1-2*U0*y; Dy=ZZ+mu*y   # t=1/y; g/t, D/t
ex=-210*bb**2*y**2/Dy**2-mu**2*y**2/(2*g**2)*(n-1+(1-r*mu*y/Dy)**2)
co=sp.series(sp.together(ex),y,0,11).removeO().coeff(y,10); print('coefficient of t^-10',float(co)); ok('-6.51999805e37',abs(float(co)/-6.51999805e37-1)<1e-8)
# ---- the pole argument: L of the reducible cubic
z,*xs=sp.symbols('z x1:18'); Pz=z**3-3*z*sum(x**2 for x in xs); X=[z,*xs]
Hs=sp.hessian(Pz,X); tr=sp.expand((Hs*Hs).trace()); ok('reducible cubic in 18 fields: 36 m z^2 + 72 x^2, not radial',sp.expand(tr-(36*18*z**2+72*sum(x**2 for x in xs)))==0)
print('PASS' if all(res) else 'FAIL'); raise SystemExit(not all(res))
