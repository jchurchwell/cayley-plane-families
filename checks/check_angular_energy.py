"""Appendix J and Figure 9: spectra from explicit matrices (FP64), potentials with mpmath, polynomial identities exact."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, sympy as sp, mpmath as mp, csv, itertools
from albert_algebra import *
mp.mp.dps=30
Q_=sp.Rational
W=np.sqrt(GRAM.astype(float))
one=np.zeros(27);one[:3]=1/np.sqrt(3); B0=np.linalg.svd(one[None,:])[2][1:]
def qv(th,R=1.0):
    q=np.zeros(27); q[:3]=[np.sqrt(2/3)*R*np.cos(th+2*np.pi*i/3) for i in (1,2,3)]; return q
def yuk(q):   # P0 L_q P0 on J0, orthonormal basis of the trace form
    L=(W[:,None]*(Lop(q)/2))/W[None,:]; return B0@L@B0.T
I=np.eye(27,dtype=np.int64)
gens=[]
for (i,j) in PAIRS:
    for k in range(8):
        A=Lop(I[i]);C=Lop(I[idx(i,j,k)]); D=(A@C-C@A).astype(float); D=(W[:,None]*D)/W[None,:]; gens.append(D)
nrm=[-np.trace(D@D) for D in gens]; print("-Tr_26 (D^2) of the 24 rotations (min,max):",min(nrm),max(nrm))
Gm=np.array([[-np.trace(a@b) for b in gens] for a in gens]); print("Gram matrix diagonal:",np.allclose(Gm,np.diag(np.diag(Gm))))
for th in (0,np.pi/12,np.pi/6,0.37):
    q=qv(th); ev=np.sort(np.linalg.eigvalsh(yuk(q))); ex=np.sort(np.concatenate([np.repeat(-q[:3]/2,8),[1/np.sqrt(6),-1/np.sqrt(6)]]))
    qn=W*q; V=np.array([D@qn for D in gens])/np.sqrt(24); m=np.sort(np.linalg.eigvalsh(V@V.T)); exg=np.sort(np.repeat([(q[a]-q[b])**2/12 for a,b in PAIRS],8))
    print("theta=%.4f q=%s  Yukawa spectrum ok %s ; vector squared masses ok %s ; sums"%(th,np.round(q[:3],4),np.allclose(ev,ex),np.allclose(m,exg)),(ev**2).sum()*3/7,(ev**4).sum()*36/11,m.sum()/2,(m**2).sum()*4)
# exact polynomial identities
q1,q2,u,R2,z=sp.symbols('q1 q2 u R2 z'); q3=-q1-q2; qs=[q1,q2,q3]; r2=sp.expand(sum(a**2 for a in qs)); zz=sp.expand((q1*q2*q3)**2)
print("prod(u+q^2):",sp.expand(sp.prod([u+a**2 for a in qs])-(u**3+r2*u**2+r2**2*u/4+zz))==0)
print("prod(u+(qi-qj)^2):",sp.expand(sp.prod([u+(a-b)**2 for a,b in itertools.combinations(qs,2)])-(u**3+3*r2*u**2+Q_(9,4)*r2**2*u+r2**3/2-27*zz))==0)
print("sum q^6 = R^6/4+3z:",sp.expand(sum(a**6 for a in qs)-r2**3/4-3*zz)==0)
def qm(th): return [mp.sqrt(mp.mpf(2)/3)*mp.cos(th+2*mp.pi*i/3) for i in range(3)]
def wlog(w): return mp.mpf(0) if w==0 or abs(w)<mp.mpf(10)**-26 else w*w*mp.log(w)
pre=1/(64*mp.pi**2)
def Vf(th,y=1):
    q=qm(th); return -2*pre*(8*sum(wlog(y*y*a*a/4) for a in q)+2*wlog(mp.mpf(y)**2/6))
def Vg(th,g=1):
    q=qm(th); return 3*pre*8*sum(wlog(g*g*(q[a]-q[b])**2/12) for a,b in PAIRS)
def Vpair(th,y,M):
    q=qm(th); lam=[-a/2 for a in q for _ in range(8)]+[1/mp.sqrt(6),-1/mp.sqrt(6)]
    return -2*pre*sum(wlog((M+s*y*l)**2) for l in lam for s in (1,-1))
for n,th in (("Spin(9)",0),("midpoint",mp.pi/12),("Spin(8), det 0",mp.pi/6)): print("%-16s fermion %s gauge %s"%(n,mp.nstr(Vf(th),10),mp.nstr(Vg(th),10)))
df=Vf(mp.pi/6)-Vf(0);dg=Vg(mp.pi/6)-Vg(0); print("differences",mp.nstr(df,9),mp.nstr(dg,9),"sum",mp.nstr(df+dg,9))
y,g=mp.mpf(1)/2,mp.mpf(1)/10
d1=Vpair(mp.pi/6,y,1)-Vpair(0,y,1); d2=Vg(mp.pi/6,g)-Vg(0,g)
print("massive pair M=1,y=1/2,g=1/10: pair",mp.nstr(d1,8),"gauge",mp.nstr(d2,8),"total",mp.nstr(d1+d2,8))
print("coupling condition y^6 R^2 =",mp.nstr(y**6,6)," 60 g^4 M^2 =",mp.nstr(60*g**4,6)," M > yR/sqrt6 =",mp.nstr(y/mp.sqrt(6),5))
# monotone on a grid
rows=[]
N=61
for k in range(N):
    th=mp.pi/6*k/(N-1); c=qm(th)
    rows.append([float(th*180/mp.pi),float((c[0]*c[1]*c[2])**2)]+[float(1e4*(Vf(th)-Vf(0))),float(1e4*(Vg(th)-Vg(0))),float(1e4*(Vf(th)+Vg(th)-Vf(0)-Vg(0))),float(1e8*(Vpair(th,y,1)-Vpair(0,y,1))),float(1e8*(Vg(th,g)-Vg(0,g))),float(1e8*(Vpair(th,y,1)+Vg(th,g)-Vpair(0,y,1)-Vg(0,g)))])
a=np.array(rows); print("monotone: massless fermion, gauge, sum up:",[(np.diff(a[:,i])>0).all() for i in (2,3,4)]," massive total down:",(np.diff(a[:,7])<0).all())
with open('data/fig09_one_loop.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['theta_degrees','z_det_squared','massless_fermion_change_x1e4','massless_gauge_change_x1e4','massless_total_change_x1e4','massive_pair_fermion_change_x1e8','massive_gauge_change_x1e8','massive_total_change_x1e8']); w.writerows([[repr(float('%.10g'%t)) for t in r] for r in rows])
# scale independence
print("mu independence: sum m^4 at three angles, pair:",[mp.nstr(sum((1+s*y*l)**4 for l in [-c/2 for c in qm(t) for _ in range(8)]+[1/mp.sqrt(6),-1/mp.sqrt(6)] for s in (1,-1)),15) for t in (0,0.2,0.5)])
# curvature
def integ(f): return mp.quad(f,[0,0.01,0.1,1,10,100,mp.inf])
aa,bb=mp.mpf(1)/4,mp.mpf(1)/12
def Vp(z): return -1/(16*mp.pi**2)*integ(lambda t:t*(8*aa**3/(t*(t+aa/2)**2+aa**3*z)+324*bb**3/(t*(t+3*bb/2)**2+27*bb**3*(mp.mpf(1)/54-z))))
A=4*mp.log(4)-3; s9=(mp.mpf(3)/2+A/3)/(48*mp.pi**2); s8=-(1+A/2)/(48*mp.pi**2)
print("curvature Spin(9): closed",mp.nstr(s9,9),"integral",mp.nstr(-Vp(mp.mpf(1)/54)/3,9)," Spin(8): closed",mp.nstr(s8,9),"integral",mp.nstr(Vp(mp.mpf(0))/3,9))
X,Y=mp.mpf('0.7'),mp.mpf('0.2'); print("integral formula:",mp.nstr(integ(lambda t:t/((t+X)**2*(t+Y))),12),mp.nstr((Y*mp.log(Y/X)-Y+X)/(Y-X)**2,12))
# direct Hessian on S^25 of d and of z (exact quadratic form)
for name,q in (("Spin(9)+",np.array([2,-1,-1])/np.sqrt(6)),("Spin(9)-",-np.array([2,-1,-1])/np.sqrt(6)),("det 0",np.array([1,0,-1])/np.sqrt(2))):
    x=np.zeros(27);x[:3]=q; n=W*x; H=np.sqrt(54)*2*((W[:,None]*(Lop(x)/2))/W[None,:]); C=np.prod(q); d=np.sqrt(54)*C
    P=np.eye(27)-np.outer(n,n)-np.outer(np.concatenate([np.ones(3)/np.sqrt(3),np.zeros(24)]),np.concatenate([np.ones(3)/np.sqrt(3),np.zeros(24)]))
    Hs=P@(H-3*d*np.eye(27))@P; ev=np.linalg.eigvalsh(Hs); v,c=np.unique(np.round(ev,8)+0.0,return_counts=True)
    qq=W*(Lop(x)@x/2); grad=np.sqrt(54)*P@qq; print(name,"d=%.3f |grad d|^2=%.6f 9(1-d^2)=%.6f Hessian of d on S25 (incl. two zeros from projection):"%(d,grad@grad,9*(1-d*d)),dict(zip(v,c)))
# |grad C|^2 = R^4/6 on random dense input
rng=np.random.default_rng(1); x=rng.standard_normal(27); x[:3]-=x[:3].mean(); sq=Lop(x)@x/2; s0=sq.copy(); s0[:3]-=sq[:3].mean(); print("|grad C|^2/(tr Q^2)^2 on a dense input:",(GRAM*s0*s0).sum()/(GRAM*x*x).sum()**2)
# instanton
short=[tuple(s*(i==j) for j in range(4)) for i in range(4) for s in (1,-1)]+[tuple(Q_(s,2) for s in sg) for sg in itertools.product((1,-1),repeat=4)]
pair=[a[0]+a[1] for a in short]+[0,0]; print("26 against the long coroot (1,1,0,0):",{int(v):pair.count(v) for v in set(pair)},"; i^6 =",(1j)**6)
# series
h=sp.symbols('h',positive=True); f=h**4*sp.log(h**2); print("h^(6) =",sp.simplify(sp.diff(f,h,6)),", h^(8) =",sp.simplify(sp.diff(f,h,8)))
slope=-Q_(2,64)*2*Q_(-48,720)*8*Q_(1,64)*3; print("leading slope of the pair: y^6/M^2/pi^2 *",slope,"= 1/640:",slope==Q_(1,640))
b=Q_(3,2); print("vector slope bound: g^4/(pi^2 R^2) *",27*3*8*(2/b)/(64*144)," = 3/32:",27*3*8*(2/b)/(64*144)==Q_(3,32)," ratio 640*3/32 =",640*Q_(3,32))
print("20 dimensions: [phi]=",(20-2)//2," 6*9=54, 20-54 =",20-54," [y] = 20-9-19 =",20-9-19," y^6 Lambda^14: ",6*(-8)+14)
