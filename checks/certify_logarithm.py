"""Appendix E: the bound -1320 < 64 pi^2 D(r) < -1140 for 0<=r<1, in exact rational arithmetic.
Polynomials in y=eta, z=1/t^2, common denominator [(1+448y)(1+196y)(1+256y)]^66."""
from fractions import Fraction as F
from math import comb
import cayley_spectra as spec
def pm(p,q):
    o=[0]*(len(p)+len(q)-1)
    for i,x in enumerate(p):
        if x:
            for j,y in enumerate(q): o[i+j]+=x*y
    return o
def pa(p,q,s=1):
    n=max(len(p),len(q)); return [(p[i] if i<len(p) else 0)+s*(q[i] if i<len(q) else 0) for i in range(n)]
u,v,w=[1,448],[1,196],[1,256]
def ppow(p,n):
    o=[1]
    for _ in range(n): o=pm(o,p)
    return o
uv=pm(u,v); LZ=11
# bernoulli polynomial for zeta(-n,a) = -B_{n+1}(a)/(n+1)
B=[F(1)]
for n in range(1,24): B.append(-sum(comb(n+1,k)*B[k] for k in range(n))/(n+1))
def bern(n,x): return sum(comb(n,k)*B[k]*x**(n-k) for k in range(n+1))
def Hz(s,T): n=-s; assert n>=0; return F(2)**n*(-bern(n+1,F(T,2))/(n+1))
C0=lambda tail: sum((x+y)**2 for x,y in zip(tail,(5,3,1)))-156
# exact constant part (fermions and state 3): linear masses with unit slope
def hom(name,shift):
    tot=F(0)
    for a,tail,ms in spec.towers(name)[0]:
        c=spec.poly(tail); q=C0(tail)+shift; T=a+11+2*(len(ms)-1)
        for i,m in enumerate(ms[:-1]):
            t=a+11+2*i; tot+=m*spec.dimF4((t-11,)+tail)*(t*t+q)**2
        s=F(0)
        for k,x in enumerate(c):
            j=2*k+1; l=(j+5)//2
            s+=x*(Hz(-4-j,T)+2*q*Hz(-2-j,T)+q*q*Hz(-j,T)-F(q)**l*F(2*(-1)**(l-1),l*(l-1)*(l-2))/4)
        tot+=ms[-1]*s
    return tot
f3,f0,z1,z16=hom('SS',0),hom('S16',36),hom('1',0),hom('16',0)
const=2*(16*f3-256*f0)-9*(2*z1+z16)
print('fermion Z(-2): three',16*f3,' transferred',256*f0); print('nine inactive',9*(2*z1+z16))
print('first three terms',const,'paper -20405180810740162813/16939150628400000 equal:',const==F(-20405180810740162813,16939150628400000))
# mass data, a=1,b=y. each: list by z-power of polynomials in y, plus denominator powers (du,dv,dw)
def line(slope,cst,tail):   # (slope*E+cst)/den, E=t^2+c -> F= slope + (slope*c+cst) z
    c=C0(tail); return [slope,pa([c*x for x in slope],cst)]
def scale(p,k): return [k*x for x in p]
ser=[]
ser.append(('V',(0,0,0),2,3,'lin',line([1,224],[-32,-3584],(0,0,0)),(0,0,1)))
ser.append(('W',(1,1,1),3,3,'lin',line([1,224],[-32,-3584],(1,1,1)),(0,0,1)))
A=[1,392]; sl=pa(scale(v,F(8,9)),scale(u,F(1,9))); cs=pa(scale(v,F(-384,9)),scale(u,F(96,9)))
ser.append(('A',(0,0,0),4,1,'lin',line(pm(A,sl),pm(A,cs),(0,0,0)),(1,1,0)))
ser.append(('D',(2,2,0),4,1,'lin',line([1,160],[-32,-2176],(2,2,0)),(0,1,0)))
ser.append(('E',(3,1,1),5,1,'lin',line([1,172],[-32,-1504],(3,1,1)),(0,1,0)))
ser.append(('F',(2,2,2),6,1,'lin',line([1,168],[-32,-1792],(2,2,2)),(0,1,0)))
# pairs: trace t2=2m, det p, both as polynomials in z over den uv (trace) and (uv)^2 (det)
def zp(a,b):
    o=[[0]]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b): o[i+j]=pa(o[i+j],pm(x,y))
    return o
x=line([1,F(1216,3)],[-32,-9472],(2,0,0)); yy=line([1,F(512,3)],[-32,-1408],(2,0,0))
trB=[pa(pm(x[i],v),pm(yy[i],u)) for i in range(2)]
c=C0((2,0,0)); e2=[[1],[2*c],[c*c-5184]]
detB=[pa(pm(p,uv),scale(pm([0,0,F(512,9)],pm(uv,[1])),-1*k[0])) for p,k in zip(zp(x,yy),e2)]   # x*y - o, over (uv)^2
ser.append(('B',(2,0,0),4,1,'pair',(trB,detB),(1,1,0)))
trC=[scale(p,2) for p in line([1,604,78512],[-32,-16320,-1189888],(1,1,1))]
detC=[pm(p,u) for p in zp(line([1,224],[-32,-3584],(1,1,1)),line([1,536,61152],[-32,-14720,-852992],(1,1,1)))]     # over u v^2 -> multiply by u
ser.append(('C',(1,1,1),5,1,'pair',(trC,detC),(1,1,0)))
N=66
den=pm(uv,w); DEN=ppow(den,N); print('denominator degree',len(DEN)-1,'coefficients',len(DEN),'all positive',min(DEN)>0)
num=[0]
UP=[ppow(u,k) for k in range(N+1)]; VP=[ppow(v,k) for k in range(N+1)]; WP=[ppow(w,k) for k in range(N+1)]
import functools
@functools.lru_cache(None)
def rest(du,dv,dw): return pm(pm(UP[N-du],VP[N-dv]),WP[N-dw])
def acc(p,d):
    global num
    num=pa(num,pm(p,rest(*d)))
def dp(d,k): return tuple(k*x for x in d)
errtot=F(0); R=sum(F(2,k*(k-1)*(k-2))*F(2,5)**k for k in range(N+1,N+400));
sup=0
for nm,tail,a,mu,kind,dat,d in ser:
    cf=spec.poly(tail); T=a+11; dd=ppow(u,d[0]); dd=pm(pm(dd,ppow(v,d[1])),ppow(w,d[2]))
    # power sums s_k of x=F-1, as z-series (list of y-polys) over dd^k
    if kind=='lin':
        X=[pa(dat[0],dd,-1),dat[1]]; mult=1
        Sk=[ [[1]] ]
        for k in range(1,N+1): Sk.append(zp(Sk[-1],X)[:LZ])
        P=[pm(dat[0],dat[0]),scale(pm(dat[0],dat[1]),2),pm(dat[1],dat[1])]
    else:
        tr,det=dat; mult=2
        s1=[pa(tr[0],scale(dd,2),-1),tr[1]]                              # sum x
        p2=[pa(pa(det[0],pm(tr[0],dd),-1),pm(dd,dd)),pa(det[1],pm(tr[1],dd),-1),det[2]]  # product x1x2 = det - tr +1
        Sk=[[[2]],s1]
        for k in range(2,N+1):
            A1=zp(s1,Sk[-1]); A2=zp(p2,Sk[-2]); n=max(len(A1),len(A2)); A1+=[[0]]*(n-len(A1)); A2+=[[0]]*(n-len(A2))
            Sk.append([pa(x1,x2,-1) for x1,x2 in zip(A1,A2)][:LZ])
        t2=zp(tr,tr); P=[pa(t2[i],scale(det[i],2),-1) for i in range(3)]
    for k,c in enumerate(cf):
        j=2*k+1; l=(j+5)//2
        for i in range(3): acc(scale(P[i],mu*c*Hz(2*i-4-j,T)),dp(d,2))
    for K in range(3,N+1):
        tot=[0]
        for k,c in enumerate(cf):
            l=k+3
            if l<len(Sk[K]): tot=pa(tot,scale(Sk[K][l],-mu*c/4*F(2*(-1)**(K-1),K*(K-1)*(K-2))))
        acc(tot,dp(d,K))
    errtot+=sum(mu*mult*abs(c)*R*1024**(k+3)/4 for k,c in enumerate(cf))
    # sup of |F-1| on the disk by coefficient comparison and by sampling
    q=F(1,1024)
    def ratio(ps,dn,ks):   # sum over z-powers |coef|*q^i compared with the denominator coefficients
        n=len(dn); top=[sum(abs(p[i]) if i<len(p) else 0 for p in [])for i in range(n)]
        top=[sum((abs(p[i]) if i<len(p) else 0)*q**k for k,p in enumerate(ps)) for i in range(n)]
        assert all(len(p)<=n or not any(p[n:]) for p in ps); return max(F(t)/x for t,x in zip(top,dn))
    if kind=='lin': b=float(ratio(X,dd,None))
    else:
        dis=[pa(scale(x1,1),scale(x2,4),-1) for x1,x2 in zip(zp(s1,s1),p2)]   # 4d
        b=float(ratio(s1,dd,None))/2+float(ratio(dis,pm(dd,dd),None))**.5/2
    sup=max(sup,b); print(nm,'bound on |F-1| for |z|<=1/1024, y>=0: %.4f'%b)
acc([52*x for x in pm([40,64*308],[40,64*308])],(2,0,0))
iso=pm([1,350],pa(scale(v,F(128,3)),scale(u,F(64,3)))); acc(scale(pm(iso,iso),273),(2,2,0))
num=pa(num,scale(DEN,const));
while num and num[-1]==0: num.pop()
print('numerator degree',len(num)-1)
rat=[n/F(dn) for n,dn in zip(num,DEN)]
print('ratios: number',len(rat),' min %.6f max %.6f'%(float(min(rat)),float(max(rat))),' index of min',rat.index(min(rat)),'of max',rat.index(max(rat)))
tail=F(2,(N+1)*N*(N-1))*F(2,5)**(N+400)/(1-F(2,5)); print('total truncation error bound %.4e (paper 3.31e-15); largest |F-1| bound %.4f (paper < 0.4)'%(float(errtot),sup))
print('certified: ',-1320<min(rat)-errtot,max(rat)+errtot<-1140, ' tighter certified integers:',float(min(rat)),float(max(rat)))
def D(y):
    n=dn=F(0)
    for c in reversed(num): n=n*y+c
    for c in reversed(DEN): dn=dn*y+c
    return n/dn
out=[]
for i in range(0,1000,5):
    r=F(i,1000); out.append((float(r),float(D(r/(1232*(1-r))))))
out.append((1.0,float(rat[-1])))
print('r=0',out[0],' 2/15 %.9f'%float(D(F(2,15)/(1232*F(13,15)))),' limit r=1 %.6f'%out[-1][1])
m=min(out,key=lambda x:x[1]); M=max(out,key=lambda x:x[1]); print('scan minimum',m,'maximum',M)
fine=[(float(F(i,20000)),float(D(F(i,20000)/(1232*(1-F(i,20000)))))) for i in range(18200,19400,10)]; print('refined minimum',min(fine,key=lambda x:x[1]))
early=[(float(F(i,20000)),float(D(F(i,20000)/(1232*(1-F(i,20000)))))) for i in range(0,400,20)]; print('near zero',early[:4],' max there',max(early,key=lambda x:x[1]))
