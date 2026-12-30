"""Table 6 and Figure 6: Z(-2), Z'(-2) and the one-loop energies, with 90 working digits.
Z(s) is evaluated on a circle around s=-2. The value and the derivative follow from Cauchy's formula, so no pole
bookkeeping enters. The tail of each series is a sum of Hurwitz zeta functions."""
import sys
from mpmath import mp, mpf, mpc, zeta, pi, log, exp, sqrt, binomial, quad, inf, nstr, findroot
from fractions import Fraction as F
import cayley_spectra as spec
mp.dps=90
NC=22; EPS=[mpf('0.02')*exp(2j*pi*(k+mpf(1)/2)/NC) for k in range(NC)]; LM=56
fr=lambda x: mpf(x.numerator)/x.denominator if isinstance(x,F) else mpf(x)
def smul(a,b):
    o=[mpc(0)]*LM
    for i,x in enumerate(a):
        if x==0: continue
        for j in range(LM-i): o[i+j]+=x*b[j]
    return o
def spow(a,p):          # power series a(z)^p
    o=[mpc(0)]*LM; o[0]=exp(p*log(a[0]))
    for n in range(1,LM): o[n]=sum((p*k-(n-k))*a[k]*o[n-k] for k in range(1,min(n,len(a)-1)+1))/(n*a[0])
    return o
def pad(l): return [mpc(x) for x in l]+[mpc(0)]*(LM-len(l))
HZ={}
def hz(i,k,T):
    if (i,k,T) not in HZ:
        z=2*(EPS[i]-2)+k
        with mp.workdps(300 if T%2==0 else 100): HZ[(i,k,T)]=mpf(2)**(-z)*zeta(z,mpf(T)/2)   # integer argument: the library subtracts a partial sum
    return HZ[(i,k,T)]
def cauchy(v):
    z0=sum(v)/NC; z1=sum(x/e for x,e in zip(v,EPS))/NC
    assert abs(z0.imag)<mpf(10)**-30 and abs(z1.imag)<mpf(10)**-28,(z0,z1)
    return z0.real,z1.real
def tail_vals(c,mass,T0):
    """mass: list of ('lin',A,B): m2=A t^2+B ; or ('pair',M0,M1,d0,d1,d2): m2=t^2[M0+M1 z +- sqrt(d0+d1 z+d2 z^2)]"""
    out=[]
    for i,e in enumerate(EPS):
        p=2-e
        if mass[0]=='lin': ser=spow(pad([mass[1],mass[2]]),p)
        else:
            M=pad(mass[1:3]); d=pad(mass[3:6])
            # symmetric sum 2 sum_k binom(p,2k) M^(p-2k) d^k is slowly convergent; use the square root series instead
            if mass[3]==0 and mass[4]==0 and mass[5]==0: ser=[2*x for x in spow(M,p)]
            else:
                q=spow(d,mpf(1)/2); ser=[x+y for x,y in zip(spow([m+k for m,k in zip(M,q)],p),spow([m-k for m,k in zip(M,q)],p))]
        out.append(sum(fr(c[k])*ser[l]*hz(i,2*l-(2*k+1),T0) for k in range(len(c)) for l in range(LM)))
    return out
def masses(mass,t):
    if mass[0]=='lin': return [mass[1]*t*t+mass[2]]
    z=1/mpf(t)**2; m=mass[1]+mass[2]*z; q=sqrt(mass[3]+mass[4]*z+mass[5]*z*z); return [t*t*(m+q),t*t*(m-q)]
def series_sum(tail,first,mass,mult=None,CUT=81):
    c=spec.poly(tail); t=first+11; v=[mpc(0)]*NC; n=0; last=mult[-1] if mult else 1
    while t<CUT:
        m=1 if mult is None else mult[min(n,len(mult)-1)]
        if m:
            g=m*spec.dimF4((t-11,)+tail)
            for y in masses(mass,mpf(t)):
                if y==0: continue
                assert y>0; ly=log(y)
                for i,e in enumerate(EPS): v[i]+=g*exp((2-e)*ly)
        t+=2; n+=1
    return [a+last*b for a,b in zip(v,tail_vals(c,mass,t))]
def add(*vs): return [sum(x) for x in zip(*vs)]
def C0(tail): return sum((x+y)**2 for x,y in zip(tail,(5,3,1)))-156
def homog(name,shift,CUT=81):
    return cauchy(add(*[series_sum(tail,a,('lin',mpf(1),mpf(C0(tail)+shift)),ms,CUT) for a,tail,ms in spec.towers(name)[0]]))
def active(r,CUT=81):
    a=1-r; b=r/1232; u=a+448*b; v=a+196*b; w=a+256*b; q=lambda tail:C0(tail)
    U1,U0=a+224*b,-32*a-3584*b
    lin=lambda s,k,tail: ('lin',mpf(s),mpf(s*q(tail)+k))
    V=[series_sum((0,0,0),2,lin(U1/w,U0/w,(0,0,0)),None,CUT),series_sum((1,1,1),3,lin(U1/w,U0/w,(1,1,1)),None,CUT)]
    sc=[]
    h=a+392*b; sc.append(series_sum((0,0,0),4,lin(h*(mpf(8)/(9*u)+mpf(1)/(9*v)),h*(-mpf(384)/(9*u)+mpf(96)/(9*v)),(0,0,0)),None,CUT))
    sc.append(series_sum((2,2,0),4,lin((a+160*b)/v,(-32*a-32*68*b)/v,(2,2,0)),None,CUT))
    sc.append(series_sum((3,1,1),5,lin((a+172*b)/v,(-32*a-4*376*b)/v,(3,1,1)),None,CUT))
    sc.append(series_sum((2,2,2),6,lin((a+168*b)/v,(-32*a-56*32*b)/v,(2,2,2)),None,CUT))
    # pair B
    def pair(m1,m0,d2,d1,d0,tail):   # m=m1 E+m0 ; d=d2 E^2+d1 E+d0 ; E=t^2+c
        c=q(tail); return ('pair',m1,m1*c+m0,d2,2*c*d2+d1,d2*c*c+d1*c+d0)
    x1,x0=(a+mpf(64*19)/3*b)/u,(-32*a-64*148*b)/u; y1,y0=(a+mpf(512)/3*b)/v,(-32*a-128*11*b)/v; o=512*b*b/(9*u*v)
    D1,D0=(x1-y1)/2,(x0-y0)/2
    sc.append(series_sum((2,0,0),4,pair((x1+y1)/2,(x0+y0)/2,D1*D1+o,2*D1*D0,D0*D0-5184*o,(2,0,0)),None,CUT))
    m1,m0=(a*a+604*a*b+78512*b*b)/(u*v),-(32*a*a+16320*a*b+1189888*b*b)/(u*v)
    k=v*v*u; p1,p0=(a*a+536*a*b+61152*b*b)/k,-(32*a*a+14720*a*b+852992*b*b)/k
    if b==0: d=(mpf(0),)*3
    else: d=(m1*m1-U1*p1,2*m1*m0-U1*p0-U0*p1,m0*m0-U0*p0)
    sc.append(series_sum((1,1,1),5,pair(m1,m0,d[0],d[1],d[2],(1,1,1)),None,CUT))
    iso=[(52,(a*40+64*b*308)/u),(273,(a+350*b)*(mpf(128)/(3*u)+mpf(64)/(3*v)))]
    sc.append([sum(g*exp((2-e)*log(y)) for g,y in iso) for e in EPS])
    return cauchy(add(*V)),cauchy(add(*sc))
K=64*pi**2
Vp=lambda z:-(z[1]+mpf(3)/2*z[0])/K
if __name__=='__main__':
    s=lambda x,n=13: nstr(x,n)
    f3,f0=homog('SS',0),homog('S16',36); F3,F0=-32*Vp(f3),-512*Vp(f0)
    print('Fermion towers A3',s(F3),' Ap',s(F0),' diff',s(F3-F0),'  paper -4.015240 -4.619356 +0.604116')
    print('  per 16: Z(-2)',s(f3[0],20),' Zprime(-2)',s(f3[1],20))
    z1,z16=homog('1',0),homog('16',0); B3=9*(2*Vp(z1)+Vp(z16)); print('Nine gauge A3',s(B3),'  paper +0.336243')
    n9,n16,n128=[homog(x,-32) for x in ('9','16','128')]
    print('Yang-Mills Ap from 2m9+m16+m128 at E-32:',s(2*Vp(n9)+Vp(n16)+Vp(n128)))
    vec3=9*z1[0]; print('vector zeta A3',s(vec3,14),' paper 218.617260499')
    LF=-32*0+0; first3=2*(16*f3[0]-256*f0[0])-9*(2*z1[0]+z16[0]);
    fx=F(-20405180810740162813,16939150628400000); print('first three terms of 64pi^2 D:',s(first3,20),' paper',s(fr(fx),20))
    rows=[]
    for r,nm in ((mpf(0),'0'),(mpf(2)/15,'2/15'),(mpf(1)/2,'1/2'),(mpf(2)/3,'2/3'),(mpf(9)/10,'9/10'),(mpf(99)/100,'99/100')):
        ve,sc=active(r); B0=3*Vp(ve)+Vp(sc); A=F3-F0+B3-B0; sh=2*(vec3-ve[0])/K
        D64=first3+3*ve[0]+sc[0]; D=D64/K
        rows.append((nm,r,A,D,A+sh,D64)); print('r=%-6s Ap gauge %s  A %s  D %s  A+shift %s  shift %s  64pi^2D %s vecZ %s'%(nm,s(B0),s(A),s(D),s(A+sh),s(sh),s(D64),s(ve[0])))
        if nm=='2/15':
            print('   Table 6: fixed',s(F3+B3,8),s(F0+B0,8),s(A,11),' alternative',s(F3+B3+2*vec3/K,8),s(F0+B0+2*ve[0]/K,8),s(A+sh,11))
            print('   paper  : -3.678997 -3.178358 -0.500638527 ; -2.986792 -3.169641 +0.182849 ; log -1.849392407 ; shift 0.683487608')
            v2,s2=active(r,101); print('   other cut: change',nstr(abs(v2[1]-ve[1])+abs(s2[1]-sc[1]),3),nstr(abs(v2[0]-ve[0])+abs(s2[0]-sc[0]),3))
    f3b=homog('SS',0,101); print('fermion other cut: change',nstr(abs(f3b[1]-f3[1]),3))
