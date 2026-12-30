"""Table 6 by a second continuation: Z(s) of the active nine directions at r=2/15, at two points near s=-2, with the
Abel-Plana formula and no Hurwitz function. The integral is continued by subtracting its first powers analytically."""
import one_loop_energy as q
from mpmath import *
mp.dps=58; LS=30
r=mpf(2)/15; NC=12; EPS=[mpf('0.1')*exp(2j*pi*(k+mpf(1)/2)/NC) for k in range(NC)]
store=[]
def fake(tail,first,mass,mult=None,CUT=81): store.append((tail,first,mass)); return [mpc(0)]*q.NC
real=q.series_sum; q.series_sum=fake
import builtins
try: q.active(r)
except Exception as e: print('collector stopped:',type(e).__name__)
q.series_sum=real
iso=[]
a=1-r; b=r/1232; u=a+448*b; v=a+196*b; iso=[(52,(a*40+64*b*308)/u),(273,(a+350*b)*(mpf(128)/(3*u)+mpf(64)/(3*v)))]
def ser(mass,p):
    q.LM=LS
    if mass[0]=='lin': o=q.spow(q.pad([mass[1],mass[2]]),p)
    else:
        M=q.pad(mass[1:3]); d=q.spow(q.pad(mass[3:6]),mpf(1)/2); o=[x+y for x,y in zip(q.spow([m+k for m,k in zip(M,d)],p),q.spow([m-k for m,k in zip(M,d)],p))]
    return o
def one(tail,first,mass,e,T0=41):
    c=[q.fr(x) for x in q.spec.poly(tail)]; p=2-e; T=first+11; tot=mpc(0)
    dim=lambda t: t*polyval(c[::-1],t*t)
    def G(t):
        if mass[0]=='lin': return dim(t)*exp(p*(2*log(t)+log(mass[1]+mass[2]/t**2)))
        z=1/t**2; m=mass[1]+mass[2]*z; s=sqrt(mass[3]+mass[4]*z+mass[5]*z*z); return dim(t)*exp(p*2*log(t))*(exp(p*log(m+s))+exp(p*log(m-s)))
    while T<T0: tot+=G(mpc(T)); T+=2
    T=mpf(T); s=ser(mass,p); al=[(c[k]*s[l],2*k+1+2*p-2*l) for k in range(8) for l in range(LS)]
    I=-sum(x*exp((y+1)*log(T))/(y+1) for x,y in al)
    # integral of the remainder with t=T/w
    rem=lambda w: (G(T/w)-sum(x*exp(y*log(T/w)) for x,y in al))*T/w**2
    I+=quad(rem,[mpf('0.12'),mpf('0.5'),1])+0       # remainder is O(w^(2 LS-21)); the piece below 0.12 is below 1e-25
    AP=1j*quad(lambda y:(G(T+2j*y)-G(T-2j*y))/expm1(2*pi*y),[0,1,3,7,14])
    return tot+I/2+G(T)/2+AP
import time
mp.dps=58; pts=[mpf('0.1'),mpf('-0.07')]
vec,sca=store[:2],store[2:]
def hur(items,e):
    q.EPS=[e]; q.NC=1; q.HZ.clear(); q.LM=56
    with mp.workdps(90): return sum(real(t,f,m)[0] for t,f,m in items)
for e in pts:
    for nm,it in (('vectors V,W',vec),('scalars A-F',sca)):
        q.LM=LS; t0=time.time(); x=sum(one(*k,e) for k in it); q.LM=56; y=hur(it,e)
        print('s=-2%+.2f'%float(e),nm,' Abel-Plana',nstr(x.real,18),' Hurwitz',nstr(y.real,18),' relative difference %.1e'%float(abs((x-y)/y)),flush=True)
