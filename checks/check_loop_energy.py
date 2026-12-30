"""Section 29: one-loop energies of a sign on the loop, for both halves of the Grassmannian.
python -B check_loop_energy.py   Exact integer mode counts (Laplace expansion of the Weyl determinant), then 60-digit sums (mpmath)."""
import numpy as np, itertools
from mpmath import mp, mpf, exp, log, pi
mp.dps=60; res=[]
def ok(n,c): res.append(bool(c)); print(('ok   ' if c else 'FAIL ')+n)
LM=78; NM=6000
rows=[]
for l1 in range(4,LM+1):
    x,y,z=np.array(list(itertools.combinations(range(l1-1,0,-1),3)),dtype=np.int64).reshape(-1,3).T
    m=(l1*l1+x*x+y*y+z*z-30<=NM)&((l1+x+y+z)%2==0); rows.append(np.stack([np.full(m.sum(),l1),x[m],y[m],z[m]],1))
L=np.concatenate(rows); L=L[(L%2).sum(1)==2]; n=(L**2).sum(1)-30
par=1-2*(L%2)
def I1(p,q): return (abs(p-q)==1).astype(np.int64)-(p+q==1)
def I3(p,q): return (abs(p-q)==3).astype(np.int64)-(p+q==3)
s0=np.zeros(len(L),np.int64); s1=s0.copy()
for i,k in itertools.combinations(range(4),2):
    u,v=[j for j in range(4) if j not in(i,k)]; sg=(-1)**(i+k+1)
    f=sg*(par[:,k]-par[:,i])*(par[:,v]-par[:,u])//4
    A1,B1=I1(L[:,i],L[:,k]),I1(L[:,u],L[:,v]); A3,B3=I3(L[:,i],L[:,k]),I3(L[:,u],L[:,v])
    s0+=f*A1*B1; s1+=f*((A1+A3)*B1+A1*(B1+B3))
base=s0[n==0][0]; assert abs(base)>=1
use=(s0!=0)|(s1!=0); L,n,s0,s1=L[use],n[use],s0[use],s1[use]
def F(l): 
    a,b,c,d=map(int,l); return a*b*c*d*(a*a-b*b)*(a*a-c*c)*(a*a-d*d)*(b*b-c*c)*(b*b-d*d)*(c*c-d*d)
def G(l):   # character at the reversal of one axis: rows l, l^3, l^5, (-1)^l l
    l=[int(q) for q in l]; t=0
    for i in range(4):
        o=[l[j] for j in range(4) if j!=i]; x,y,z=o; t+=(-1)**i*(-1)**l[i]*l[i]*(x*y*z*(x*x-y*y)*(x*x-z*z)*(y*y-z*z))
    return t
F0,G0=F((4,3,2,1)),G((4,3,2,1)); lev={}
for l,m,p,q in zip(L,n,s0,s1):
    fd,gd=F(l),G(l); assert fd%F0==0; fd//=F0; assert gd%G0==0; gd//=G0
    e=lev.setdefault(int(m),[0,0,0,0]); p=int(p)*int(base); q=int(q)*int(base); e[0]+=p*fd; e[1]+=q*fd; e[2]+=p*gd; e[3]+=q*gd
b2=int(base)**2; lev={k:[x//b2 if x%b2==0 else mpf(x)/b2 for x in v] for k,v in lev.items()}
T=[0,16,20,24,36,40,44,48]; print('first levels      n  scalar  one-form | second half: scalar one-form')
for k in T: print('               ',k,*lev.get(k,[0]*4))
ok('table 4 of the note, both rows',[lev.get(k,[0]*4)[0] for k in T]==[1,-27,0,42,308,0,-792,0] and [lev.get(k,[0]*4)[1] for k in T]==[0,-27,36,42,308,-594,-1584,1980])
ok('second half: 12 of the first 27 waves stay',(27+lev[16][2])//2==12)
# heat traces on a grid in log t; levels up to NM
ks=sorted(lev); cc=mpf(18)/5
def traces(t):
    q=exp(-cc*t); s=[mpf(0)]*4; w=mpf(1); last=0
    for k in ks:
        w*=q**(k-last); last=k; v=lev[k]
        for j in range(4): s[j]+=v[j]*w
    return s
h=mpf('0.04'); grid=[exp(-j*h) for j in range(-200,141)]      # t from 2981 down to 0.0037
K=[traces(t) for t in grid]
# trapezoid in log t, end point with half weight; beyond it only the constant wave is left
def integ(j,mu,step=1): return sum((mpf(1)/2 if i==0 else 1)*K[i][j]*exp(-mu*grid[i])*grid[i]**-2 for i in range(0,len(grid),step))*h*step + ((1-j%2)/(2*grid[0]**2) if mu<1e-6 else 0)
Cn=4*(4*pi)**2
for half,o in(('first half',0),('second half',2)):
    A=lambda mu:integ(o,mu); B=lambda mu:integ(o+1,mu); V=lambda mu:3*A(mu)+B(mu)
    A0,B0=A(0),B(0); U=2*A0+B0; print(half,': A(0)',mp.nstr(A0,9),' B(0)',mp.nstr(B0,9),' U',mp.nstr(U,9),' coarser grid',mp.nstr(integ(o,0,2),9), ' last grid term',mp.nstr(K[-1][o]*grid[-1]**-2,3))
    print('  gauge only E4-E0, E8-E0:',mp.nstr(24*U/Cn,8),mp.nstr(16*U/Cn,8))
    tab={}
    for x in(mpf('1e-9'),1,10,100,1000,5000):
        D=U+V(x)+A(64*x); S=96*(A(32*x)+A(48*x)); I4=(4*V(x)-V(5*x)-15*A(32*x)+6*A(48*x)-6*A(64*x))/Cn
        tab[float(x)]=(24*D+S)/Cn,(16*D+S)/Cn,I4; print('  p = eta =',mp.nstr(x,3),': E4-E0',mp.nstr(tab[float(x)][0],8),' E8-E0',mp.nstr(tab[float(x)][1],8),' E4-E8',mp.nstr(8*D/Cn,8),' I4',mp.nstr(I4,6))
    if o==0:
        ok('A(0), B(0)',abs(A0-mpf('151.7796736748'))<1e-7 and abs(B0+mpf('37.7993266406'))<1e-7)
        ok('table 5 and the light limit of table 7',abs(tab[1.0][0]-27.679505)<1e-5 and abs(tab[1.0][1]-19.528476)<1e-5 and abs(tab[10.0][0]-16.631506)<1e-5 and abs(tab[100.0][0]-10.137996)<1e-5 and abs(tab[1e-9][2]+1.6213)<1e-3 and abs(tab[1.0][2]-1.6396)<1e-3)
    ok(half+': order 0, 8, 4 at every mass tried',all(v[0]>v[1]>0 for v in tab.values()))
print('PASS' if all(res) else 'FAIL'); raise SystemExit(not all(res))
