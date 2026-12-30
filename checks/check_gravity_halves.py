"""One-loop energy density of gravity and the 27 scalars on both three-family quotients, minus the cover.
python -B check_gravity_halves.py    a few seconds; --deep uses the larger cutoff. Needs mpmath.
The last lines add the particle contributions, which are entered as numbers and not computed here.
"""

# --- kernel ---
"""Signed multiplicities on the two-sheeted cover. Longest-weight convention C4.
Eigenvalue in background units is 18 n / 5.
"""
from collections import defaultdict
from itertools import combinations
from math import prod
def fac(l):
    return prod(l)*prod(i*i-j*j for i,j in combinations(l,2))
def dim(l):
    d,r=divmod(fac(l),fac((4,3,2,1)))
    assert not r and d>0
    return d
fund=[(1,0),(-1,0),(0,1),(0,-1)]
def spectrum(L):
    # even labels 2(u+2), 2(v+1). Odd labels 2a+1,2b+1.
    spec=defaultdict(lambda:[0,0])
    for a in range(1,L+1):
        for b in range(a):
            cand=defaultdict(lambda:[0,0])
            for i in [a-1,a-2]:
                for j in [b,b-1]:
                    if i<j or j<0:continue
                    cand[i,j][0]+=1
                    for x,y in fund:
                        if i+x>=j+y>=0:cand[i+x,j+y][1]+=1
            for (u,v),(s,f) in cand.items():
                l=(2*u+4,2*v+2,2*a+1,2*b+1)
                sign=(-1)**(1+sum(x<y for x,y in combinations(l,2)))
                l=sorted(l,reverse=True)
                n=sum(x*x for x in l)-30
                val=sign*dim(l)
                spec[n][0]+=s*val
                spec[n][1]+=f*val
    return dict(sorted(spec.items()))

# --- modes ---
"""Exact representation counts and the ambient-flat to extrinsic inverse problem.
Coordinates n, t, polynomial variables here are in units 18/5.
"""
from collections import Counter,defaultdict
from itertools import combinations,product
from math import isqrt,prod
from fractions import Fraction as F
rho=(4,3,2,1)
def energy(l):return sum(k*k for k in l)-30
def label(l):return tuple(a-b for a,b in zip(l,rho))
def spherical(l):
    a,b,c,d=label(l)
    return (-1)**(a+c) if a==b and c==d else 0
def order(l):
    return (-1)**sum(a<b for a,b in combinations(l,2))
def ambient(limit):
    out=defaultdict(lambda:{1:Counter(),-1:Counter()})
    # 27 in Sp(4) = primitive second exterior power. Weight zero times 3.
    wts=[(0,)*4]*3
    for i,j in combinations(range(4),2):
        for x,y in product([1,-1],repeat=2):
            w=[0]*4;w[i]=x;w[j]=y;wts.append(tuple(w))
    for a in range(isqrt(limit+30)+3):
        for b in range(a+1):
            s=(a+4,a+3,b+2,b+1); e=energy(s)
            if e>limit+4*isqrt(limit+30)+10:continue
            # sign of scalar harmonic times ambient sign line
            par=-(-1)**(a+b)
            for w in wts:
                m=tuple(x+y for x,y in zip(s,w))
                if 0 in m or len(set(m))!=4:continue
                l=tuple(sorted(m,reverse=True))
                n=energy(l)
                if n<=limit:out[l][par][e-n]+=order(m)
    for p in out.values():
        for parity in p:
            assert min(p[parity].values(),default=0)>=0
            p[parity]=list(p[parity].elements())
    return out
def twist(limit):
    # On the switched element, trace on Sym^2_0(tangent) is chi4^2-1.
    out={}
    def step(c):
        d=Counter()
        for (u,v),b in c.items():
            for i,j in [(u+1,v),(u-1,v),(u,v+1),(u,v-1)]:
                if i>=j>=0:d[i,j]+=b
        return d
    for a in range(1,isqrt(limit+30)//2+1):
        for b in range(a):
            f=Counter((i,j) for i in [a-1,a-2] for j in [b,b-1] if i>=j>=0)
            v=step(f)
            q=step(v); q.subtract(f)
            for u,w in set(f)|set(v)|set(q):
                ls=(2*u+4,2*w+2,2*a+1,2*b+1); l=tuple(sorted(ls,reverse=True))
                if energy(l)>limit:continue
                out[l]=tuple(-order(ls)*c[u,w] for c in [f,v,q])
    return out
def blocks(limit):
    amb=ambient(limit);tw=twist(limit)
    for l in sorted(set(amb)|set(tw),key=lambda l:(energy(l),l)):
        n=energy(l)
        f,v,q=tw.get(l,(0,0,0))
        assert f==spherical(l)
        data=[]
        for par in [1,-1]:
            r=int(par==f)
            ts=amb[l][par]
            # trace: diagonal shifts 16 (radial), -4 (vector), 0 (shapes)
            d,rem=divmod(16*r-sum(ts),4)
            m=len(ts)-r-d
            assert rem==0 and d>=0 and m>=0,(l,r,ts,d,m)
            data.append((r,d,m,sorted(ts)))
        assert data[0][2]==data[1][2] and data[0][1]-data[1][1]==v,(l,data,v)
        if (f or v or q or data[0]!=data[1]):
            yield n,l,(f,v,q),data

# --- second ---
"""Second free exchange: compose complement with conjugation by r=diag(-1,1,1,1)
on quaternionic 4-space. Insert its character on every Sp(4) multiplet.
"""
def numer(l):
    # Confluent symplectic Weyl sine formula, angles (0,0,0,pi).
    v=0
    for k,x in enumerate(l):
        m=l[:k]+l[k+1:]
        v+=(-1)**(k+x)*prod(y*y-z*z for y,z in combinations(m,2))
    return v*prod(l)
def char(l):
    c,r=divmod(numer(l),numer(rho))
    assert r==0 and abs(c)<=dim(l) and not (dim(l)-c)%2
    return c
def weight(l,mode):
    return dim(l) if mode==0 else char(l)
def traces(limit,which):
    table=defaultdict(lambda:[0,0,0])
    for l,entry in twist(limit).items():
        n=energy(l)
        for j,k in enumerate(entry):table[n][j]+=k*weight(l,which)
    return sorted((n,*b) for n,b in table.items() if any(b))

# --- neutral ---
"""Light-cone physical spectrum on X. Inputs in Ric=36 units.
An integer check reconstructs the two intertwiners before forming eigenvalues.
"""
from collections import Counter
import mpmath as mp
from functools import lru_cache
def couplings(n,block):
    # R,T are squared entries of the flat normal/tangent block divided by sigma^2.
    r,d,m,t=block
    assert m<=1 and d<=2 and (d!=2 or r==m==1) and len(t)==r+d+m
    R=4*n*r
    total=F(sum(x*x for x in t)-256*r-16*d,2)-R
    y=F(prod(t)-64*total,R) if d==2 else F(0)
    x=total-y
    assert min(x,y)>=0 and (not total or (m and d))
    # Verify characteristic polynomial at more arguments than its degree.
    for z in range(1,7):
        G=z+4
        if d==0:p=1
        if d==1:p=G-(F(R,z-16) if r else 0)-x/z
        if d==2:p=G*G-G*(F(R,z-16)+total/z)+R*y/(z*(z-16))
        assert (z-16)**r*z**m*p==prod(z-k for k in t)
    # Residual Gram (L v) orthogonal to radius and 10 shapes in units sigma.
    a=F(2*(n-20))+F(7*n*r,4)-x/8 if d else 0
    b=F(2*(n-20))-y/8 if d==2 else 0
    off=x*y/64
    assert min(a,b,a*b-off)>=0 and (a or not off),(block,a,b,off)
    return R,x,y,a,b
def dec(f):
    if isinstance(f,F):return mp.mpf(f.numerator)/f.denominator
    return mp.mpf(f)
def rt(f):return mp.sqrt(dec(f))
def mat(n,block,beta=20736):
    r,d,m,t=block
    R,x,y,a,b=couplings(n,block)
    sig=mp.mpf(18)/5; E=sig*n; k=mp.mpf(9)/7; Z=mp.mpf(504)/13
    # internal q: radial, shape, d padded residuals. normals: radial, shape. tangent: d.
    g=r+m+d; M=mp.matrix(g+r+m+d); start=g+r+m
    for i in range(g):M[i,i]=E+(4 if i<r else -4*k)
    for j in range(d):M[start+j,start+j]=E-(E-72)/14
    L=mp.matrix(g,d)
    if d:
        if r:L[0,0]=rt(E)/2
        if m:
            L[r,0]=rt(sig*x/8)
            if d==2:L[r,1]=rt(sig*y/8)
        L[r+m,0]=rt(sig*a)
        if d==2:
            c=-rt(sig*x*y/(64*a)) if a else mp.mpf(0)
            L[r+m,1]=c
            L[r+m+1,1]=rt(sig*(b-x*y/(64*a) if a else b))
    for i in range(g):
        shear=mp.mpf(9) if i<r else -k
        qi=mp.mpf(3)/2 if i<r else mp.mpf(1)/2
        for j in range(d):
            M[i,start+j]=M[start+j,i]=-shear*L[i,j]/(qi*6)
        if i<r+m:
            gamma=(16 if i<r else 8)*sig
            rough=E-(0 if i<r else 8*sig)
            M[g+i,g+i]=(36*rough+beta-36*16*sig+(36+4*shear)*gamma)/Z
            c=(36+2*shear)*rt(gamma/Z)
            M[i,g+i]=M[g+i,i]=c/qi
            for j in range(d):
                M[g+i,start+j]=M[start+j,g+i]=-c*L[i,j]/6
    return M
def eig(M):
    if not M.rows:return []
    if M.rows==1:return [M[0,0]]
    return list(mp.eigsy(M,eigvals_only=True))
def iterlevels(limit,beta=20736,dual=False):
    for n,l,(f,v,q),data in blocks(limit):
        E=mp.mpf(18)*n/5; mult=dim(l)
        base=2*(f+v) # two external helicities and two transverse copies of all one-forms
        # q is the equivariant trace of traceless symmetric tensors
        tf=q-v # shape counts cancel; each sign has d residuals padded with zeros in L
        if base:yield (n,'outside',E,base*mult) + ((base*char(l),) if dual else ())
        if tf:yield (n,'residual',E-mp.mpf(36)/7,tf*mult) + ((tf*char(l),) if dual else ())
        for sign,block in zip([1,-1],data):
            if not sum(block[:3]):continue
            ev=eig(mat(n,block,beta))
            for mu in ev:
                assert mu>0,(l,sign,mu)
                yield (n,'mixed',mu,sign*mult) + ((sign*char(l),) if dual else ())

# --- integrate_both ---
import mpmath as mp
from collections import Counter
import sys
def image(s,t,upper=120):
    u=v=mp.mpf(0)
    for mass,d,h in s:
        x=mass*t
        if x>upper:break
        z=((1-x)*mp.exp(-x)+(x*x*mp.e1(x) if x else 0))
        u+=d*z;v+=h*z
    return [-k/(128*mp.pi**2*t**2) for k in (u,v)]

if __name__=='__main__':
    deep='--deep' in sys.argv
    limit,cut,dps=(13000,'.0028',49) if deep else (4200,'.008',34)
    mp.mp.dps=dps
    spec={}
    for n,group,z,a,b in iterlevels(limit,dual=True):
        row=spec.setdefault(mp.nstr(z,dps-5),[0,0])
        row[0]+=a;row[1]+=b
    pairs=sorted((mp.mpf(k),i,j) for k,(i,j) in spec.items() if i or j)
    print('Numerical weights',len(pairs),'t cutoff',cut,flush=True)
    h=image(pairs,mp.mpf(cut),148)
    print('Gravity and the 27 fields',*[mp.nstr(z,16) for z in h])
    assert max(abs(h[0]+mp.mpf('.4816684222')),abs(h[1]+mp.mpf('1.4660670982')))<mp.mpf('2e-7')
    print('Adding the tabulated particles for p=eta=1 gives the following density shifts')
    for label,x,y in [('126 four',1.639602162585,3.49133906),('54+126 four',-.46222006,-5.16459015),('54+126 zero',-28.57922686,-81.35693845)]:
        print(label,*[mp.nstr(t+a,8) for t,a in zip(h,[x,y])])
