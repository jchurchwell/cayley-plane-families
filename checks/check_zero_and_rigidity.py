"""Exact checks on the Cayley plane. Python 3.10+, NumPy, SciPy and SymPy.
All geometric arrays are integer. Modular tests have explicit size bounds
where needed. Other checks use Python integers and rational arithmetic.
This script checks the finite algebra and estimates, not the continuum reduction.
"""
import scipy.sparse as sp
from itertools import permutations
from itertools import combinations,product
from collections import Counter
from math import prod, factorial, gcd
from fractions import Fraction as Q
import numpy as np
import sympy as sy
if not __debug__:
    raise SystemExit("Run without -O to enable assertions.")
N=16
A=range(16)
def mul(x,y):return [[sum(u*v for u,v in zip(row,col)) for col in zip(*y)] for row in x]
fano = [(1,2,3), (1,4,5), (1,7,6), (2,4,6), (2,5,7), (3,4,7), (3,6,5)]
octs = range(8)
times = {(j,0):(1,j) for j in octs}
for j in octs:
    times[0,j] = (1,j)
    if j:
        times[j,j] = (-1,0)
for i,j,k in fano:
    for a,b,c in ((i,j,k),(j,k,i),(k,i,j)):
        times[a,b] = (1,c)
        times[b,a] = (-1,c)
P = [[[int(i==j)*(1 if i<8 else -1) for j in A] for i in A]]
for i in octs:
    m = [[0]*N for _ in A]
    for j in octs:
        s,k = times[i,j]
        m[k][j+8] = m[j+8][k] = s
    P.append(m)
for i,j in product(range(len(P)),repeat=2):
    xy = mul(P[i],P[j])
    assert all(xy[a][b]+xy[b][a] == 2*(a==b)*(i==j) for a,b in product(A,repeat=2))
matrices = [mul(x,y) for x,y in combinations(P,2)]
def sign(i,j):
    if i&j:return 0
    s=0
    while j:
        l=j&-j
        s+=(i//l).bit_count()
        j-=l
    return (-1)**s
def wedge(u,v,out=None):
    if out is None:out=Counter()
    for i,c in u.items():
        for j,d in v.items():
            if not i&j:out[i|j]+=sign(i,j)*c*d
    return out
def clean(q):return Counter({i:c for i,c in q.items() if c})
F={}
for (i,j),m in zip(combinations(range(9),2),matrices):
    F[i,j]=Counter({2**k+2**l:2*m[k][l] for k,l in combinations(A,2) if m[k][l]})
    F[j,i]=Counter({b:-c for b,c in F[i,j].items()})
G={}
omega=Counter()
def norm(q):return sum(c*c for c in q.values())
for i,j in product(range(9),repeat=2):
    v=Counter()
    for l in range(9):
        if l!=i and l!=j:wedge(F[i,l],F[l,j],v)
    G[i,j]=clean(v)
    wedge(G[i,j],G[i,j],omega)
omega=clean(omega)
tr=Counter()
for i in range(9):tr.update(G[i,i])
print('normF, G, trG, normomega',sum(map(norm,F.values())),sum(map(norm,G.values())),norm(tr),norm(omega),len(omega))
g=gcd(*omega.values())
omega=Counter({i:q//g for i,q in omega.items()})
print('omega',g, Counter(omega.values()),norm(omega))
def dual(q):return Counter({65535-i:sign(i,65535-i)*a for i,a in q.items()})
print('dual', dual(omega)==omega)
q=G[0,0]; p=dual(wedge(q,omega))
print('ratio',set(Q(p[i],q[i]) for i in q))
ids={sum(1<<a for a in w):k for k,w in enumerate(combinations(A,4))}
M=np.zeros((1820,1820),dtype=np.int64)
for w,b in dual(omega).items():
    for part in combinations([i for i in A if w>>i&1],4):
        a=sum(1<<l for l in part)
        M[ids[a],ids[w^a]]=sign(a,w^a)*b
NF=sum(map(norm,F.values()))
NG=sum(map(norm,G.values()))
assert (NF,NG,g,norm(omega),len(omega),norm(tr))==(2304,1419264,23040,1848,702,0)
assert dual(omega)==omega and np.array_equal(M,M.T)
assert Q(NG,NF**2)==Q(77,288)
# Chern-Weil normalization: absolute p2=6, tr(F^2)=0.
assert Q((g//4)**2*norm(omega)*6,2**8*factorial(11))==36
# Split by connected components. No floating point diagonalization.
remaining=set(range(len(ids)))
components=[]
while remaining:
    seed=remaining.pop()
    frontier=[seed]
    block=[seed]
    while frontier:
        i=frontier.pop()
        for j in np.flatnonzero(M[i]):
            if j in remaining:
                remaining.remove(j)
                block.append(j)
                frontier.append(j)
    components.append(block)
print("J blocks",Counter(map(len,components)))
eig=(-22,-2,2,10,30)
mult=Counter()
# Absolute row-sum bound on any 5-fold product of (J-eI).
rowbound=int(np.max(np.abs(M).sum(axis=1)))
assert (rowbound+30)**5 < 2**63
for block in components:
    m=M[np.ix_(block,block)]
    n=len(block)
    eye=np.eye(n,dtype=np.int64)
    powers=[eye]
    for k in range(5):powers.append(powers[-1]@m)
    def cert(roots):
        poly=[1]
        for r in roots:
            poly=[a-r*b for a,b in zip([0]+poly,poly+[0])]
        return sum(int(w)*u for w,u in zip(poly,powers))
    assert not cert(eig).any()
    for e in eig:
        pol=cert([v for v in eig if e!=v])
        trp=sum(int(x) for x in pol.diagonal())
        mult[e]+=Q(trp,prod(e-v for v in eig if v!=e))
assert mult=={-22:126,-2:924,2:495,10:231,30:44}
print("J exact eigenvalues, multiplicities", {i:int(m) for i,m in mult.items()})
for u in G.values():
    assert dual(clean(wedge(u,omega)))==Counter({i:30*c for i,c in u.items()})
print("Canonical equality JG=30G for every entry.")
def action(h,q):
    a=Counter()
    for i,c in q.items():
        for (l,r),t in h.items():
            j=i^(1<<l)
            if i&(1<<l) and not j&(1<<r):
                a[j+(1<<r)]+=sign(1<<l,j)*sign(1<<r,j)*t*c
    return a
# One representative per irreducible symmetric traceless summand.
# Self-adjoint J and a polynomial annihilating each U determine the projections.
for label,h in [(9,P[0]),(126,mul(mul(P[1],P[2]),mul(P[3],P[4])))]:
    ij={(i,j):h[i][j] for i,j in product(A,repeat=2) if h[i][j]}
    assert len(ij)==16 and sum(h[i][i] for i in A)==0
    z=[action(ij,f) for f in G.values()]
    m=Q(sum(map(norm,z)),NG*16)
    assert m=={9:Q(1,2),126:Q(5,28)}[label]
    U=np.zeros((1820,len(z)),dtype=np.int64)
    for j,d in enumerate(z):
        for k,u in d.items():U[ids[k],j]=u
    def applyJ(U):
        out=np.zeros_like(U)
        for block in components:
            out[block]=M[np.ix_(block,block)]@U[block]
        return out
    V=applyJ(U)
    if label==9:
        assert np.array_equal(V,10*U)
        f={10:Q(1)}
    else:
        assert not (applyJ(V)+24*V+44*U).any()
        # -22 projection is -(J+2)/20
        fraction=Q(-int(((V+2*U)*U).sum()),20*int((U*U).sum()))
        assert fraction==Q(3,5)
        f={-22:fraction,-2:1-fraction}
    S=sum(q/(1-Q(e,30)) for e,q in f.items())
    lower=72*m*(1-2*S)
    assert lower>=-72
    print("shape",label,"norm ratio",m,"projection fractions",f,"TT correction >=",lower)


# Equality case: alternation on all 16 x 44 derivatives of a four-form.
# Sparse 0-1 signed wedge map, using the G entries for the 44.
import numpy as np
q=[G[i,j] for i,j in combinations(range(9),2)] + [G[i,i] for i in range(8)]
ids={sum(1<<a for a in w):k for k,w in enumerate(combinations(A,5))}

rows=[];cols=[];data=[]
for a in range(16):
    for i,d in enumerate(q):
        for b,v in wedge({1<<a:1},d).items():
            rows.append(ids[b]);cols.append(a*44+i);data.append(v)
Alt=sp.csr_matrix((data,(rows,cols)),shape=(4368,704),dtype=np.int64)
gram=Alt.T@Alt
def blocks(B):
    n,labs=sp.csgraph.connected_components(B)
    for i in range(n):
        s=np.flatnonzero(labs==i)
        yield B[s,:][:,s].toarray()
def invertible_mod_prime(m,p=1000003):
    assert sy.isprime(p) and p**2 < 2**62
    m=m%p
    for i in range(len(m)):
        rows=np.flatnonzero(m[i:,i])
        if not len(rows):return False
        k=i+rows[0]
        m[[k,i]]=m[[i,k]]
        row=(m[i]*pow(int(m[i,i]),-1,p))%p
        m[i+1:]=(m[i+1:]-m[i+1:,i,None]*row)%p
    return True
assert all(invertible_mod_prime(m) for m in blocks(gram))
print('Bianchi alternation injective, certified rank',gram.shape[0])
ids={sum(1<<a for a in w):k for k,w in enumerate(combinations(A,4))}
# Spin representation check.
def matwedge(X,Y,neg=False):
 z={}
 for (i,j),a in X.items():
    for (l,k),b in Y.items():
        if l==j:
            wedge(a,b,z.setdefault((i,k),Counter()))
 return {k:clean(v) for k,v in z.items() if clean(v)}
def mad(X,Y,t=1):
 D0={k:Counter(v) for k,v in X.items()}
 for k,r in Y.items():
    for i,v in r.items():D0.setdefault(k,Counter())[i]+=t*v
 return {k:clean(v) for k,v in D0.items() if clean(v)}
def iw(V):
 H=mad(matwedge(V,F),matwedge(F,V))
 K=mad(matwedge(F,H),matwedge(H,F),-1)
 return Q(sum(sum(omega[i]*c for i,c in wedge(p,K.get((j,i),{})).items()) for (i,j),p in H.items()),30*sum(norm(v) for (i,j),v in V.items() if i<j))

spin={}
for (i,j),mat in zip(combinations(range(9),2),matrices):
    for a in A:
        for b in A:
            if mat[a][b]:
                z=spin.setdefault((a,b),Counter())
                for k,v in F[i,j].items():z[k]+=v*mat[a][b]//2
gs=matwedge(spin,spin)
assert gs
for val in gs.values():
    assert dual(clean(wedge(val,omega)))==Counter({i:-22*c for i,c in val.items()})
print('Spin representation wedge-square eigenvalue: -22')
w={(i,j):Counter({m-1:v for m,v in a.items() if m&1}) for (i,j),a in F.items()}
assert iw(w)==44352
t=np.array(P)
v=np.zeros((9,16),dtype=int)
v[0,0]=1
v[1]=-t[1]@t[0]@v[0]
u={(i,j):Counter({1<<a:int(w) for a,w in enumerate(t[i]@v[j]-t[j]@v[i]) if w}) for i,j in product(range(9),repeat=2) if i!=j}

assert iw(u)==15840 and 16*44352+128*15840-432*6336==0
print('Integrated J/30 coefficients',44352,15840,-6336)
# One-point symmetry obstruction: compute the two input blocks.
P8={}
for (i,j),v in F.items():
    P8[i,j]=[Counter({k:c for k,c in v.items() if k.bit_count()==2 and (k&255).bit_count()==b}) for b in [2,0,1]]
def pieces(forms):
    from collections import defaultdict
    pi=defaultdict(int)
    for i,j in product(range(9),repeat=2):
        v={}
        for l in range(9):
            if l!=i and l!=j:
                for t,q in enumerate(forms[i,l]):
                    for u,z in enumerate(forms[l,j]):
                        if q and z:
                            if (t,u) not in v:v[t,u]=Counter()
                            wedge(q,z,v[t,u])
        for a,vv in v.items():
            for b,ww in v.items():
                pi[tuple((a+b).count(x) for x in [0,1,2])]+=sum(k*ww[i] for i,k in vv.items())
    c=[sum(sum(k*k for k in w[b].values()) for w in forms.values()) for b in range(3)]

    assert c==[896,896,0]
    assert {k:Q(v,4**4) for k,v in pi.items() if v}=={(2,2,0):896,(0,4,0):1260}
P8b={}
for i,j in permutations(range(1,9),2):
    sg=1 if i<j else -1
    P8b[i,j]=[Counter({(1<<(i-1))+(1<<(j-1)):sg*4}),P8[i,j][1],Counter()]
for i in range(1,9):
    P8b[i,0]=P8b[0,i]=[Counter()]*3
pieces(P8b)

assert Q(896+1260,112**2)==Q(11,64)<Q(77,288)
print('Opposite orbit ratio <=11/64 vs fixed point 77/288')
# Linearized wedge-square map, with independent input gauge entries.
ids2=list(combinations(A,2))
gens=list(combinations(range(9),2))
from collections import defaultdict
rows=[];cols=[];data=[]
for k,(a,b) in enumerate(gens):
 for q,p in enumerate(ids2):
    x={sum(1<<i for i in p):1}
    for i,j,sg in [(a,b,1),(b,a,-1)]:
        for l in range(9):
            if l==j:continue
            for w,v in wedge(x,F[j,l]).items():
                for t in (9*i+l,9*l+i):
                    rows.append(ids[w]+1820*t)
                    cols.append(k*120+q)
                    data.append(sg*v)
Z=sp.csr_matrix((data,(rows,cols)),shape=(1820*81,120*36))
J=sp.kron(sp.eye(81,dtype=np.int64),sp.csr_matrix(M),format='csr')
print("Nonzeros in wedge derivative and lifted J",Z.nnz,J.nnz)
U=Z.T@Z
T=30*U-Z.T@(J@Z)

assert U.dtype==np.int64 and T.dtype==np.int64
# Certify U >= 704 I by annihilating polynomial. U has integer entries.
rr=[704,800,832,848,992,1584,1616,2288,3168,4928]
B=int(abs(U).sum(axis=1).max())
bound=prod(B+z for z in rr)*(B**2+2848*B+1689600)
primes=[]
p=1000000
while prod(primes)<=2*bound:
    p=int(sy.nextprime(p));primes.append(p)
assert 4320*max(primes)**2<2**63
assert B**2+2848*B+1689600<2**63
for m in blocks(U):
    eye=np.eye(len(m),dtype=np.int64)
    ini=sp.csr_matrix(m)@m-2848*m+1689600*eye
    for p in primes:
        v=ini%p
        for e in rr:
            v=(sp.csr_matrix(m-e*eye)@v)%p
        assert not v.any()
assert 704<1424 and 704**2-2848*704+1689600>0
print('4320-dimensional U lower bound certified by',len(primes),'primes:',704)
import numpy as np
def col(p):
    return sp.csr_matrix(([int(v) for v in p.values()],([k for k in p],np.zeros(len(p),dtype=int))),shape=(4320,1))
Idx={sum(1<<v for v in p):i for i,p in enumerate(ids2)}
def form(B):
    return col({k*120+Idx[b]:w for k,ij in enumerate(gens) for b,w in B[ij].items() if w})
def normv(v):return v.multiply(v).sum()

def act(h):
    ij={(i,j):int(h[i][j]) for i,j in product(A,repeat=2) if h[i][j]}
    return form({k:action(ij,f) for k,f in F.items()})
u9=act(P[0])
u126=act(mul(mul(P[1],P[2]),mul(P[3],P[4])))
assert normv(u9)==224*16 and normv(u126)==128*16
assert not (U@u9-3168*u9).nnz and not (T@u9-63360*u9).nnz
assert not (U@(U@u126)-2848*(U@u126)+1689600*u126).nnz
assert u126.multiply(U@u126).sum()==1980*normv(u126)
# Exact adjoints of the alternating gradient on the 16 and 128.
P=np.array(P,dtype=np.int64)
I9=np.eye(9,dtype=np.int64)
H128=np.concatenate([np.kron(I9[j:j+1],P[i])-np.kron(I9[i:i+1],P[j]) for i,j in gens])
H16=np.concatenate([P[i]@P[j] for i,j in gens])
PP=np.concatenate(P)
assert np.array_equal(H16.T@H16,36*np.eye(16))
C=9*np.eye(144,dtype=np.int64)-PP@PP.T
assert np.array_equal(C@H128.T@H128@C,63*C)
D=np.zeros((120,256),dtype=np.int64)
for i,(a,b) in enumerate(ids2):
    D[i,a*16+b]=1
    D[i,b*16+a]=-1
def down(W):
    return sp.kron(sp.eye(36,dtype=np.int64),sp.csr_matrix(D),format='csr')@sp.kron(sp.csr_matrix(W),sp.eye(16,dtype=np.int64),format='csr')
s16=down(H16)
s128=down(H128@C)
for u in (u9,u126):
    assert not (s128.T@(U@u-3168*u)).nnz
    assert not (s128.T@(T@u-30*2112*u)).nnz
assert Q(int(normv(s16.T@u9)),36*int(normv(u9)))==Q(14,9)
assert Q(int(normv(s128.T@u9)),567*int(normv(u9)))==Q(4,9)
R=P[0]@P[1]@P[2]
u84=act(R)
assert not (U@u84-2288*u84).nnz and normv(u84)==16*144
print("Metric/gauge intertwiners verified on 9, 126, 84")
# Low Casimir enumeration and restriction by complementary positive roots.
from fractions import Fraction as F
z=(0,)*4
rho=(7,5,3,1)
rhoG=(11,5,3,1)
add=lambda x,y:tuple(a+b for a,b in zip(x,y))
dot=lambda x,y:sum(i*j for i,j in zip(x,y))
unit=lambda i,s:tuple(2*s*int(j==i) for j in range(4))
def cas4(x,r):
    return dot(x,x)+2*dot(x,r)
roots=[unit(i,1) for i in range(4)]+[add(unit(i,1),unit(j,s))
      for i,j in combinations(range(4),2) for s in (-1,1)]
def dimension(x):
    return prod(F(dot(add(x,rho),w),dot(rho,w)) for w in roots)
def summands(bound):
    # Weyl dimension increases in every Dynkin label. The first value above
    # bound on each coordinate ray excludes all larger values on that ray.
    def wt(a):
        return tuple(2*sum(a[i:3])+a[3] for i in range(4))
    limits=[]
    for i in range(4):
        k=0
        while dimension(wt(tuple(k*int(j==i) for j in range(4))))<=bound:
            k+=1
        limits.append(k)
    result={}
    for a in product(*(range(n) for n in limits)):
        x=wt(a)
        d=dimension(x)
        if d<=bound:
            assert d.denominator==1 and d not in result
            result[int(d)]=x
    return result

ir=summands(576)
from functools import lru_cache
simple=[(0,2,-2,0),(0,0,2,-2),(0,0,0,2),(1,-1,-1,-1)]
group={rhoG:1}
todo=[rhoG]
while todo:
 a=todo.pop()
 for r in simple:
    b=tuple(j-2*dot(a,r)*k//dot(r,r) for j,k in zip(a,r))
    if b not in group:
        group[b]=-group[a]
        todo.append(b)
pos=[(1,)+t for t in product((-1,1),repeat=3)]
def apply(w,a):
 return [tuple(v*w[i]//rhoG[i] for i,v in enumerate(a))]
def ref(a,r):
 return tuple(j-2*dot(a,r)*k//dot(r,r) for j,k in zip(a,r))
@lru_cache(None)
def partition(t,i=7):
 if t[0]<0 or max(map(abs,t[1:]))>t[0] or any((x+t[0])%2 for x in t):return 0
 if i<0:return int(t==(0,)*4)
 return partition(t,i-1)+partition(tuple(a-b for a,b in zip(t,pos[i])),i)
def counts(w):
 w=add(w,rhoG)
 g={w:1}
 todo=[w]
 while todo:
    a=todo.pop()
    for r in simple:
        b=ref(a,r)
        if b not in g:g[b]=-g[a];todo.append(b)
 def m(d):
    b=add(ir[d],rhoG)
    return sum(s*partition(tuple(i-j for i,j in zip(a,b))) for a,s in g.items() if a[0]>=b[0])
 return [d for d in (1,9,126,16,128,432,36,84,44) for i in range(m(d))]

seen={}
for a,b,c,d in product(range(13),repeat=4):
    if not (a>=b+c+d and b>=c>=d and len({x%2 for x in (a,b,c,d)})==1):continue
    w=(a,b,c,d)
    e=cas4(w,rhoG)
    if e>360:continue
    ll=counts(w)
    if e<104:
        assert ll.count(9)+ll.count(126)-ll.count(16)+int(e==72)==0
    if 9 in ll and 1 not in ll and ll.count(9)+ll.count(126)-ll.count(16)>0:
        assert ll.count(16)==ll.count(9)==ll.count(126)==1
        seen[e]=w
assert sorted(seen)==[156,224,300]
print("Nonscalar TT types using 9 through 360",seen)
# Background, scalar and shape Schur complements.
from sympy import symbols, Rational, factor, fraction, Poly, Matrix, diff, cancel
Q=Rational
E,r,x,y,w=symbols("E r x y w")
V=72*x**8*(2+r-4*x+2*(1-r)*x**2+r*x**4)
assert V.subs(x,1)==diff(V,x).subs(x,1)==0
assert cancel(diff(V,x,2).subs(x,1)/36-8*(2*r+1))==0
V0=72*x**8*(2+r-4*x)
xm=2*(2+r)/9
assert factor(diff(V0,x).subs(x,xm))==0
assert cancel(diff(V0,x,2).subs(x,xm)*xm**2/36/V0.subs(x,xm))==-2
print("Zero field m^2/H^2 = -6")
a10=2/(2+r)
x10=1/a10
Vs=72*x**8*(2+r-4*x+2*a10*x**2)
assert cancel(Vs-144*a10*x**8*(x-x10)**2)==0
assert 48-32==16
K=Matrix([[90,216],[216,864]])
L=Matrix([[5472+2304*r,13824+6912*r],[13824+6912*r,69120+34560*r]])
for z in [0,1]:
    assert K.det()>0 and L.subs(r,z).det()>0 and L.subs(r,z)[0,0]>0
def positive(p,m):
    num,den=fraction(cancel(p))
    assert all(t>0 for t in Poly(num.subs(E,m+y),y).all_coeffs())
    assert all(t>0 for t in Poly(den.subs(E,m+y),y).all_coeffs())
H9=E*(E+96)/16
H126=Q(7,8)*E*(E-48)
H0=H9+H126
# Ordinary endpoint
h=(E-72)*(E-24)/(4*(E-56))
positive(36*E*(E-8)-(288*E)**2/(90*E+1152)-144*H0/h,104)
# Pure quartic endpoint
S=90*E+3456
C=1728*E+144*(H9/3+Q(11,42)*H126)
R=C-(432*E)**2/S
N=1419264
g9=(E-48)/16
P=(704*(E-46)-15840)*144/N
T=(E-72)/4+72*(H126/2+Q(5,28)*H9)/H0
ht=(144*(Q(1,2)-Q(5,28)))**2*H9*H126/H0
hv=(Q(144*3168,N))**2*224*Q(4,9)*g9*H0/H126
res=factor(T-ht/R-hv/P)
for value in [R,P,res]:positive(value,104)
print("Scalar TT surplus",res)
print("At E=104",res.subs(E,104))
# Two Casimir identities on type 9
assert cancel((E+96)/9+8*(E-48)/9-(E-32))==0
assert cancel(-32*(E+96)/9+4*8*(E-48)/9+16*32)==0
assert 704*(96-28)>44352 and 704*(96-46)>15840
p126=1+Q(704,1980)*(1+704*(2848-704-1980)/Q(1689600-704*(2848-704)))
assert p126==Q(19,12)
def estimate(E,p,f):
    return factor((E-72)*Q(1,4)+36*f*(1-2*Q(3168,3168-704+p))+Q(90,7)*(1-f)*(1-2*p126))
positive(1-Q(1500)*(Q(14,9)*(E+96)/16/(704*(E-28)-44352)+Q(4,9)*(E-48)/16/(704*(E-46)-15840)),224)
assert estimate(224,1500,1)>0 and estimate(224,1500,0)>0
assert Q(104-72,4)-Q(1035,182)>0
A,B,C,D=Q(495,100),Q(1733,1000),Q(826,100),Q(1049,100)
assert A**2>=Q(49,2) and B**2>=3 and C**2<=Q(273,4) and D**2>=110
q=45760+61600*y*y-1950*(A+B*y)**2
assert diff(q,y,2)>0 and q.subs(y,C/D)>0 and diff(q,y).subs(y,C/D)>0
qq=q+1584*(C-D*y)**2
assert sy.discriminant(qq,y)<0
assert estimate(156,1950,Q(5,8))>0
print("E=156 sufficient shape margin",estimate(156,1950,Q(5,8)))
# Pure quartic radius conditions and the Spin(10) comparison.
v4=72*x**8*(3-4*x+w*x**4)
assert cancel(diff(v4,x)-864*x**7*(2-3*x+w*x**4))==0
assert cancel(v4.subs(w,(3*x-2)/x**4)-72*x**8*(1-x))==0
assert ((3*x-2)/x**4).subs(x,Q(8,9))==Q(2187,2048)
assert 4+1==3+2 and (4**2+3**2+2**2+1**2)==30
# The Weyl vectors here use doubled orthonormal rotation coordinates.
assert sum(i*i for i in rhoG)==156
assert 156-4*30==36
print("Spherical Spin(10) background Dirac square bound 36 in local radius units")
print("All exact checks passed.")
