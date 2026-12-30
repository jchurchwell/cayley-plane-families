"""Reproducible finite checks for the Cayley index and quartic bound.
Python 3.10+, numpy, scipy, sympy, assertions on. No input data.
Geometry and regularity arguments are separate from these finite certificates.
"""
import numpy as np
import scipy.sparse as sp
import sympy as sy
from itertools import combinations, product
from collections import Counter
from math import prod, factorial, gcd
from fractions import Fraction as Q
if not __debug__:
    raise SystemExit("Run without -O to enable assertions.")

# Direct weight calculation followed by exact symmetrization.
def indices():
    xs=sy.symbols('x0:4')
    a,b,k,j=sy.symbols('a b k j')
    def reduce_poly(f):
        # Invariant is even in each root. Rewrite in the elementary
        # symmetric polynomials of their squares, then specialize.
        d=sy.Poly(f,*xs).as_dict()
        assert all(all(i%2==0 for i in w) for w in d)
        g=sum(v*prod(t**(m//2) for t,m in zip(xs,w)) for w,v in d.items())
        f,rem,subs=sy.symmetrize(g,*xs,formal=True)
        assert rem==0
        return sy.factor(f.subs(dict(zip([t for t,v in subs],[0,a,0,b]))))
    sr=[sum(x*t for x,t in zip(xs,z))/2 for z in product([-1,1],repeat=4)]
    vr=[t*x for x in xs for t in (-1,1)] + [sy.S(0)]
    def index(weights):
        cs=[reduce_poly(sum(w**m for w in weights)/factorial(m)) for m in (4,8)]
        return sy.factor(cs[1]-cs[0]/240)
    vec=index(vr)
    spin=index(sr)
    eul=reduce_poly(prod(sr[8:]))
    assert sy.cancel(vec-(a*a+7*a-2*b)/10080)==0
    assert sy.cancel(spin-(a*a-28*a+68*b)/40320)==0
    assert sy.cancel(eul-(a*a-4*b)/16)==0
    # Independent log-cosh method for the spin character.
    t=sy.symbols("t")
    L=sy.log(sy.cosh(t/2)).series(t,0,9).removeO()
    l4=-2*a*L.coeff(t,4)
    l8=(2*a*a-4*b)*L.coeff(t,8)
    assert sy.cancel(16*(l8+l4*l4/2-l4/240)-spin)==0
    # E3 starts at power 6. Only the degree 8 part contributes.
    e3=sum(sum(x**2 for x in w)*prod(x**2 for x in w)/12
           for w in combinations(xs,3))
    assert reduce_poly(e3)==-b/3
    sub={a:6*k,b:18*k*k+21*k-5040*j}
    assert sy.cancel(vec.subs(sub)-j)==0
    assert sy.cancel(spin.subs(sub)-(k*k+k-272*j)/32)==0
    assert sy.cancel(eul.subs(sub)+(9*k*k+21*k)/4-1260*j)==0
    assert [z for z in range(16) if (z*z+z)%16==0]==[0,15]
    print("Vector, spin and Euler indices",vec,spin,eul)
    print("Spin index after vector constraint",sy.factor(spin.subs(sub)))
    residues=set()
    for z in range(32):
        for v in range(2):
            if (z*z+z-272*v)%32:continue
            n=1260*v-(9*z*z+21*z)//4
            residues.add(n%24)
            assert n%24==(3 if z%16 else 0)
    assert residues=={0,3}
    print("Index residues mod 24",sorted(residues))
    for z in (-1,0,3,4,-4,-5,15,-16):
        print('k',z,'admissible j parity',(z*(z+1)//16)%2 if z*(z+1)%16==0 else 'none')
    assert spin.subs(sub).subs({k:-1,j:0})==0
    assert spin.subs(sub).subs({k:-1,j:1})==sy.Rational(-17,2)
    print("k=-1, N=1263 would have Spin index -17/2.")
indices()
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
# Equality case: alternation on all 16 x 44 derivatives of a four-form.
# Sparse 0-1 signed wedge map, using the G entries for the 44.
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

# Build 126 independent forms via Clifford four-fold products.
def posforms():
    forms=[]
    for word in combinations(range(9),4):
        B=mul(mul(P[word[0]],P[word[1]]),mul(P[word[2]],P[word[3]]))
        v=Counter()
        for (i,j),form in gs.items():
            if B[i][j]:
                for k,c in form.items():v[k]+=B[i][j]*c
        v=clean(v)
        d=gcd(*v.values())
        forms.append(Counter({k:c//d for k,c in v.items()}))
    return forms
positive=[Counter({k:2*w for k,w in q.items()}) if norm(q)==60 else q for q in posforms()]
def sparse_forms(forms,n):
    I={sum(1<<a for a in w):k for k,w in enumerate(combinations(A,n))}
    rc=[(I[b],j,v) for j,f in enumerate(forms) for b,v in f.items() if v]
    rr,cc,dd=zip(*rc)
    return sp.csr_matrix((dd,(rr,cc)),shape=(len(I),len(forms)),dtype=np.int64)
Zp=sparse_forms(positive,4)
assert (M@Zp.toarray()==-22*Zp.toarray()).all()
gram=Zp.T@Zp
print("Positive eigenspace norms and count",Counter(map(int,gram.diagonal())))
posalt=sparse_forms([wedge({1<<i:1},q) for q in positive for i in A],5)
BB=posalt.T@posalt
assert gram.nnz==126 and (gram.diagonal()==240).all()
def spectrum(B,roots):
    """Symmetric integer sparse B. Annihilator plus Lagrange projector traces."""
    assert not (B-B.T).nnz
    bound=int(abs(B).sum(axis=1).max())
    assert prod(bound+abs(int(t)) for t in roots)<2**63
    I=sp.eye(B.shape[0],format='csr',dtype=np.int64)
    out={}
    for t in roots:
        X=I
        for h in roots:
            if h!=t:X=X@(B-h*I)
        assert not (X@(B-t*I)).nnz
        tr=sum(map(int,X.diagonal()))
        m=Q(tr,prod(t-h for h in roots if h!=t))
        assert m.denominator==1
        out[t]=int(m)
    return out
palt=spectrum(BB,[0,144,440,594])
assert palt=={0:784,144:672,440:432,594:128}
print('Positive side alternation Gram spectrum',palt)
def restrict8(q):
    return {i:v for i,v in q.items() if i<=255}
def dual8(q):
    return {255-i:sign(i,255-i)*v for i,v in q.items()}
for name,forms in [('negative flux',list(G.values())),('positive flux',positive)]:
    signs=set()
    for form in forms:
        z=restrict8(form)
        if not z:continue
        assert dual8(z)==z or dual8(z)=={k:-v for k,v in z.items()}
        signs.add(1 if dual8(z)==z else -1)
    assert signs==({-1} if name=="negative flux" else {1})
    print('Hodge sign in raw first eight coordinates',name,signs)
# Spin(10) off-diagonal one-column fluctuation.
def zmat(n):
 src=list(combinations(A,n))
 dst={sum(1<<a for a in w):k for k,w in enumerate(combinations(A,n+2))}
 rows=[];cols=[];data=[]
 for j,k in product(range(9),range(len(src))):
    x={sum(1<<i for i in src[k]):1}
    for i in range(9):
        if i==j:continue
        for w,v in wedge(x,F[i,j]).items():
            rows.append(dst[w]+len(dst)*i)
            cols.append(j*len(src)+k)
            data.append(v)
 return sp.csr_matrix((data,(rows,cols)),shape=(len(dst)*9,len(src)*9))
Z1=zmat(1)
Z2=zmat(2)
id1=sp.eye(144,dtype=np.int64,format='csr')
J9=sp.kron(sp.eye(9,dtype=np.int64),sp.csr_matrix(M),format='csr')
t9=30*(Z2.T@Z2)-Z2.T@J9@Z2
assert not np.count_nonzero(t9.data%30)
t9.data//=30
t9.eliminate_zeros()
eT=spectrum(t9,[0,128,352,416,448])
print('Off diagonal static curvature operator',eT)
assert eT=={0:9,128:825,352:36,416:84,448:126}
K=np.block([[2*np.array(mul(P[i],P[j])) if i!=j else np.zeros((16,16),dtype=np.int64) for j in range(9)] for i in range(9)])
assert np.array_equal(K@K,14*K+32*np.eye(144,dtype=np.int64))
assert np.array_equal((Z1.T@Z1).toarray(),224*np.eye(144,dtype=np.int64)+14*K)
electric=spectrum(Z1.T@Z1,[196,448])
assert electric=={196:128,448:16}
print("Off diagonal electric operator",electric)
fcols=sparse_forms([F.get((i,j),{}) for j in range(9) for i in range(9)],2).toarray().T.reshape(9,-1).T
assert np.array_equal(fcols.T@fcols,256*np.eye(9,dtype=np.int64))
assert not np.any(t9@fcols)
# Scaled Casimirs of F4 for all dominant weights through 96 (doubled coordinates).
low=[]
for a,b,c,d in product(range(5),repeat=4):
    if a<b+c+d or b<c or c<d or len({a%2,b%2,c%2,d%2})!=1: continue
    E=sum(u*(u+2*v) for u,v in zip((a,b,c,d),(11,5,3,1)))
    if E<=96:low.append(E)
assert sorted(low)==[0,48,72,96]
assert Q(128*(72-16),448)==16
for shift,ke in [(16,448),(34,196)]:
    assert Q(128*(7*96//8-10-shift),ke)>16
print("Extra transverse scalar lower bound m^2 L0^2 >= 16")
# Matched gauge potential and the quotient estimates.
x,r,E=sy.symbols("x r E")
assert sy.expand(2+r-4*x+2*(1-r)*x**2+r*x**4-(x-1)**2*(2+r+2*r*x+r*x**2))==0
assert sy.expand(14*256+32*(E-32)-256*(E/8+10))==0
assert all(e>32 for e in low if e>=72)
assert 4*(39-30)==36
print("All checks passed.")
