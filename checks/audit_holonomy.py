"""Holonomy-group scalar and anomaly checks. No external modules. Run Python 3.10+, without -O.
This checks finite representation algebra and polynomial certificates, not the continuum derivation.
Weights in orthonormal coordinates are doubled.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, permutations, product
from math import comb, prod
if not __debug__:
    raise SystemExit("Run without -O. Checks depend on assertions.")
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

def tens(A,B):
    out=Counter()
    for x,n in A.items():
        for y,m in B.items():
            out[add(x,y)]+=n*m
    return out
def ext(A,k):
    return Counter(tuple(map(sum,zip(*p))) for p in combinations(A.elements(),k))
def sym(A):
    return tens(A,A)-ext(A,2)
V=Counter([z]+[unit(i,s) for s in (-1,1) for i in range(4)])
S=Counter(product((-1,1),repeat=4))
one=Counter([z])
C={1:one,9:V,16:S,36:ext(V,2),44:sym(V)-one,84:ext(V,3),126:ext(V,4),128:tens(V,S)-S}
ir=summands(128)
order=sorted(ir)
assert set(ir)==set(C)
alternant=[]
for p in permutations(range(4)):
    s=(-1)**sum(p[i]>p[j] for i,j in combinations(range(4),2))
    for signs in product((1,-1),repeat=4):
        alternant.append((tuple(rho[p[i]]*signs[i] for i in range(4)),s*prod(signs)))
def mult(A,d):
    x=add(ir[d],rho)
    return sum(n*A[tuple(i-j for i,j in zip(x,y))] for y,n in alternant)
for d,A in C.items():
    assert sum(A.values())==d and mult(A,d)==1
def low_branch(A):
    ans=[d for d in order for _ in range(mult(A,d))]
    assert sum(ans)==sum(A.values())
    return ans

def spectrum():
    # F4 dominant weights in doubled coordinates. With E<=104 the
    # leading coordinate cannot exceed 4 (5^2+22*5=135).
    low={}
    for a,b,c,d in product(range(5),repeat=4):
        if a<b+c+d or not b>=c>=d or len({x%2 for x in (a,b,c,d)})!=1:
            continue
        e=cas4((a,b,c,d),rhoG)
        if e<=104:
            assert e not in low
            low[e]=(a,b,c,d)
    assert sorted(low)==[0,48,72,96,104]
    P=one+V+S
    Q=S+C[36]
    reps={0:one,48:P,72:Q,96:ext(P,2)-Q,104:sym(P)-P-one}
    assert low_branch(sym(S))==[1,9,126]
    assert low_branch(ext(S,2))==[36,84]
    print("E | F4 size | branch | trace-free symmetric, vector, TT multiplicities")
    for e,A in reps.items():
        br=low_branch(A)
        assert sum(br)=={0:1,48:26,72:52,96:273,104:324}[e]
        ns=br.count(9)+br.count(126)
        nv=br.count(16)
        # Trace-free symmetrized gradient kernel = Killing 52.
        tt=ns-nv+int(e==72)
        assert tt==(e==104)
        print(e,sum(br),br,(ns,nv,tt),sep=" | ")
    found=[]
    for block,copies in [(1,45),(16,10),(36,1),(84,1)]:
        T=tens(S,C[block])
        for e,A in reps.items():
            m2=e-cas4(ir[block],rho)
            if m2>0: continue
            br=low_branch(A)
            n=sum(mult(T,d) for d in br) - (br.count(block) if e else 0)
            if n: found.append((block,e,m2,n*sum(br)*copies))
    assert found==[(16,0,-36,10),(36,48,-8,26),(84,48,-24,26),(84,72,0,52)]
    print("Block, E, fixed gauge m^2, multiplicity:",found)
    # Scalar cutoff and absence of all lower SU(3) representations
    # with trivial center, except 1 and 8.
    assert [(p,q) for p,q in product(range(5),repeat=2) if
            (p-q)%3==0 and 4*(p*p+p*q+q*q+3*p+3*q)<=36]==[(0,0),(1,1)]

def rank(M):
    A=[list(map(F,r)) for r in M]
    piv=0
    for j in range(len(A[0])):
        k=next((i for i in range(piv,len(A)) if A[i][j]),None)
        if k is None: continue
        A[k],A[piv]=A[piv],A[k]
        row=A[piv]
        for i in range(piv+1,len(A)):
            A[i]=[a-b*A[i][j]/row[j] for a,b in zip(A[i],row)]
        piv+=1
    return piv

def anomaly():
    print("All B4 dimensions up to 128:",order)
    # Independent even moments through degree 6, using signed permutations.
    exps=[(0,0,0,0),(2,0,0,0),(4,0,0,0),(2,2,0,0),
          (6,0,0,0),(4,2,0,0),(2,2,2,0)]
    M=[[sum(n*prod(t**k for t,k in zip(w,e)) for w,n in C[d].items())
        for d in order] for e in exps]
    for r in M: print(r)
    A=[9,-7,0,5,0,-3,1,0]
    B=[0,0,0,0,1,1,0,-1]
    assert rank(M)==6 and all(dot(row,A)==dot(row,B)==0 for row in M)
    assert rank([A,B])==2
    # Independent exhaustive search. Both sides of the anomaly must have
    # equal dimension. Enumerate every nonnegative list through 128 per side.
    seen=defaultdict(list)
    def visit(i,remain,counts):
        if i==len(order):
            key=tuple(dot(r,counts) for r in M)
            seen[key].append(tuple(counts))
            return
        d=order[i]
        for n in range(remain//d+1):
            visit(i+1,remain-n*d,counts+[n])
    visit(0,128,[])
    collisions=[(key[0],a,b) for key,L in seen.items() for a,b in combinations(L,2)]
    print("One-side sums examined:",sum(map(len,seen.values())))
    print("All distinct pairs with matching moments:",collisions)
    assert len(collisions)==1
    dim,a,b=collisions[0]
    assert dim==128 and tuple(i-j for i,j in zip(b,a)) in (tuple(B),tuple(-x for x in B))
    # Three lowest Dirac blocks by comparing the shifted Weyl orbits.
    shifts=[add(ir[d],rho) for d in (44,84,128)]
    assert shifts[0]==rhoG
    def ref(x,y):
        k=F(2*dot(x,y),dot(y,y))
        return tuple(a-k*b for a,b in zip(x,y))
    assert ref(shifts[2],(1,-1,-1,-1))==rhoG
    assert ref(ref(shifts[1],(1,-1,-1,-1)),(0,0,0,2))==rhoG
    print("Chiral weights: +44 +84 -128, total dimension 256, index +3.")
    print("CP2 singlet pair charges +/-1 vs +/-3:",[(q,2*((9*q*q-1)//8)+1) for q in (1,3)])


def shifted(values,base):
    """Coefficients about base, using exact finite differences by interpolation."""
    coeff=[]
    for j,v in enumerate(values):
        # Interpolation with ordinary Lagrange polynomials, abscissa j-base.
        term=[F(v)]
        for k in range(len(values)):
            if j==k: continue
            term=[(x*(base-k)+y)/(j-k) for x,y in zip(term+[F(0)],[F(0)]+term)]
        if not coeff: coeff=[F(0)]*len(term)
        coeff=[x+y for x,y in zip(coeff,term)]
    return coeff

def positivity():
    def potential(E,b,t):
        a=-5*b-12*t
        return -(288*(4*a+14*b)**2+E*(12*a*a+120*a*b+210*b*b)
             -144*(4*a+16*b)**2-144*(4*a+12*b)**2
             +72*E*(4*a+12*b)*t-36*E*(E-56)*t*t)
    def tensor(E,r):
        return (E+2*r)*(E-56)-32*(E-36+r)
    def entries(E):
        A=potential(E,1,0)
        C=potential(E,0,1)
        B=F(potential(E,1,1)-A-C,2)
        return A,B,C
    def detnum(E):
        a,b,c=entries(E)
        # Multiply det by h numerator to clear denominators.
        return (a*c-b*b)*tensor(E,-4)-a*144*(F(15,16)*E**2-36*E)*4*(E-56)
    for E in range(7):
        assert tensor(E,-4)==(E-72)*(E-24)
        assert tensor(E,20)==(E-72)*(E+24)
        assert entries(E)==(90*E+1152,288*E,36*E*(E-8))
    # Degree <=5. Six evaluations determine all shifted coefficients.
    v=shifted([detnum(E) for E in range(6)],104)
    assert min(v)>0
    print("Cleared determinant in powers of E-104:",[str(i) for i in v])
    ratio=F(113223,33280)
    def ratio_gap(E):
        return detnum(E)-(ratio-1)*entries(E)[1]**2*tensor(E,-4)
    gap=shifted([ratio_gap(E) for E in range(6)],104)
    assert gap[0]==0 and min(gap[1:])>0
    print("Sharp minimum of the conservative ratio:",ratio,"at E=104.")
    assert entries(48)==(5472,13824,69120)
    # Check both breathing masses with x=exp(-2b).
    for n,c,expected in [(16,144,8),(4,6,4)]:
        assert F(4*c,F(n*(n+2),4))==expected
        print("Breathing mass squared in internal dimension",n,":",expected)
    # CP2 SU(3) scalar bound after the warp constraint.
    for delta,cut in [(F(1),12),(F(1,3),32)]:
        def sc(E,b,t):
            return (48-6*E)*b*b+12*E*(b+2*t)**2+delta*6*E*(E-8)*t*t
        def determinant(E):
            A=sc(E,1,0)
            C=sc(E,0,1)
            B=(sc(E,1,1)-A-C)/2
            return A*C-B*B
        vals=shifted([determinant(E) for E in range(4)],cut)
        assert min(vals)>0
        if delta<1: assert F(cut-12,4)-5*delta/(1-delta)>0
        print("CP2 cleared scalar determinant coefficients at",cut,":",list(map(str,vals)))

def tensor_checks():
    """Direct CP2 tensors on all ten symmetric basis directions."""
    I=range(4)
    J=[[int(i==j+1 and j%2==0)-int(j==i+1 and i%2==0) for j in I] for i in I]
    def R(m,n,i,j):
        return ((m==i)*(n==j)-(m==j)*(n==i)+J[i][m]*J[j][n]-J[i][n]*J[j][m]
                +2*J[m][n]*J[i][j])
    for p in I:
        for q in range(p,4):
            H=[[int((i,j)==(p,q) or (i,j)==(q,p)) for j in I] for i in I]
            for m,n in product(I,repeat=2):
                jhj=sum(J[m][i]*J[n][j]*H[i][j] for i,j in product(I,repeat=2))
                k=sum(H[i][j]*R(m,i,u,v)*R(n,j,u,v)
                      for i,j,u,v in product(I,repeat=4))
                assert k==4*(m==n)*(p==q)-4*H[m][n]+36*jhj
    print("CP2 alpha K eigenvalues on traceless metric types: 4 and -5.")

if __name__=="__main__":
    spectrum()
    anomaly()
    positivity()
    tensor_checks()
    print("Finite checks passed. Analytic assumptions are listed in the paper.")
