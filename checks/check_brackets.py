"""Part VIII and Figure 12: the Jordan products, derivations, 192 brackets, stabilizers, Lemma 1 and equation (14).
Exact integers unless FP64 is stated."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, csv, itertools, os, sys
from fractions import Fraction as F
from albert_algebra import *
np.random.seed(5)
D='data/'
I=np.eye(27,dtype=np.int64)
print("octonion norm multiplicative on basis sums:", all(
  (lambda a,b: np.dot(omul(a,b),omul(a,b))==np.dot(a,a)*np.dot(b,b))(np.random.randint(-5,6,8),np.random.randint(-5,6,8)) for _ in range(200)))
nonass=0
for i,j,k in itertools.product(range(8),repeat=3):
    e=np.eye(8,dtype=np.int64)
    if np.any(omul(omul(e[i],e[j]),e[k])!=omul(e[i],omul(e[j],e[k]))): nonass+=1
print("non-associative basis triples:",nonass)
print("products computed:",27*27,"commutative:",np.array_equal(T,np.transpose(T,(1,0,2))))
# Gram check: tr(2 u o v)=2*GRAM
print("trace form diagonal (1 on E_i, 2 on v_ij):",np.array_equal(T@TR,2*np.diag(GRAM)))
# Jordan identity (x^2 o y) o x = x^2 o (y o x), random integer x,y ; scaled by 8
def P2(a,b): return np.einsum('a,b,abc->c',a,b,T)
ok=True
for _ in range(60):
    x=np.random.randint(-3,4,27); y=np.random.randint(-3,4,27)
    x2=P2(x,x)
    ok&=np.array_equal(P2(P2(x2,y),x),P2(x2,P2(y,x)))
print("Jordan identity on 60 random integer pairs:",ok)
# generators D_ij(u)=4[L_ei,L_v]; with 2L integer: 4[L,L]=[2L,2L]
gens={}
for (i,j) in PAIRS:
    for k in range(8):
        A=Lop(I[i]);B=Lop(I[idx(i,j,k)])
        gens[(i,j,k)]=A@B-B@A
def isder(M):
    # M(a o b) = Ma o b + a o Mb on all 729 ordered pairs, using 2(a o b)=T
    lhs=np.einsum('cd,abd->abc',M,T)
    rhs=np.einsum('da,dbc->abc',M,T)+np.einsum('db,adc->abc',M,T)
    return np.array_equal(lhs,rhs)
print("24 generators are derivations on all 729 ordered pairs:",all(isder(M) for M in gens.values()))
print("generators antisymmetric for the trace form:",all(np.array_equal((GRAM[:,None]*M),-(GRAM[:,None]*M).T) for M in gens.values()))
# u=1 agrees with real rotations
def rot(i,j):
    A=np.zeros((3,3,8),dtype=np.int64);A[i,j,0]=1;A[j,i,0]=-1
    M=np.zeros((27,27),dtype=np.int64)
    for a in range(27):
        X=to_mat(I[a]); M[:,a]=from_mat(matmul(A,X)-matmul(X,A))
    return M
for (i,j) in PAIRS: print("D%d%d(1) = [A%d%d, .]:"%(i+1,j+1,i+1,j+1),np.array_equal(gens[(i,j,0)],rot(i,j)))
R12,R13,R23=rot(0,1),rot(0,2),rot(1,2)
print("[A12,A13] = -A23 as operators on J:",np.array_equal(R12@R13-R13@R12,-R23))
q=np.zeros(27,dtype=np.int64); q[:3]=[1,2,-3]
lam=[1,2,-3]
print("eq (11): A_ij q = (l_j-l_i) v_ij(1):",all(np.array_equal(rot(i,j)@q,(lam[j]-lam[i])*I[idx(i,j,0)]) for i,j in PAIRS))
for (i,j) in PAIRS:
    M=np.array([gens[(i,j,k)]@q for k in range(8)])
    print("D%d%d(e_k) q = %d v_%d%d(e_k) for all k:"%(i+1,j+1,lam[j]-lam[i],i+1,j+1),np.array_equal(M,(lam[j]-lam[i])*I[3+8*PAIRS.index((i,j)):3+8*PAIRS.index((i,j))+8]))
# 192 brackets
combos=[((1,2),(0,1),(0,2)),((0,2),(0,1),(1,2)),((0,1),(0,2),(1,2))]
rows=[];tabs={}
for out,r,c in combos:
    tab=np.zeros((8,8),dtype=int);sg=np.zeros((8,8),dtype=int);mats=[]
    for a in range(8):
        for b in range(8):
            X=gens[(*r,a)];Y=gens[(*c,b)]
            w=(X@Y-Y@X)@q
            nz=np.nonzero(w)[0]; assert len(nz)==1
            assert nz[0] in range(idx(*out,0),idx(*out,0)+8)
            tab[a,b]=nz[0]-idx(*out,0); sg[a,b]=np.sign(w[nz[0]]); mag=abs(w[nz[0]])
            assert mag==abs(lam[out[1]]-lam[out[0]])
            mats.append(w)
            rows.append(dict(output_block="%d-%d"%(out[0]+1,out[1]+1),row_block="%d-%d"%(r[0]+1,r[1]+1),column_block="%d-%d"%(c[0]+1,c[1]+1),row_unit=a,column_unit=b,output_unit=int(tab[a,b]),sign=int(sg[a,b]),magnitude=int(mag),signed_value=int(w[nz[0]])))
    tabs[out]=(tab,sg)
    print("output",out[0]+1,out[1]+1,"gap",mag,"rank of 64 outputs:",np.linalg.matrix_rank(np.array(mats,dtype=float)),"unit = row xor column:",np.array_equal(tab,np.arange(8)[:,None]^np.arange(8)[None,:]))
    for a in range(8): print("   "," ".join(("+" if sg[a,b]>0 else "-")+str(tab[a,b]) for b in range(8)))
print("brackets evaluated:",len(rows))
with open(D+'fig12_brackets.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
# full f4: generated Lie algebra
S=[M.astype(float).ravel() for M in gens.values()]
basis=np.array(S)
def rank(M): return np.linalg.matrix_rank(M,tol=1e-8)
G=list(gens.values())
allv=[M.ravel() for M in G]
for a,b in itertools.combinations(range(24),2): allv.append((G[a]@G[b]-G[b]@G[a]).ravel())
B=np.array(allv,dtype=float); u,s,vt=np.linalg.svd(B,full_matrices=False); r=int((s>1e-8).sum()); print("dimension of the Lie algebra spanned by generators and brackets (FP64 rank):",r)
f4=vt[:r].reshape(r,27,27)
# closure
v=vt[:r]; X=np.tensordot(np.random.randn(r),f4,1);Y=np.tensordot(np.random.randn(r),f4,1);Z=(X@Y-Y@X).ravel(); print("closed under bracket (residual FP64): %.1e"%np.linalg.norm(Z-v.T@(v@Z)))
def stab(qv):
    A=np.array([M@qv for M in f4]).T   # 27 x r
    u,s,vv=np.linalg.svd(A); k=int((s>1e-8).sum()); return [np.tensordot(vv[i],f4,1) for i in range(k,r)],k
def commutant_dim(gs):
    # dimension of the commutant on J0 (26)
    # orthonormal basis of J with trace form then remove identity
    W=np.diag(np.sqrt(GRAM.astype(float))); Wi=np.diag(1/np.sqrt(GRAM.astype(float)))
    one=np.zeros(27);one[:3]=1/np.sqrt(3); Q0=np.linalg.svd(one[None,:])[2][1:]   # 26x27
    c=np.zeros((26*26,26*26))
    for _ in range(2):
        g=sum(np.random.randn()*m for m in gs); g=Q0@(W@g@Wi)@Q0.T
        K=np.kron(g,np.eye(26))-np.kron(np.eye(26),g.T)
        c+=K.T@K
    ev=np.linalg.eigvalsh(c); return int((ev<1e-7).sum())
for name,d in (("zero",[0,0,0]),("two equal",[2,-1,-1]),("two equal, other sign",[-2,1,1]),("regular",[1,2,-3]),("regular det 0",[1,0,-1])):
    qv=np.zeros(27);qv[:3]=d
    gs,orb=stab(qv); print("%-22s stabilizer dim %d orbit dim %d dimension of commutant on J0 %d"%(name,len(gs),orb,commutant_dim(gs)))
print("expected commutant: 26 -> 1; 1+9+16 -> 3; 1+1+8+8+8 -> 4+3 = 7")
# invariant 16-planes at a regular point: sums from {1,1,8,8,8}, at two-equal {1,9,16}
print("subsets of {1,9,16} with sum 16:",[s for n in range(1,4) for s in itertools.combinations((1,9,16),n) if sum(s)==16])
print("subsets of {1,1,8v,8s,8c} with sum 16:",[s for n in range(1,6) for s in itertools.combinations(((1,'a'),(1,'b'),(8,'v'),(8,'s'),(8,'c')),n) if sum(x[0] for x in s)==16])
# equation (14) exact: sum over normalised basis b=v/sqrt2 ; b o b = (v o v)/2 = T[v,v]/4
for i,(blocks) in enumerate([((0,1),(0,2)),((0,1),(1,2)),((0,2),(1,2))]):
    s=sum(T[idx(*bl,k),idx(*bl,k)] for bl in blocks for k in range(8))   # = 4*sum b o b
    print("eq (14), 4*(sum b o b) for blocks",[(a+1,b+1) for a,b in blocks],"=",s[:3],"off-diagonal zero:",not s[3:].any()," p = sum/4 - I =",[F(int(x),16)-1 for x in s[:3]])
# (14) and (15) on a generic, non diagonal point: move by a random group element exp(X) (FP64)
from scipy.linalg import expm
g=expm(np.tensordot(np.random.randn(r)*0.7,f4,1))
qd=np.zeros(27);qd[:3]=[0.9,-0.2,-0.7]; Q=g@qd; e=[g@I[i].astype(float) for i in range(3)]
L=lambda x: Lop(x)/2.0
for i in range(3):
    ev,V=np.linalg.eig(L(e[i]));
    # J_1/2(p) orthonormal basis for trace form
    W=np.sqrt(GRAM.astype(float)); Ls=(W[:,None]*L(e[i]))/W[None,:]; w,U=np.linalg.eigh((Ls+Ls.T)/2); sel=np.abs(w-0.5)<1e-9
    b=(U[:,sel]/W[:,None]).T; mix=np.linalg.qr(np.random.randn(16,16))[0]; b=mix@b
    p=sum(L(x)@x for x in b)/4-TR
    print("generic point, i=%d: dim J_1/2 = %d, |(14) - p| = %.1e"%(i+1,sel.sum(),np.linalg.norm(p-e[i])))
# (15): curve Q(t)=g(t) diag(l(t)) ; numeric derivative, exact by linear algebra: dQ = X q + dl
X=np.tensordot(np.random.randn(r),f4,1); dl=np.array([0.3,-0.5,0.2]); dQ=X@qd; dQ[:3]+=dl
for i in range(3):
    dp=X@I[i]
    for j in range(3):
        if j==i: continue
        a,b=min(i,j),max(i,j); sl=slice(idx(a,b,0),idx(a,b,0)+8)
        assert np.allclose(dQ[sl],(qd[i]-qd[j])*dp[sl])
print("eq (15) holds for a random tangent (FP64) for all i, j")
# closure of the two-equal distribution (bracket in the stabilizer) against regular
q2=np.zeros(27);q2[:3]=[2,-1,-1]
mx=0
for a in range(8):
    for b in range(8):
        for r1,r2 in (((0,1),(0,1)),((0,1),(0,2)),((0,2),(0,2))):
            M=gens[(*r1,a)]@gens[(*r2,b)]-gens[(*r2,b)]@gens[(*r1,a)]; mx=max(mx,np.abs(M@q2).max())
print("two equal: brackets inside V12+V13 act on q as",mx,"(0 = symmetric space)")
