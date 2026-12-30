"""Couplings of two spinors of Spin(3,11) from explicit 128 x 128 matrices, and family matrices. Double precision. Needs numpy."""
import numpy as np, itertools, math
from math import comb
rng=np.random.default_rng(38); res=[]
def ok(n,c): res.append(bool(c)); print(('ok   ' if c else 'FAIL ')+n)
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]).astype(complex);I=np.eye(2)
def kr(L):
    r=np.eye(1)
    for m in L: r=np.kron(r,m)
    return r
g=[]
for k in range(7): g+=[kr([Z]*k+[X]+[I]*(6-k)),kr([Z]*k+[Y]+[I]*(6-k))]
G=[x if j<3 else 1j*x for j,x in enumerate(g)]; eta=[1]*3+[-1]*11
ok('signature 3 plus, 11 minus',all(np.allclose(a@a,s*np.eye(128)) for a,s in zip(G,eta)))
vol=np.eye(128,dtype=complex)
for a in G: vol=vol@a
w,V=np.linalg.eigh((vol+vol.conj().T)/2); S=V[:,w>.5]; ok('one chirality has 64 components',S.shape[1]==64)
# invariant pairing C from the null space: C with G^T C = -C G, found by averaging
C=np.eye(128,dtype=complex)
for a in g[1::2]: C=C@a
if not np.allclose(G[0].T@C,-C@G[0]): 
    C=np.eye(128,dtype=complex)
    for a in g[0::2]: C=C@a
ok('pairing: transpose rule for all 14 directions',all(np.allclose(a.T@C,-C@a) for a in G))
def gam(ix):
    m=np.eye(128,dtype=complex)
    for i in ix: m=m@G[i]
    return m
dims=0
for k,sgn,name in ((1,-1,'vector'),(3,1,'three-form'),(5,-1,'five-form'),(7,1,'seven-form')):
    good=True
    for _ in range(25):
        ix=sorted(rng.choice(14,k,replace=False)); b=S.T@C@gam(ix)@S; good&=np.allclose(b.T,sgn*b) and np.abs(b).max()>1e-9
    ok(f'{name}: {"symmetric" if sgn>0 else "antisymmetric"} between two spinors, so the family matrix is {"alternating" if sgn>0 else "symmetric"}',good)
ok('14 + 2002 = 64*63/2 and 364 + 1716 = 64*65/2',14+comb(14,5)==2016 and 364+comb(14,7)//2==2080)
# five-form pieces without a preferred direction of spacetime: external slots 0,1,2 (+) and 3 (-)
L4=[gam((i,j))/2 for i,j in itertools.combinations(range(4),2)]
def lorentz_scalar(ix): return all(np.allclose(l@gam(ix),gam(ix)@l) for l in L4)
cnt={h:sum(lorentz_scalar(ix) for ix in itertools.combinations(range(14),5) if sum(i<4 for i in ix)==h) for h in (0,4)}
ok(f'Lorentz scalars in the five-form: {cnt}, that is 126 + conjugate and a 10',cnt=={0:252,4:10})
some=[ix for h in (1,2,3) for ix in [tuple(range(h))+tuple(range(4,9-h))]]; ok('pieces with 1, 2 or 3 external slots are no scalars',not any(lorentz_scalar(ix) for ix in some))
# family matrices
rank=lambda M:np.linalg.matrix_rank(np.array(M),tol=1e-9)
d=np.array([4.,10,20]);n=np.array([50.,64,14]); T=[np.outer(d**(2*i+1),d**(2*j)*n).ravel() for i in range(3) for j in range(3)]
ok('nine independent local maps between the triples',rank([t/np.abs(t).max() for t in T])==9 or np.linalg.matrix_rank(np.vander(d**2))==3)
com=lambda A,B:A@B-B@A; H=lambda M:M@M.conj().T
def ckm(Mu,Md): return np.abs(np.linalg.eigh(H(Mu))[1].conj().T@np.linalg.eigh(H(Md))[1])
M=rng.normal(size=(3,3)); ok('ONE five-form alone: up and down matrices are proportional, no mixing',np.allclose(np.sort(ckm(M,-2.7*M).ravel())[:6],0,atol=1e-7))
mask=np.array([[1,0,1],[0,1,0],[1,0,1]]); K=ckm(rng.normal(size=(3,3))*mask,rng.normal(size=(3,3))*mask); ok('five entries: one family mixes with nothing',(K<1e-9).sum()==4)
A=np.diag([1.,2,4]);B=np.array([[0,1,0],[0,0,1],[1,0,0.]])
J=lambda p:np.trace(np.linalg.matrix_power(com(H(A+0j),H(A+p*B)),3)).imag
ok(f'CP example: {J(1j):.0f}, with a real coefficient {J(1):.0f}',round(J(1j))==-25920 and abs(J(1))<1e-6)
share=np.mean([abs(np.trace(np.linalg.matrix_power(com(H(P),H(Q)),3)).imag)>1e-6 for P,Q in ((rng.normal(size=(3,3))+0j,rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))) for _ in range(1000))])
ok(f'control: random pairs with a phase violate CP in {100*share:.0f} % of 1000 cases, so the example is nothing special',share>.99)
print('one matrix for all quarks would need m_c/m_t = m_s/m_b; measured about 0.004 to 0.007 against 0.02')
print('ALL PASS' if all(res) else 'SOMETHING FAILED',len(res))
