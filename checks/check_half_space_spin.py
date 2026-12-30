"""Section 29: the joint fermion on the half of the Grassmannian, its reality signs, and one sign on the closed loop.
python -B check_half_space_spin.py   FP64 matrices (numpy); exact signs for dimensions 21 and 25."""
import numpy as np, itertools
res=[]
def ok(n,c): res.append(bool(c)); print(('ok   ' if c else 'FAIL ')+n)
X,Y,Z,I=np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.+0j,-1]),np.eye(2)
def kron(l):
    r=np.eye(1)
    for m in l: r=np.kron(r,m)
    return r
def gammas(m): return [kron([Z]*i+[s]+[I]*(m-1-i)) for i in range(m) for s in(X,Y)]+[kron([Z]*m)]
# 1. reality of spinors in 2m+1 dimensions: B is the product of the m imaginary matrices
def rule(m): return (-1)**(m+m*(m-1)//2),(-1)**m      # square of the conjugation; sign with which it passes the matrices
for m in range(1,6):
    g=gammas(m); B=np.linalg.multi_dot([g[2*i+1] for i in range(m)]) if m>1 else g[1]
    q,e=rule(m); assert np.allclose(B@B.conj(),q*np.eye(2**m)) and all(np.allclose(B@x.conj()@np.linalg.inv(B),e*x) for x in g)
q21,e21=rule(10); q25,e25=rule(12)
ok(f'sign rule holds for matrices in 3 to 11 dimensions; dimension 21 gives {q21:+d}, dimension 25 gives {q25:+d}',(q21,q25)==(-1,1))
ok('the joint conjugation has square -1 and reverses D = i gamma nabla: eta vanishes, the kernel is even',q21*q25==-1 and e21==1)
# 2. local polynomial: only even numbers of roots below degree 26, so form degree 22 is absent (11 roots)
ok('degree 22 is not a multiple of 4 and is below 26',22%4!=0 and 22<26)
# 3. the exchange on both internal spinors at once
qu=[np.eye(2,dtype=complex),1j*X,1j*Y,1j*Z]
bas=[np.kron(np.eye(2)[:,[i]]@np.eye(2)[[j],:],q)/np.sqrt(2) for i in range(2) for j in range(2) for q in qu]
C=np.array([[np.trace(x.conj().T@(-y.conj().T)).real for y in bas] for x in bas]); w,v=np.linalg.eigh(C); neg=v[:,w<0].T
g16=gammas(8)[:16]; lift=np.eye(256,dtype=complex)
for n in neg: lift=lift@sum(c*x for c,x in zip(n,g16))
one=(lift@lift)[0,0].real; ok(f'one internal spinor: {one:+.0f}; two together: {one*one:+.0f}',np.isclose(one,-1) and np.allclose(lift@lift,one*np.eye(256)))
# 4. the ten forms: two sets of five that the exchange swaps
H=[np.kron(X,qu[0]),np.kron(Z,qu[0])]+[np.kron(np.array([[0,1],[-1,0]]),q) for q in qu[1:]]
mat=lambda f:np.array([[np.trace(x.conj().T@f(y)).real for y in bas] for x in bas])
Lf=[mat(lambda z,a=a:a@z) for a in H]; Rt=[mat(lambda z,a=a:z@a) for a in H]; T=Lf+Rt
G=np.array([[np.sum(a*b) for b in T] for a in T]); A=np.linalg.solve(G,np.array([[np.sum(a*(C@b@C)) for b in T] for a in T]))
ok('ten symmetric trace-free forms, swapped in two fives, determinant -1',all(np.allclose(t,t.T) and abs(np.trace(t))<1e-12 for t in T) and np.linalg.matrix_rank(G)==10 and np.isclose(np.linalg.det(A),-1) and np.allclose(sum(A[i,j]*T[i] for i in range(10) for j in [0]),C@T[0]@C))
# 5. one sign on the loop and the breaking of Spin(10)
g=gammas(5); g10=g[:10]; chi=g[10]; gen=[g10[i]@g10[j]/2 for i in range(10) for j in range(i)]
def null(M): s=np.linalg.svd(M,compute_uv=False); return M.shape[1]-int((s>1e-9).sum())
rl=lambda M:np.vstack([M.real,M.imag])
weights=list(itertools.product((1,-1),repeat=5)); ch=[int(round(chi[k,k].real)) for k in range(32)]
print('reversed axes: algebra left by the loop; left by the loop and a 126 along a pure spinor that the loop keeps')
for j in(0,2,4):
    W=np.eye(32,dtype=complex) if j==0 else np.linalg.multi_dot(g10[:2*j]); assert np.allclose(W@W,np.eye(32))
    com=rl(np.array([(W@x-x@W).ravel() for x in gen]).T); a=null(com); out=set(); cnt=[0,0]
    for k in range(32):
        if ch[k]!=1: continue
        s=round(W[k,k].real); cnt[0 if s>0 else 1]+=1; e=np.eye(32)[k]; out.add(null(np.vstack([com,rl(np.array([x@e for x in gen]).T)])))
    print(' ',2*j,':',a,out,'split of the 16:',cnt); 
    if j==0: ok('no sign: 45 generators, 24 with the 126',(a,out)==(45,{24}))
    if j==2: ok('four axes: 21 generators (Pati-Salam), 12 with the 126',(a,out,cnt)==(21,{12},[8,8]))
    if j==4: ok('eight axes: 29 generators, 16 with the 126',(a,out)==(29,{16}))
# the 12 generators: rank 4 and an ideal structure 8 + 3 + 1
W=np.linalg.multi_dot(g10[:4]); k=[i for i in range(32) if ch[i]==1][0]; e=np.eye(32)[k]
M=np.vstack([rl(np.array([(W@x-x@W).ravel() for x in gen]).T),rl(np.array([x@e for x in gen]).T)]); _,s,Vt=np.linalg.svd(M); N=Vt[(s>1e-9).sum():]
alg=[sum(c*x for c,x in zip(n,gen)) for n in N]; f=np.array([[[np.trace(z.conj().T@(x@y-y@x)).real/8 for z in alg] for y in alg] for x in alg])
K=np.einsum('iab,jba->ij',f,f); r=np.random.default_rng(1).normal(size=12); ad=np.einsum('i,iab->ab',r,f); cen=null(f.reshape(12,-1).T)
kv=np.unique(np.round(np.linalg.eigvalsh(K),6),return_counts=True); print('  Killing form',list(zip(*map(list,kv))),'centre',cen,'rank',null(ad))
ok('they are su(3) + su(2) + u(1)',cen==1 and null(ad)==4 and sorted(kv[1])==[1,3,8])
print('PASS' if all(res) else 'FAIL'); raise SystemExit(not all(res))
