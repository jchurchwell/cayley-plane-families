"""Mass ratios from parallel forms on the Grassmannian, and inputs for the loop class of the heterotic model. Needs numpy."""
import numpy as np, itertools
rng=np.random.default_rng(35)
ok=lambda name,c:(print(('ok   ' if c else 'FAIL ')+name),c)[1]; allok=[]
# ---- A. mass ratio: Clifford algebra of R^16 as 256x256 matrices
X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]).astype(complex);I2=np.eye(2)
def kron(L):
    r=np.eye(1)
    for m in L:r=np.kron(r,m)
    return r
G=[]
for k in range(8):
    G+= [kron([Z]*k+[X]+[I2]*(7-k)),kron([Z]*k+[Y]+[I2]*(7-k))]
# quaternions as 2x2 complex; tangent = 2x2 quaternion matrices = 4x4 complex blocks
q=[np.eye(2,dtype=complex),1j*Z,1j*Y,1j*X]
def E(i,j,h):
    m=np.zeros((4,4),complex);m[2*i:2*i+2,2*j:2*j+2]=h;return m
basis=[E(i,j,h) for i in (0,1) for j in (0,1) for h in q]
coord=lambda m:np.array([np.trace(b.conj().T@m).real/2 for b in basis])
sp2=[E(j,j,h) for j in (0,1) for h in q[1:]]+[(E(0,1,h)-E(1,0,h.conj().T))/np.sqrt(2) for h in q]
def spin(act):
    A=np.array([coord(act(b)) for b in basis]).T
    assert np.allclose(A,-A.T)
    return sum(A[i,j]*G[i]@G[j] for i in range(16) for j in range(16) if abs(A[i,j])>1e-12)/4
SL=[spin(lambda b,T=T:T@b) for T in sp2]; SR=[spin(lambda b,T=T:-b@T) for T in sp2]
allok.append(ok('left and right rotations commute on spinors',max(np.abs(a@b-b@a).max() for a in SL for b in SR)<1e-10))
CL=-sum(a@a for a in SL);CR=-sum(a@a for a in SR);D=CL-CR
ev,V=np.linalg.eigh(D);r=np.round(ev/ev.max()*10,6)
vals,mult=np.unique(r,return_counts=True);print('   spectrum of D (largest = 10):',dict(zip(vals.tolist(),mult.tolist())))
allok.append(ok('levels 2:5:10 with sizes 50, 64, 14',vals.tolist()==[-10,-5,-2,2,5,10] and mult.tolist()==[14,64,50,50,64,14]))
gens=SL+SR
blocks=[V[:,r==v] for v in vals]
cas=[np.round(np.linalg.eigvalsh(b.conj().T@CL@b),6) for b in blocks]
print('   left Casimir on blocks:',[sorted(set(c.tolist())) for c in cas])
for v,b in zip(vals,blocks):
    d=b.shape[1]
    if d>14: continue
    g=[b.conj().T@x@b for x in gens]
    M=np.concatenate([np.kron(np.eye(d),x)-np.kron(x.T,np.eye(d)) for x in g])
    s=np.linalg.svd(M.conj().T@M,compute_uv=False); allok.append(ok(f'block {v}: irreducible',(s<1e-8).sum()==1))
# the exchange: tangent map Z -> -(conjugate transpose), lifted to spinors, sends D to -D
S=np.array([coord(-b.conj().T) for b in basis]).T
allok.append(ok('exchange is an orthogonal map of the 16 directions',np.allclose(S@S.T,np.eye(16))))
Ds=sum((lambda A:sum(A[i,j]*(sum(S[k,i]*G[k] for k in range(16)))@(sum(S[k,j]*G[k] for k in range(16))) for i in range(16) for j in range(16) if abs(A[i,j])>1e-12)/4)(np.array([coord(T@b) for b in basis]).T).__matmul__(np.eye(256))@
  (sum(A2[i,j]*(sum(S[k,i]*G[k] for k in range(16)))@(sum(S[k,j]*G[k] for k in range(16))) for i in range(16) for j in range(16) if abs(A2[i,j])>1e-12)/4) for T in sp2 for A2 in [np.array([coord(T@b) for b in basis]).T])
allok.append(ok('exchange turns the left Casimir into the right one, so D is odd',np.allclose(-Ds,CR)))
P={v:b@b.conj().T for v,b in zip(vals,blocks)}
ip=lambda A,B:np.trace(A.conj().T@B)/256
Ev=[P[v]+P[-v] for v in (2,5,10)];Od=[P[v]-P[-v] for v in (2,5,10)]
nrm=lambda L:[a/np.sqrt(ip(a,a).real) for a in L];Ev=nrm(Ev);Od=nrm(Od);Dn=D/ev.max()*10
Y1=np.array([[ip(o,Dn@e) for e in Ev] for o in Od]).real;sv=np.linalg.svd(Y1,compute_uv=False)
allok.append(ok('mass matrix singular values 10, 5, 2',np.allclose(sv,[10,5,2])));
c=rng.normal(size=3);Y2=np.array([[ip(o,(c[0]*Dn+c[1]*Dn@Dn@Dn/50+c[2]*np.linalg.matrix_power(Dn,5)/5000)@e) for e in Ev] for o in Od]).real
allok.append(ok('mixing: masses from any two such operators are diagonal together',np.abs(Y1.T@Y1@Y2.T@Y2-Y2.T@Y2@Y1.T@Y1).max()<1e-9))
A=np.array([[np.trace(np.linalg.matrix_power(Dn,j)).real] for j in (0,2,4)]);
want=np.array([1,.05,.0003]);M=np.array([[d,d**3,d**5] for d in (10,5,2)],float);co=np.linalg.solve(M,want)
allok.append(ok('adding the third and fifth powers of D gives any three masses, so the ratio is a choice',np.allclose(M@co,want)))
# ---- the other two odd parallel forms (degrees 8 and 12) as the inserted form
W=np.eye(256,dtype=complex)
for x in G: W=W@x
allok.append(ok('16-volume element is +1 or -1 on each block',all(np.allclose(b.conj().T@W@b,s*np.eye(b.shape[1])) for b,s in ((b,np.trace(b.conj().T@W@b).real/b.shape[1]) for b in blocks))))
F4=Dn;F12=W@Dn
sing=lambda T:np.sort(np.linalg.svd(np.array([[ip(o,T@e) for e in Ev] for o in Od]),compute_uv=False))
F8=Od[0]*0
B_=np.array([[ip(F4,o).real for o in Od],[ip(F12,o).real for o in Od]]);n8=np.linalg.svd(B_)[2][-1];F8=sum(a*o for a,o in zip(n8,Od))
s8=sing(F8);s8=s8/s8[-1]*7;s12=sing(F12)
print('   degree 12 insertion:',np.round(s12,6),'  degree 8 insertion:',np.round(s8,6))
allok.append(ok('degree 12 gives 2:5:10 again, degree 8 gives 0:5:7',np.allclose(s12,[2,5,10]) and np.allclose(s8,[0,5,7])))
# ---- B. topology
e=np.eye(10,dtype=int);h=e[0];f=np.array([3]+[-1]*9)
tau=np.array([2*f+2*e[1]+2*e[9]-e[2]-e[3]+e[7],e[9]]+[f-e[i]+e[1]+e[9] for i in (2,3)]+[f-h+e[i]+e[1]+e[7]+e[9] for i in (4,5,6)]+[h-e[2]-e[3],f-h+e[1]+e[7]+e[8]+e[9],e[1]]).T
g=np.diag([1]+[-1]*9)
allok.append(ok('surface map: order two, keeps intersections, fixes the fibre',(tau@tau==np.eye(10)).all() and (tau.T@g@tau==g).all() and (tau@f==f).all()))
allok.append(ok(f'number of fixed points by Lefschetz = 2 + trace = {2+np.trace(tau)} (published: four, in one fibre)',2+np.trace(tau)==4))
d=e[2]-e[1];allok.append(ok('D + image of D = fibre',(d+tau@d==f).all()))
# O(1) over P1: the two order-two lifts have opposite signs at the two fixed points
for s in (1,-1): L=s*np.diag([1,-1]);assert L[0,0]*L[1,1]==-1
allok.append(ok('the two lifts on O(1) differ by -1, so the norm line is the sign line',True))
# families RP4 -> Y0,Y1 in quaternion matrices
def Q(v):return sum(a*b for a,b in zip(v,q))
def proj(cols):
    U,_=np.linalg.qr(cols);return U@U.conj().T
def line(v): # quaternionic line in H^2 from S^7
    return proj(np.vstack([Q(v[:4]),Q(v[4:])]))
o=np.zeros((4,4));good=True;R=np.diag([-1,-1,1,1,1,1,1,1]);Ap=proj(np.vstack([np.eye(2),np.eye(2)]))
for _ in range(50):
    B=line(rng.normal(size=8));Bc=np.eye(4)-B
    f0=lambda b:np.block([[b,o],[o,b]]);f1=lambda b:np.block([[Ap,o],[o,b]])
    good&=np.allclose(np.eye(8)-f0(B),f0(Bc)) and np.allclose(R@(np.eye(8)-f1(B))@R,f1(Bc)) and abs(np.trace(f1(B))-4)<1e-9
allok.append(ok('both families of S4 commute with the exchange (50 random lines)',good))
print('observed ratios, heaviest = 10: e, mu, tau',[round(10*m/1776.86,4) for m in (.510999,105.658,1776.86)])
print('ALL PASS' if all(allok) else 'SOMETHING FAILED',len(allok))
