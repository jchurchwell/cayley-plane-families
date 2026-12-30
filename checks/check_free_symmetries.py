"""Section 29: which isometries of the two spaces move every point.
python -B check_free_symmetries.py   FP64 matrices (numpy). A quaternionic plane is a complex rank-4 projector P on C^8 that commutes with the quaternionic structure."""
import numpy as np
rng=np.random.default_rng(5); res=[]
def ok(n,c): res.append(bool(c)); print(('ok   ' if c else 'FAIL ')+n)
J=np.kron(np.eye(4),np.array([[0,-1],[1,0]]))
qh=lambda M:(M+J@M.conj()@J.T)/2
def herm():
    a=rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)); return qh(a+a.conj().T)
def plane(A):
    w,v=np.linalg.eigh(A); return v[:,4:]@v[:,4:].conj().T
def smallest(h,exch,starts=12,steps=400):
    """Smallest distance |g(P) - P|^2 between a plane and its image, by an ascent P -> top plane of the gradient of the overlap."""
    best=99
    for _ in range(starts):
        P=plane(herm())
        for _ in range(steps):
            g=h@P@h.conj().T; g=g+h.conj().T@P@h
            if exch: g=-g
            N=plane(qh(g)+9*P)      # the shift makes the step monotone
            if np.linalg.norm(N-P)<1e-13: break
            P=N
        im=h@P@h.conj().T; im=np.eye(8)-im if exch else im
        best=min(best,np.linalg.norm(im-P)**2)
    return best
d=lambda *s:np.kron(np.diag(np.array(s,complex)),np.eye(2))
w=np.exp(2j*np.pi/3); turn=lambda *k:np.diag(np.array([x for q in k for x in(w**q,w**(-q))]))
i4=np.kron(np.eye(4),np.diag([1j,-1j]))
print('smallest squared distance a plane is moved (0: some plane stays)')
for name,h,e,free in(('exchange',d(1,1,1,1),1,True),('exchange with one axis reversed',d(1,1,1,-1),1,True),('exchange with two axes reversed',d(1,1,-1,-1),1,False),('exchange with i',i4,1,False),
                     ('third turn (1,0,0,0)',turn(1,0,0,0),0,False),('third turn (1,1,0,0)',turn(1,1,0,0),0,False),('third turn (1,1,1,0)',turn(1,1,1,0),0,False),('third turn (1,1,1,1)',turn(1,1,1,1),0,False),('cyclic change of three axes',np.kron(np.eye(4)[[1,2,0,3]],np.eye(2)),0,False)):
    assert np.allclose(J@h.conj()@J.T,h); s=smallest(h,e); ok(f'{name}: {s:.6f}',(s>1e-3)==free)
# exact lower bound for the second exchange: the 3-space kept by h meets every plane in a line v, and hv = v lies in L, not in its complement
print('PASS' if all(res) else 'FAIL'); raise SystemExit(not all(res))
