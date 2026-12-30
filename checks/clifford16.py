"""Module: explicit Clifford matrices as signed permutations, built from the octonions.
c_i^2=-1 (16 of them, 256x256 real), P_a^2=+1 (9 of them, 16x16 real)."""
import numpy as np
def octL():
    # Cayley-Dickson product on R^8, left multiplications by the unit basis
    def conj(x):
        if len(x)==1: return x.copy()
        n=len(x)//2; return np.concatenate([conj(x[:n]),-x[n:]])
    def mul(x,y):
        if len(x)==1: return x*y
        n=len(x)//2; a,b,c,d=x[:n],x[n:],y[:n],y[n:]
        return np.concatenate([mul(a,c)-mul(conj(d),b),mul(d,a)+mul(b,conj(c))])
    I=np.eye(8); return [np.array([mul(I[i],I[j]) for j in range(8)]).T for i in range(8)]
L=octL(); Z=np.zeros((8,8)); I8=np.eye(8)
E=[np.block([[Z,-l.T],[l,Z]]) for l in L]              # e_i^2=-1
P=[np.block([[Z,l.T],[l,Z]]) for l in L]+[np.block([[I8,Z],[Z,-I8]])]
om=np.eye(16)
for e in E: om=om@e
I16=np.eye(16)
c=[np.kron(e,I16) for e in E]+[np.kron(om,e) for e in E]
vol=np.eye(256)
for x in c: vol=vol@x
def test():
    e1=max(np.abs(c[i]@c[j]+c[j]@c[i]+2*(i==j)*np.eye(256)).max() for i in range(16) for j in range(i,16))
    e2=max(np.abs(P[i]@P[j]+P[j]@P[i]-2*(i==j)*np.eye(16)).max() for i in range(9) for j in range(i,9))
    return e1,e2,np.abs(vol-np.diag(np.diag(vol))).max(),np.trace(vol)
plus=np.where(np.diag(vol)>0)[0]; minus=np.where(np.diag(vol)<0)[0]
def sp(M):  # signed permutation: M[p[k],k]=s[k]
    p=np.argmax(np.abs(M),axis=0); return p.astype(np.int64),M[p,np.arange(M.shape[1])].astype(np.int64)
