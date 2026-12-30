"""Module: scalar harmonics on the Cayley plane from the symmetric powers of the 26 of F4 (FP64). Fields are equivariant
component vectors, the covariant derivative is the action of the 16 tangent generators."""
import numpy as np, scipy.sparse as sps, scipy.linalg as sl, itertools, sys, csv
exec(open('cayley_curvature.py',encoding='utf8').read().split("# electric pairing")[0].replace('print(','(lambda *a,**k:None)('))
# --- 26 = 1+9+16 : tangent generators X_i
al=np.sqrt(3.);
def X26(be):
    out=[]
    for i in range(16):
        m=np.zeros((26,26)); m[10+i,0]=al; m[0,10+i]=-al
        for a in range(9):
            m[10:,1+a]+=be*G[a][:,i]; m[1+a,10:]-=be*G[a][:,i]
        out.append(m)
    return np.array(out)
def M26(k):
    a,b=pairs[k]; m=np.zeros((26,26)); m[1+a,1+b]=1; m[1+b,1+a]=-1; m[10:,10:]=0.5*J[k]; return m
Xs=X26(1.0); Ms=np.array([M26(k) for k in range(36)])
best=None
for sg in (1,-1):
    for s2 in (1,-1):
        Mt=Ms.copy(); Mt[:,1:10,1:10]*=s2
        lhs=Xs[0]@Xs[1]-Xs[1]@Xs[0]; rhs=sg*2*np.einsum('p,pab->ab',J[:,0,1],Mt)
        if np.allclose(lhs,rhs): best=(sg,s2)
print('algebra closes with signs',best); sg,s2=best; Ms[:,1:10,1:10]*=s2
ok=all(np.allclose(Xs[i]@Xs[j]-Xs[j]@Xs[i],sg*2*np.einsum('p,pab->ab',J[:,i,j],Ms)) for i in range(16) for j in range(i)); print(' [X_i,X_j] = 2 sum Gamma_ab M_ab for all pairs:',ok)
cas=-sum(x@x for x in Xs)-4*sum(m@m for m in Ms); print(' 4*Casimir on the 26 =',np.round(np.diag(cas)[[0,1,10]],8),' (paper: 48)')
# --- Sym^n(26) as polynomials
def symrep(n):
    mons=list(itertools.combinations_with_replacement(range(26),n)); idx={m:i for i,m in enumerate(mons)}
    from math import factorial,sqrt
    from collections import Counter
    # orthonormal monomials: norm^2 of x^m = prod m_i!
    nr=np.array([np.sqrt(np.prod([factorial(c) for c in Counter(m).values()])) for m in mons])
    ops=[]
    for x in Xs:
        rows=[];cols=[];vals=[]
        nz=[(int(i),int(j),x[i,j]) for i,j in zip(*np.nonzero(x))]
        byj={}
        for i,j,vv in nz: byj.setdefault(j,[]).append((i,vv))
        for c,m in enumerate(mons):
            for j,mult in Counter(m).items():
                l=list(m); l.remove(j)
                for i,vv in byj.get(j,()):
                    t=tuple(sorted(l+[i])); rr=idx[t]; rows.append(rr);cols.append(c);vals.append(vv*mult*nr[rr]/nr[c])
        ops.append(sps.csr_matrix((vals,(rows,cols)),shape=(len(mons),)*2))
    return mons,idx,nr,ops
def harmonic(n):
    mons,idx,nr,ops=symrep(n)
    lap=-sum(o@o for o in ops)
    # start: s^n, Krylov in H-invariants
    E=4*n*(n+11)
    v=np.zeros(len(mons)); v[idx[(0,)*n]]=1
    for k in range(n): v=lap@v-4*k*(k+11)*v
    v/=np.linalg.norm(v); print(' n=%d dim %d residual of eigenvector %.1e E=%d'%(n,len(mons),np.linalg.norm(lap@v-E*v),E))
    return ops,v,E
ip=lambda A,B: float(np.tensordot(A,B,axes=A.ndim))
def nab(ops,f): # derivative index first
    sh=f.shape; ff=f.reshape(-1,sh[-1]); return np.array([ (o@ff.T).T.reshape(sh) for o in ops])
