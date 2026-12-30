"""Appendix F.2: both sides of (F.2) on explicit integer spinors, exactly, by averaging over the slots themselves.
This does not use the counting formula (F.4)."""
import numpy as np, itertools, sys
from fractions import Fraction as Fr
from clifford16 import *
print('Clifford residuals and chirality:',test())
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 1)
T=[((0,0),{'A':1,'B':-2},24481244942),((0,1),{'A':1,'B':-2},48246202134),((0,1),{'A':1,'D':-2},26727875190),((0,1),{'A':1,'H':-1},4501713924),((0,1),{'B':2,'D':-1},21987915984),((0,2),{'A':2,'D':-1},179091630585),((0,3),{'A':2,'H':-1},40214401290),((1,1),{'H':1},67334409000),((1,2),{'D':1},38769944369310),((1,3),{'H':1},255727489500),((0,0),{'D':1,'Z':-36},23190949456),((0,0),{'D':2,'A':1,'Z':-72},1429646194),((0,0),{'D':2,'B':1,'Z':-72},266452888),((0,0),{'J':1,'D':2,'Z':-79},382039200)]
DEN=1148739092424
g={'A':(0,4),'B':(0,8),'D':(2,2),'H':(2,6),'J':(4,0),'Z':(0,0)}
def matchings(n,s):
    out=[]
    def rec(start,used,cur):
        if len(cur)==s: out.append(tuple(cur)); return
        for i in range(start,n):
            if i in used: continue
            for j in range(i+1,n):
                if j in used: continue
                rec(i+1,used|{i,j},cur+[(i,j)])
    rec(0,frozenset(),[]); return out
for sign,sub in (('+',plus),('-',minus)):
    pos=-np.ones(256,dtype=np.int64); pos[sub]=np.arange(128)
    csub={}
    def cI(I):
        if I not in csub:
            M=np.eye(256)[:,sub]
            for i in reversed(I): M=c[i]@M
            pp=np.argmax(np.abs(M),axis=0); csub[I]=(pos[pp],M[pp,np.arange(128)].astype(np.int64))
        return csub[I]
    pJ={}
    def PJ(J):
        if J not in pJ:
            M=np.eye(16)
            for j in J: M=M@P[j]
            pJ[J]=sp(M)
        return pJ[J]
    psi=np.zeros((128,16),dtype=np.int64)
    idx=rng.choice(2048,size=60,replace=False); psi.ravel()[idx]=rng.choice([-2,-1,1,2],size=60)
    z=int((psi**2).sum())
    Vec={}
    for nm,(a,b) in g.items():
        Is=list(itertools.combinations(range(16),a)); Js=list(itertools.combinations(range(9),b))
        arr=np.zeros((len(Is),len(Js),2048),dtype=np.int32);
        for ii,I in enumerate(Is):
            p1,s1=cI(I); t=np.empty_like(psi); t[p1]=psi*s1[:,None]
            for jj,J in enumerate(Js):
                p2,s2=PJ(J); v=np.empty_like(psi); v[:,p2]=t*s2[None,:]
                m=int((v*psi).sum()); arr[ii,jj]=(m*v).ravel()
        Vec[nm]=(Is,Js,arr)
        if nm=='D':
            A22=0
            # expectation^2 summed: <psi, m O psi> = m^2
            A22=int((arr.astype(np.int64)@psi.ravel()).sum())
    lhs=36*z**3-z*A22
    rhs=Fr(0);
    for l,((r,s),vec,nl) in enumerate(T,1):
        mt=matchings(16,r); mg=matchings(9,s); tot=0
        hs={nm:np.array([[np.prod([ (q[0] in J)*1-(q[1] in J)*1 for q in m]) if m else 1 for J in Vec[nm][1]] for m in mg],dtype=np.float64) for nm in vec}
        for m in mt:
            acc=0
            for nm,cf in vec.items():
                Is,Js,arr=Vec[nm]
                hi=np.array([np.prod([(q[0] in I)*1-(q[1] in I)*1 for q in m]) if m else 1 for I in Is],dtype=np.float64)
                tI=np.tensordot(hi,arr.astype(np.float64) if arr.shape[0]*arr.shape[1]<2000 else arr[hi!=0].astype(np.float64),axes=(0,0)) if arr.shape[0]*arr.shape[1]<2000 else np.tensordot(hi[hi!=0],arr[hi!=0],axes=(0,0))
                acc=acc+cf*(hs[nm]@tI)            # integers held exactly in FP64 (< 2^53)
            A=np.rint(acc).astype(np.int64); assert np.abs(acc).max()<2**31
            tot+=sum(int(x) for x in (A*A).sum(axis=1)) if np.abs(A).max()<2**26 else sum(int(x)**2 for x in A.ravel())
        Q=Fr(tot,len(mt)*len(mg)); rhs+=Fr(nl,DEN)*Q
    print('chirality',sign,' |psi|^2=',z,' A22=',A22,' 36z^3-zA22 =',lhs,' certificate side =',rhs,' equal:',rhs==lhs,flush=True)
