"""Appendix D: the lowest levels of the nine extra directions with explicit F4 matrices (26, its square and its exterior
square: 1+26+324 and 52+273), the operator T and the alternation factors (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, itertools
from gauge_hessian import *
al,be=np.sqrt(3.),1.
def rep26():
    ea=[]
    for a in range(16):
        m=np.zeros((26,26)); m[10+a,0]+=al; m[0,10+a]-=al
        for i in range(9):
            v=P[i][:,a]; m[10:,1+i]+=be*v; m[1+i,10:]-=be*v
        ea.append(m)
    Ls=[]
    for n in range(36):
        m=np.zeros((26,26)); m[1:10,1:10]=V[n]; m[10:,10:]=S[n]; Ls.append(m)
    return ea,Ls
best=None
for sb in (1,-1):
    for kk in (kappa,-kappa):
        be=sb*1.; ea,Ls=rep26()
        d=max(np.abs(ea[a]@ea[b]-ea[b]@ea[a]-kk*sum(PP[n][a,b]*Ls[n] for n in range(36))).max() for a,b in ((0,1),(0,9),(3,12),(5,6)))
        print('beta sign',sb,'kappa',kk,'closure defect',d)
        if d<1e-9: best=(sb,kk)
be=best[0]*1.; ea,Ls=rep26(); assert best[1]==kappa
cas=-sum(m@m for m in ea); print('Casimir part on 1, 9, 16:',cas[0,0],cas[1,1],cas[10,10],' (E-C_d: 48-0, 48-32, 48-36)')
def square(sign):
    idx=[(p,q) for p in range(26) for q in range(p if sign>0 else p+1,26)]
    B=np.zeros((676,len(idx)))
    for n,(p,q) in enumerate(idx):
        if p==q: B[p*26+q,n]=1
        else: B[p*26+q,n]=2**-.5; B[q*26+p,n]=sign*2**-.5
    I=np.eye(26); return B,[B.T@(np.kron(m,I)+np.kron(I,m))@B for m in ea]
def maps(B):
    N=B.shape[1]; w=B.reshape(26,26,N)
    A1=w[1:10,10:,:].transpose(1,0,2)                       # [a,i,N]
    c=sum(np.einsum('ab,bn->an',P[i],A1[:,i,:]) for i in range(9)); A2=np.stack([P[i]@c for i in range(9)],1)
    A3=np.stack([P[i]@w[0,10:,:] for i in range(9)],1)
    return [A.reshape(144,N) for A in (A1,A2,A3)]
def hess_exp(A,rho,Q,N):
    g=np.array([-(A@rho[a]) for a in range(16)]).reshape(16,16,9,-1); y=(g-g.transpose(1,0,2,3))[I0,I1].reshape(1080,-1)
    z=(Q@y).reshape(120,9,-1); Z=np.zeros((16,16,9,z.shape[-1])); Z[I0,I1]=z; Z[I1,I0]=-z
    out=np.zeros((16,9,z.shape[-1]))
    for a in range(16): out+=np.einsum('bin,nm->bim',Z[a],rho[a])     # -(nabla_a Z)_a = +Z rho
    return out.reshape(144,-1)+N@A
for nm,sg in (('26^26=52+273',-1),('S2 26=1+26+324',1)):
    B,rho=square(sg); As=maps(B); M=np.array([A.ravel() for A in As]);
    for r in (0.,2/15,0.9):
        a=1-r; b=r/1232; Kin=a*np.eye(144)+b*K4
        h=np.array([[ (x*hess_exp(y,rho,a*QY2+b*QY4,a*N2+b*N4)).sum() for y in As] for x in As]); k=np.array([[(x*(Kin@y)).sum() for y in As] for x in As])
        ev=np.sort(np.linalg.eigvals(np.linalg.solve(k,h)).real)
        u=a+448*b; v=a+196*b
        x72=(a*40+64*b*(19*72-444)/3)/u; iso=(a+350*b)*(128/(3*u)+64/(3*v)); A104=table20(15.,a,b)['A'][0]
        print(nm,'r=%.4f'%r,'eigenvalues',ev,' paper:',(x72,iso) if sg<0 else (A104,),' and gauge zeros')
# ---- T matrix: J from Omega = tr(F0^4)/23040
from itertools import combinations
i4={p:n for n,p in enumerate(four)}; G=G0
tr=np.einsum('nij,mji->nm',G,G)
def perm_sign(seq):
    s=1; seq=list(seq)
    for i in range(len(seq)):
        for j in range(i+1,len(seq)):
            if seq[i]>seq[j]: s=-s
    return s
splits=[(c,tuple(x for x in range(8) if x not in c)) for c in combinations(range(8),4)]; ss=[perm_sign(c+d) for c,d in splits]
Om={}
for I in combinations(range(16),8):
    v=sum(sg*tr[i4[tuple(I[x] for x in c)],i4[tuple(I[x] for x in d)]] for (c,d),sg in zip(splits,ss))
    if abs(v)>1e-9: Om[I]=v/23040
print('Omega: nonzero components',len(Om),' values',sorted(set(np.round(list(Om.values()),6))))
J=np.zeros((1820,1820)); full=set(range(16))
for I,v in Om.items():
    rest=sorted(full-set(I))
    for c,d in splits:
        be4=tuple(rest[x] for x in c); al4=tuple(rest[x] for x in d)
        J[i4[be4],i4[al4]]+=perm_sign(be4+I+al4)*v
ev,ct=np.unique(np.round(np.linalg.eigvalsh(J),6),return_counts=True); print('J eigenvalues',dict(zip(ev.tolist(),ct.tolist())))
gg=G0.reshape(1820,81); print('J G0 = 30 G0:',np.abs(J@gg-30*gg).max())
JZ=np.einsum('mn,nis->mis',J,Z2.reshape(1820,9,1080)).reshape(-1,1080); T=Z2.T@Z2-Z2.T@JZ/30; T=(T+T.T)/2
ev,ct=np.unique(np.round(np.linalg.eigvalsh(T),6),return_counts=True); print('T eigenvalues',dict(zip(ev.tolist(),ct.tolist())),' paper: 0(9) 352(36) 416(84) 448(126) 128(231+594)')
# same integrated Hessian: compare with T form through Iwasawa at t=17
print('D*TD equals direct quartic static form:',np.abs(hess(6.,T,0*N4)-hess(6.,QY4,N4)).max())
print('D*D+.. quadratic: gauge direction null', np.abs(np.linalg.eigvals(hess(6.,QY2,N2))).min())
# alternation factors: projectors onto c in Lambda2 x 9 are the T eigenspaces, 231 and 594 separated with the Spin(9) Casimir
w,U=np.linalg.eigh(T)
C2=np.zeros((1080,1080))
D2=[]
lam=lambda M: None
for n in range(36):
    s=S[n]; m=np.zeros((120,120))
    X=np.einsum('ac,bd->abcd',s,np.eye(16))+np.einsum('ac,bd->abcd',np.eye(16),s)
    m=X[I0,I1][:,I0,I1]-X[I0,I1][:,I1,I0]
    g=np.kron(m,np.eye(9))+np.kron(np.eye(120),V[n]); C2-=g@g
C2*=4 ; ev,ct=np.unique(np.round(np.linalg.eigvalsh(C2),5),return_counts=True); print('4 C_Spin(9) on Lambda2 x 9',dict(zip(ev.tolist(),ct.tolist())))
P16=sum(np.kron(P[i],np.eye(9)[:,[i]]) for i in range(9))  # 144x16
p16=P16@P16.T/9; p128=np.eye(144)-p16
al=np.zeros((1080,16*144))
for a in range(16):
    for b in range(16):
        if a==b: continue
        n=i2[(min(a,b),max(a,b))]; sg=1 if a<b else -1
        for i in range(9): al[n*9+i,a*144+b*9+i]=sg
for d,nm in ((p16,'16'),(p128,'128')):
    am=al@np.kron(np.eye(16),d); q=am@am.T
    res={}
    ww=w+C2.diagonal()*0
    W,UU=np.linalg.eigh(T+C2*1e-3)
    key=np.round(W,3)
    for kx in np.unique(key):
        s=UU[:,key==kx]; m=s.T@q@s; res[s.shape[1]]=(round(float(np.trace(m)/s.shape[1]),6),round(float(np.abs(m-np.trace(m)/s.shape[1]*np.eye(len(m))).max()),9))
    print('squared alternation on input',nm,{k:res[k] for k in (9,36,84,126,231,594)})
print('paper on 128: 2/9 4/9 4/3 10/9 2 2 =',[round(x,6) for x in (2/9,4/9,4/3,10/9,2,2)])
