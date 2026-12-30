"""Multiplicities of homogeneous bundles on F4/Spin(9), exact. Module of the one-loop programs, also Table 19.
m_E(w) = sum over the F4 Weyl group of sign * Q_E(s(w+G)-G), Q_E = character of E divided by prod(1-e^-beta) over
the eight roots of F4 outside Spin(9)."""
import itertools, numpy as np
from fractions import Fraction as F
G=(11,5,3,1); H=(7,5,3,1); BETA=[(1,)+s for s in itertools.product((-1,1),repeat=3)]
N0,OFF=30,30            # first coordinate from -8..; stored index n = v1+8
SH=(N0+9,2*OFF+1,2*OFF+1,2*OFF+1)
def shift_add(dst,src,d):
    s=[];r=[]
    for k,x in enumerate(d):
        n=dst.shape[k]; s.append(slice(max(0,x),n+min(0,x))); r.append(slice(max(0,-x),n+min(0,-x)))
    dst[tuple(s)]+=src[tuple(r)]
def series(ch):
    A=np.zeros(SH,dtype=np.int64)
    for w,m in ch.items(): A[w[0]+8,w[1]+OFF,w[2]+OFF,w[3]+OFF]+=m
    for b in BETA:                       # divide by (1-e^-beta) with weights counted downwards: use +beta after reflection
        for n in range(1,SH[0]):
            s=[slice(max(0,x),SH[k+1]+min(0,x)) for k,x in enumerate(b[1:])]; r=[slice(max(0,-x),SH[k+1]+min(0,-x)) for k,x in enumerate(b[1:])]
            A[n][tuple(s)]+=A[n-1][tuple(r)]
    return A
def tensor(a,b):
    o={}
    for x,m in a.items():
        for y,n in b.items():
            k=tuple(p+q for p,q in zip(x,y)); o[k]=o.get(k,0)+m*n
    return o
S2={(0,0,0,0):1}
for b in BETA: S2=tensor(S2,{b:1,tuple(-x for x in b):1})
S={tuple(x//2 for x in k):v for k,v in S2.items()}
spin={k:1 for k in itertools.product((-1,1),repeat=4)}
vec={tuple(2*s*(i==j) for i in range(4)):1 for j in range(4) for s in (-1,1)}; vec[(0,0,0,0)]=1
def add(a,b,s=1):
    o=dict(a)
    for k,v in b.items(): o[k]=o.get(k,0)+s*v
    return {k:v for k,v in o.items() if v}
CH={'1':{(0,0,0,0):1},'9':vec,'16':spin,'128':add(tensor(spin,vec),spin,-1),'SS':tensor(S,S),'S16':tensor(S,spin)}
RANK={k:sum(v.values()) for k,v in CH.items()}
# Weyl group of F4, doubled matrices
def refl(a):
    q=sum(x*x for x in a); return np.array([[F(int(i==j))-F(2*a[i]*a[j],q) for j in range(4)] for i in range(4)])
gens=[refl(a) for a in ((1,-1,-1,-1),(0,0,0,2),(0,0,2,-2),(0,2,-2,0))]
ident=np.array([[F(int(i==j)) for j in range(4)] for i in range(4)]); seen={tuple(ident.ravel()):1}; fr=[ident]
while fr:
    nx=[]
    for m in fr:
        for g in gens:
            q=g.dot(m); k=tuple(q.ravel())
            if k not in seen: seen[k]=-seen[tuple(m.ravel())]; nx.append(q)
    fr=nx
assert len(seen)==1152
W2=np.array([[int(2*x) for x in k] for k in seen]).reshape(-1,4,4); SG=np.array(list(seen.values()))
QS={k:series(v) for k,v in CH.items()}
def mult(w,name):
    v=(W2@(np.array(w)+np.array(G)))//2-np.array(G); n=v[:,0]+8
    ok=(n>=0); assert n.max()<SH[0]
    v,s,n=v[ok],SG[ok],n[ok]; inside=(np.abs(v[:,1:]).max(axis=1)<=OFF)
    return int((s[inside]*QS[name][n[inside],v[inside,1]+OFF,v[inside,2]+OFF,v[inside,3]+OFF]).sum())
def dot(a,b): return sum(x*y for x,y in zip(a,b))
PK=[tuple(2*(i==j) for i in range(4)) for j in range(4)]+[tuple(2*((i==j)+s*(i==k)) for i in range(4)) for j,k in itertools.combinations(range(4),2) for s in (-1,1)]
POS=PK+BETA
DEN=1
for a in POS: DEN*=dot(G,a)
def dimF4(w):
    n=1
    for a in POS: n*=dot([x+y for x,y in zip(w,G)],a)
    assert n%DEN==0; return n//DEN
def dim7(z): return F(z[0]*z[1]*z[2]*(z[0]**2-z[1]**2)*(z[0]**2-z[2]**2)*(z[1]**2-z[2]**2),15*(25-9)*(25-1)*(9-1))
def towers(name,wmax=20):
    out=[]; tot=0; top=max(k[0] for k in CH[name])
    for tail in itertools.product(range(top+3),repeat=3):
        if not(tail[0]>=tail[1]>=tail[2] and len({x%2 for x in tail})==1): continue
        a=sum(tail); ws=range(a,wmax+1,2); ms=[mult((x,)+tail,name) for x in ws]
        if not ms or not any(ms): continue
        assert ms==sorted(ms) and ms[-1]==ms[-2],(name,tail,ms)
        out.append((a,tail,ms)); tot+=ms[-1]*dim7(tuple(x+y for x,y in zip(tail,(5,3,1))))
    return out,tot
def poly(tail):     # dimension = sum c_j t^j, j odd, exact ; returned list index k -> j=2k+1
    z=tuple(x+y for x,y in zip(tail,(5,3,1)))
    p=[F(1)]        # polynomial in t^2, times t
    def mul(p,c0,c1):
        q=[F(0)]*(len(p)+1)
        for i,x in enumerate(p): q[i]+=x*c0; q[i+1]+=x*c1
        return q
    k=F(1)
    # roots: 2e1 ->2t ; 2ej ; e1+-ej -> 4(t^2-zj^2)... ; ej+-ek ; (1,+-,+-,+-): product over 8 = prod over 4 pairs (t^2-(..)^2)
    const=F(2)*2*z[0]*2*z[1]*2*z[2]
    for x in z: p=mul(p,F(-4*x*x),F(4))
    for i,j in ((0,1),(0,2),(1,2)): const*=4*(z[i]**2-z[j]**2)
    for s1,s2 in itertools.product((1,-1),repeat=2): p=mul(p,F(-(z[0]+s1*z[1]+s2*z[2])**2),F(1))
    return [x*const/DEN for x in p]
if __name__=='__main__':
    for w,d in (((2,0,0,0),26),((2,2,0,0),52),((3,1,1,1),273),((4,0,0,0),324),((4,2,0,0),1053),((4,2,2,0),1274),((5,1,1,1),4096),((5,3,1,1),19278),((6,2,2,2),19448)):
        E=sum((x+y)**2 for x,y in zip(w,G))-156; t=w[0]+11
        print(w,'dim',dimF4(w),'E',E,'poly ok',sum(c*F(t)**(2*k+1) for k,c in enumerate(poly(w[1:])))==dimF4(w),'m(1,9,16,128)=',[mult(w,x) for x in ('1','9','16','128')])
    for k in CH:
        tw,tot=towers(k); print(k,'rank',RANK[k],'towers',len(tw),'sum of leading ratios',tot, 'largest start',max(a+2*next(i for i,x in enumerate(ms) if x==ms[-1]) for a,_,ms in tw))
        if k in('1','9','16','128'): print('   ',[(a,tail,ms[:4]) for a,tail,ms in tw])
    lev={}
    for nm,rep,sh in (('SS',16,0),('S16',256,36)):
        L={}
        for a,tail,ms in towers(nm)[0]:
            for i,m in enumerate(ms[:-1]):
                w=(a+2*i,)+tail; E=sum((x+y)**2 for x,y in zip(w,G))-156
                if m: L[E+sh]=L.get(E+sh,0)+rep*m*dimF4(w)
        print(nm,'lowest levels',sorted(L.items())[:6])
    print('m_S16 of the trivial representation:',mult((0,0,0,0),'S16'),' total ranks',16*RANK['SS'],256*RANK['S16'])
    print('shifts 156-|mu+H|^2: 44,84,128,16 ->',[156-sum((x+y)**2 for x,y in zip(m,H)) for m in ((4,0,0,0),(2,2,2,0),(3,1,1,1),(1,1,1,1))])
