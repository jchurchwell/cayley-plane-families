"""Table 3: the numbers of zero modes of both chiralities for s = 1 to 5 from representation theory. Exact integers.
X = F4/Spin(9), the twist is a homogeneous bundle with the canonical connection. On a symmetric space D^2 on
V_lam x Hom_K(V_lam, S x E_mu) is |lam+rhoG|^2-|mu+rhoK|^2. Weights are stored doubled."""
import csv, sys
from itertools import product
from collections import defaultdict
from fractions import Fraction as F
rG=(11,5,3,1); rK=(7,5,3,1)           # doubled
def dot(a,b): return sum(p*q for p,q in zip(a,b))
# positive roots (undoubled coordinates times 2 -> store doubled)
E=lambda i:tuple(2 if k==i else 0 for k in range(4))
posK=[E(i) for i in range(4)]+[tuple(2 if k==i else (s*2 if k==l else 0) for k in range(4)) for i in range(4) for l in range(i+1,4) for s in (1,-1)]
posN=[(1,)+s for s in product((1,-1),repeat=3)]
posG=posK+posN
assert tuple(sum(r[k] for r in posG)//2 for k in range(4))==rG and tuple(sum(r[k] for r in posK)//2 for k in range(4))==rK
def dimK(m): # m doubled highest weight
    n=d=1
    for r in posK: n*=dot([a+b for a,b in zip(m,rK)],r); d*=dot(rK,r)
    assert n%d==0; return n//d
def dimG(m):
    n=d=1
    for r in posG: n*=dot([a+b for a,b in zip(m,rG)],r); d*=dot(rG,r)
    assert n%d==0; return n//d
def refl(v,r):
    c=F(2*dot(v,r),dot(r,r)); w=tuple(a-c*b for a,b in zip(v,r)); assert all(x.denominator==1 for x in w); return tuple(int(x) for x in w)
def toK(v): # B4 chamber: sort abs, sign ; 0 if singular
    s=1; a=[abs(x) for x in v]
    for x in v:
        if x<0: s=-s
    if 0 in a or len(set(a))<4: return 0,None
    p=sorted(range(4),key=lambda i:-a[i])
    inv=sum(1 for i in range(4) for j in range(i+1,4) if p[i]>p[j]);
    return s*(-1)**inv,tuple(a[i] for i in p)
simpG=[(0,2,-2,0),(0,0,2,-2),(0,0,0,2),(1,-1,-1,-1)]
def toG(v):
    s=1; v=tuple(v)
    while True:
        for r in simpG:
            d=dot(v,r)
            if d==0: return 0,None
            if d<0: v=refl(v,r); s=-s; break
        else: return s,v
# spinor of Spin(16) restricted: weights = sum over 8 noncompact positive roots of +-beta/2 (quarter units!)
S=defaultdict(int); Sp=defaultdict(int); Sm=defaultdict(int)
for sg in product((1,-1),repeat=8):
    w=tuple(sum(s*r[k] for s,r in zip(sg,posN)) for k in range(4)); assert all(x%2==0 for x in w); w=tuple(x//2 for x in w)
    (Sp if sum(x<0 for x in sg)%2==0 else Sm)[w]+=1
def decompose(ch):
    out=defaultdict(int)
    for w,m in ch.items():
        s,v=toK([a+b for a,b in zip(w,rK)])
        if s: out[tuple(a-b for a,b in zip(v,rK))]+=s*m
    return {k:v for k,v in out.items() if v}
dp,dm=decompose(Sp),decompose(Sm)
half=lambda m:"("+",".join(str(F(x,2)) for x in m)+")"
print("S+ :",[(half(k),dimK(k),v) for k,v in dp.items()]); print("S- :",[(half(k),dimK(k),v) for k,v in dm.items()])
def tensor(R,ch): # Brauer-Klimyk
    out=defaultdict(int)
    for mu,m in R.items():
        for w,c in ch.items():
            s,v=toK([a+b+c_ for a,b,c_ in zip(mu,w,rK)])
            if s: out[tuple(a-b for a,b in zip(v,rK))]+=s*m*c
    assert all(v>=0 for v in out.values()); return {k:v for k,v in out.items() if v}
def kern(mu):
    s,v=toG([a+b for a,b in zip(mu,rK)])
    if not s: return 0,None,0
    lam=tuple(a-b for a,b in zip(v,rG)); return s,lam,dimG(lam)
# twist R = Sigma^{(s-1)} split by product of the gradings of the twisting factors
even={(0,0,0,0):1}; odd={}
rows=[]; detail=[]
paper={1:((0,0),(0,0)),2:((2,1),(3,0)),3:((1385,617),(1001,1001)),4:((980786,587570),(784178,784178))}
kernels=set()
for s in range(1,6):
    pos=neg=pp=pm=0
    for grade,R in ((1,even),(-1,odd)):
        for mu,m in R.items():
            sg,lam,d=kern(mu)
            if sg==0: continue
            kernels.add((mu,lam))
            if sg>0: pos+=m*d
            else: neg+=m*d
            if sg*grade>0: pp+=m*d
            else: pm+=m*d
            detail.append((s,half(mu),dimK(mu),"+" if grade>0 else "-",m,half(lam),d,"+" if sg>0 else "-",m*d))
    tot=sum(m*dimK(k) for R in (even,odd) for k,m in R.items())
    print(f"s={s}: twist dim {tot}=256^{s-1}? {tot==256**(s-1)}; first grading {pos}/{neg} index {pos-neg}; product grading {pp}/{pm} index {pp-pm}; paper {paper.get(s)}")
    rows.append((s,tot,pos,neg,pos-neg,pp,pm,pp-pm,pos+neg))
    if s<5:
        e2=defaultdict(int); o2=defaultdict(int)
        for a,b,o in ((even,Sp,e2),(even,Sm,o2),(odd,Sm,e2),(odd,Sp,o2)):
            for k,v in tensor(a,b).items(): o[k]+=v
        even,odd=dict(e2),dict(o2)
with open("data/table3_zero_modes.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["s","twist_rank","first_grading_positive","first_grading_negative","first_grading_index","product_grading_positive","product_grading_negative","product_grading_index","all_zero_modes"]); w.writerows(rows)
with open("data/table3_s3_blocks.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["spin9_highest_weight","spin9_dimension","twist_grade","multiplicity","F4_highest_weight","F4_dimension","chirality_first_factor","zero_modes"]);
    for r in detail:
        if r[0]==3: w.writerow(r[1:]); print("   s=3",r[1:])
# ---- multiplicity-one check of the kernel for the twists that occur at s=2,3 ----
# restrict V_lam of F4 to a weight multiset by Freudenthal, then count Hom_K(V_lam, S x E_mu)
def weightsG(lam):
    lam=tuple(lam); n2=lambda v:dot([a+b for a,b in zip(v,rG)],[a+b for a,b in zip(v,rG)])
    mult={lam:1}; top=n2(lam); level=[lam]; seen={lam}
    # candidate weights: all below lam within norm; go level by level by simple roots
    while level:
        nxt=set()
        for v in level:
            for r in simpG:
                w=tuple(a-b for a,b in zip(v,r))
                if w not in seen: nxt.add(w)
        cur=[]
        for w in nxt:
            den=top-n2(w)
            if den<=0: continue
            sm=0
            for r in posG:
                k=1
                while True:
                    z=tuple(a+k*b for a,b in zip(w,r))
                    if dot(z,z)>dot(lam,lam): break
                    if z in mult: sm+=mult[z]*dot(z,r)
                    k+=1
            if sm:
                assert 2*sm%den==0; mult[w]=2*sm//den; cur.append(w)
            seen.add(w)
        level=cur
    return mult
allok=True; cache={}
for mu,lam in sorted(kernels):
    if dimG(lam)>4100: continue
    if lam not in cache:
        ch=weightsG(lam); assert sum(ch.values())==dimG(lam),(lam,sum(ch.values()),dimG(lam)); cache[lam]=decompose(ch)
    # Hom_K(V, S x E_mu) = sum mult of nu in V times mult of nu in S x E_mu
    full=defaultdict(int); plus=tensor({mu:1},Sp); minus=tensor({mu:1},Sm)
    a=sum(m*plus.get(nu,0) for nu,m in cache[lam].items()); b=sum(m*minus.get(nu,0) for nu,m in cache[lam].items())
    if a+b!=1: allok=False; print("multiplicity",half(mu),half(lam),a,b)
print("kernel multiplicity is one for",sum(dimG(l)<=4100 for _,l in kernels),"of",len(kernels),"twists tested:",allok)
