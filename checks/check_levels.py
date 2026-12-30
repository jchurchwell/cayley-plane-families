"""Appendix I: branching from F4 to Spin(9) and the numbers of modes at each level up to E=240. Exact integers."""
from fractions import Fraction as Fr
from functools import lru_cache
import itertools, csv
H=Fr(1,2)
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def add(a,b,k=1): return tuple(x+k*y for x,y in zip(a,b))
e=[tuple(Fr(int(i==j)) for j in range(4)) for i in range(4)]
B4p=[e[i] for i in range(4)]+[add(e[i],e[j],s) for i in range(4) for j in range(i+1,4) for s in (1,-1)]
F4p=B4p+[(H,)+tuple(H*s for s in q) for q in itertools.product((1,-1),repeat=3)]
rF=tuple(sum(v[i] for v in F4p)/2 for i in range(4)); rB=tuple(sum(v[i] for v in B4p)/2 for i in range(4))
simple=[(0,1,-1,0),(0,0,1,-1),(0,0,0,1),(H,-H,-H,-H)]; simple=[tuple(Fr(x) for x in s) for s in simple]
def dimW(l,pos,rho):
    n=Fr(1)
    for a in pos: n*=dot(add(l,rho),a)/dot(rho,a)
    return int(n)
cas=lambda l,rho: dot(l,add(l,rho,2))
fund=[(1,1,0,0),(2,1,1,0),(Fr(3,2),H,H,H),(1,0,0,0)]; fund=[tuple(Fr(x) for x in f) for f in fund]
def dom(w):
    w=tuple(w); ch=True
    while ch:
        ch=False
        for s in simple:
            k=2*dot(w,s)/dot(s,s)
            if k<0: w=add(w,s,-k); ch=True
    return w
def weights(lam):
    # Freudenthal on dominant weights
    @lru_cache(None)
    def m(w):
        if w==lam: return 1
        d=add(lam,w,-1)
        den=dot(add(lam,rF),add(lam,rF))-dot(add(w,rF),add(w,rF))
        if den<=0: return 0
        s=0
        for a in F4p:
            k=1
            while True:
                v=add(w,a,k)
                if dot(v,v)>dot(lam,lam):
                    if k>0 and dot(v,a)>0: break
                else: s+=m(dom(v))*dot(v,a)
                k+=1
        q=2*s/den; return int(q)
    return lambda w: m(dom(w))
W4=[(p,s) for p in itertools.permutations(range(4)) for s in itertools.product((1,-1),repeat=4)]
def sgn(p,s):
    t=1
    for i in range(4):
        for j in range(i):
            if p[j]>p[i]: t=-t
    for x in s: t*=x
    return t
types={'1':(0,0,0,0),'9':(1,0,0,0),'16':(H,H,H,H),'36':(1,1,0,0),'84':(1,1,1,0),'126':(1,1,1,1),'128':(Fr(3,2),H,H,H),'432':(Fr(3,2),Fr(3,2),H,H)}
types={k:tuple(Fr(x) for x in v) for k,v in types.items()}
def branch(lam):
    m=weights(lam); out={}
    for k,mu in types.items():
        t=0
        for p,s in W4:
            wr=tuple(s[i]*rB[p[i]] for i in range(4)); v=add(add(mu,rB),wr,-1)
            if dot(v,v)<=dot(lam,lam):
                q=m(v)
                if q: t+=sgn(p,s)*q
        out[k]=t
    return out
if __name__=='__main__':
    for k,v in types.items(): print(' Spin(9) type',k,'dim',dimW(v,B4p,rB),' 4C =',4*cas(v,rB))
    lams=[]
    for c in itertools.product(range(4),repeat=4):
        l=(Fr(0),)*4
        for k,f in zip(c,fund): l=add(l,f,k)
        E=4*cas(l,rF)
        if E<=240: lams.append((E,dimW(l,F4p,rF),l))
    lams.sort(); rows=[]
    print(' E dim | copies of 1 9 16 36 84 126 128 432 | sym. traceless shapes, vectors, TT shapes | gauge one-forms 16x36, gauge parameters 36, physical')
    for E,D,l in lams:
        b=branch(l)
        f=b['1']; vec=b['16']; shape=b['9']+b['126']; cocl=vec-(1 if (f and E>0) else 0)
        kill=(E==72)      # Killing fields have zero symmetrised gradient
        TT=shape-(vec-(1 if kill else 0)); g1=b['16']+b['128']+b['432']; gp=b['36']; phys=g1-gp
        # physical four-dimensional scalars on the three-family branch: all of q (trace+shape in the gauge dP=0) + gauge one-forms - gauge parameters
        sc=f+shape+phys
        rows.append([int(E),D]+[b[k] for k in types]+[shape,vec,cocl,TT,g1,gp,phys,sc]);
        if sum(b.values()): print(' ',*rows[-1])
    with open('data/levels_f4.csv','w',newline='') as fh:
        w=csv.writer(fh); w.writerow(['E_level','F4_dimension']+['copies_of_%s'%k for k in types]+['traceless_shape_copies','internal_vector_copies','coclosed_vector_copies','TT_shape_copies','gauge_one_form_copies','gauge_parameter_copies','transverse_gauge_copies','physical_scalars_metric_map_gauge']); w.writerows([r for r in rows if sum(r[2:10])])
