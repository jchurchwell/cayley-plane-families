"""Section 4: which conditions on ch D the 22-form of the local anomaly enforces, and the divisibility by three.
The density is evaluated at random points modulo a large prime and compared with the moment conditions."""
import random, itertools, csv
from collections import Counter
from fractions import Fraction as F
import sympy as sp
P=(1<<61)-1; rng=random.Random(11); inv=lambda a: pow(a,P-2,P)
def tadd(a,b): return tuple(x+y for x,y in zip(a,b))
# characters as weight multisets, weights doubled to be integers
vec=[tuple(2*s if k==i else 0 for k in range(4)) for i in range(4) for s in (1,-1)]+[(0,)*4]
one=Counter({(0,)*4:1}); S=Counter(itertools.product((1,-1),repeat=4))
def ext(k): return Counter(map(lambda c: tuple(map(sum,zip(*c))) if c else (0,)*4, itertools.combinations(vec,k)))
def mul(A,B):
    o=Counter()
    for a,m in A.items():
        for b,n in B.items(): o[tadd(a,b)]+=m*n
    return o
def sub(A,B): o=Counter(A); o.subtract(B); return Counter({k:v for k,v in o.items() if v})
V=Counter(vec); L2,L3,L4=ext(2),ext(3),ext(4)
S44=sub(sub(mul(V,V),L2),one); R128=sub(mul(V,S),S)
reps=[('1',one),('9',V),('16',S),('36',L2),('44',S44),('84',L3),('126',L4),('128',R128),('9x36',mul(V,L2)),('9x44',mul(V,S44)),('16x36',mul(S,L2)),('16x44',mul(S,S44)),('16x84',mul(S,L3)),('9x84',mul(V,L3)),('9x128',mul(V,R128))]
dims=[sum(r.values()) for _,r in reps]; print('dimensions',dict(zip([n for n,_ in reps],dims)))
fact=[1]
for i in range(1,30): fact.append(fact[-1]*i%P)
def series_mul(a,b,N=12):
    o=[0]*N
    for i,x in enumerate(a):
        if x:
            for j in range(N-i): o[i+j]=(o[i+j]+x*b[j])%P
    return o
half=inv(2)
# x/2 / sinh(x/2) series in x
sh=[0]*12
for k in range(0,12,2): sh[k]=pow(half,k,P)*inv(fact[k+1])%P
ah=[0]*12; ah[0]=1
for k in range(1,12): ah[k]=(-sum(sh[i]*ah[k-i] for i in range(1,k+1)))%P
def dens(rep,sign,tr,g,y): # coefficient of root degree 11 in Ahat(T) ch(rep) ch(16 or 16bar)
    f=[1]+[0]*11
    for r in tr: f=series_mul(f,[ah[k]*pow(r,k,P)%P for k in range(12)])
    c=[0]*12
    for w,m in rep.items():
        s=sum(a*b for a,b in zip(w,g))*half%P; q=1
        for k in range(12): c[k]=(c[k]+m*q)%P; q=q*s%P
    c=[a*inv(fact[k])%P for k,a in enumerate(c)]
    sp16=[0]*12
    for sg in itertools.product((1,-1),repeat=5):
        if (sg.count(-1)%2==0)==(sign>0):
            s=sum(a*b for a,b in zip(sg,y))*half%P; q=1
            for k in range(12): sp16[k]=(sp16[k]+q)%P; q=q*s%P
    sp16=[a*inv(fact[k])%P for k,a in enumerate(sp16)]
    return series_mul(series_mul(f,c),sp16)[11]
def rank(M):
    M=[r[:] for r in M]; rk=0
    for c in range(len(M[0])):
        piv=next((i for i in range(rk,len(M)) if M[i][c]%P),None)
        if piv is None: continue
        M[rk],M[piv]=M[piv],M[rk]; iv=inv(M[rk][c]); M[rk]=[a*iv%P for a in M[rk]]
        for i in range(len(M)):
            if i!=rk and M[i][c]: f=M[i][c]; M[i]=[(a-f*b)%P for a,b in zip(M[i],M[rk])]
        rk+=1
    return rk
A=[]
for _ in range(14):
    tr=[rng.randrange(1,P) for _ in range(10)]; g=[rng.randrange(1,P) for _ in range(4)]; y=[rng.randrange(1,P) for _ in range(5)]
    A.append([dens(r,1,tr,g,y) for _,r in reps])
    if len(A)==1: print('16bar gives minus 16:',all((dens(r,-1,tr,g,y)+a)%P==0 for (_,r),a in zip(reps,A[0])))
def moments(degs,npts=8):
    M=[]
    for d in degs:
        for _ in range(npts):
            g=[rng.randrange(1,P) for _ in range(4)]
            M.append([sum(m*pow(sum(a*b for a,b in zip(w,g)),d,P) for w,m in r.items())%P for _,r in reps])
    return M
m6=moments((0,2,4,6)); print('rank of the 22-form conditions',rank(A),'; rank of the moments 0,2,4,6',rank(m6),'; both together',rank(A+m6))
for degs in ((0,),(0,2),(0,2,4),(0,2,4,6),(0,2,4,6,8)): print('moments',degs,'rank',rank(moments(degs)),'; added to the 22-form:',rank(A+moments(degs)))
odd=moments((1,3,5,7)); print('odd moments vanish for every representation:',all(v==0 for r in odd for v in r))
v=[0]*len(reps); v[4],v[5],v[7]=1,1,-1
print('44+84-128 satisfies the 22-form:',all(sum(a*b for a,b in zip(r,v))%P==0 for r in A),'; its degree-8 moment vanishes:',all(sum(a*b for a,b in zip(r,v))%P==0 for r in moments((8,))))
# --- canonical-bundle indices, exact. top number functional through p1=p3=0, p2^2=36, p4=-3
x=sp.symbols('x1:5'); pp=[sp.expand(sp.prod([1+sp.Symbol('t')*a**2 for a in x])).coeff(sp.Symbol('t'),k) for k in range(5)]
pts=[(1,0,0,0),(1,1,0,0),(1,2,0,0),(1,1,1,0),(1,2,3,0),(1,1,1,1),(1,2,3,4),(2,1,1,3)]
def pv(k,pt): return F(int(pp[k].subs(dict(zip(x,pt)))))
def solve(mon,rep,deg):
    M=sp.Matrix([[sp.Rational(int(sp.prod([pv(k,pt).numerator for k in m]))) if m else 1 for m in mon] for pt in pts])
    b=sp.Matrix([sp.Rational(sum(m*sum(a*c for a,c in zip(w,pt))**deg for w,m in rep.items()),2**deg*sp.factorial(deg)) for pt in pts])
    s=sp.symbols('s0:%d'%len(mon)); so=sp.solve(list(M*sp.Matrix(s)-b),s,dict=True)[0]; return [so[q] for q in s]
mon8=[(1,1,1,1),(1,1,2),(2,2),(1,3),(4,)]; mon4=[(1,1),(2,)]
ind=[]
for (nm,r) in reps:
    c8=solve(mon8,r,8); c4=solve(mon4,r,4)
    # Ahat = 1 - u/240, p2(V) = -6u, p4(V) = -3u^2
    ind.append(c8[2]*36+c8[4]*(-3)+c4[1]*(-6)*sp.Rational(-1,240))
print('indices of the unsigned twists on the canonical bundle:',dict(zip([n for n,_ in reps],ind)))
# integer solutions of the moment conditions: gcd of the index
rows=[[sum(m*(sum(a*b for a,b in zip(w,g))**d) for w,m in r.items()) for _,r in reps] for d in (0,2,4,6) for g in ((1,0,0,0),(1,1,0,0),(1,1,1,0),(1,2,3,0),(1,2,3,4),(3,1,0,2))]
def kernel_lattice(rows,n):
    # integer kernel by column operations (Hermite style)
    U=[[int(i==j) for j in range(n)] for i in range(n)]; M=[[r[j] for r in rows] for j in range(n)]; top=0
    for c in range(len(rows)):
        while True:
            nz=[i for i in range(top,n) if M[i][c]]
            if len(nz)<=1: break
            k=min(nz,key=lambda i:abs(M[i][c]))
            for i in nz:
                if i!=k: q=M[i][c]//M[k][c]; M[i]=[a-q*b for a,b in zip(M[i],M[k])]; U[i]=[a-q*b for a,b in zip(U[i],U[k])]
        if nz: M[top],M[nz[0]]=M[nz[0]],M[top]; U[top],U[nz[0]]=U[nz[0]],U[top]; top+=1
    return U[top:]
import math
from functools import reduce
for degs,cnt in (((0,),6),((0,2),12),((0,2,4),18),((0,2,4,6),24)):
    K=kernel_lattice(rows[:cnt],len(reps)); vals=[int(sum(a*b for a,b in zip(k,ind))) for k in K]
    print('conditions up to degree',degs[-1],': solutions',len(K),'gcd of the canonical index',reduce(math.gcd,vals))
# grid data: root degree split of the 22-form
with open('data/local_anomaly_degree_grid.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['form_degree_gravitational','form_degree_ch_D','form_degree_particle_odd_part','present_in_22_form','is_leading_particle_term_that_fixes_ch_D'])
    for a in range(0,13,4):
        for b in range(0,17,4):
            c=22-a-b; w.writerow([a,b,c if c>=10 else '',int(c>=10),int(c==10)])
