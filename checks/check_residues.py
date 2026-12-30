"""Theorem 1, Figures 1 and 3, Table 4 and the bound for the sum of the unsigned sectors. Exact integers."""
import csv
def N(a,j):
    n=21*a-9*a*a; assert n%4==0; return n//4+1260*j
def adm(a,j): return (a*(a-1)-272*j)%32==0
def XYZ(a,j): return (a*a+a)//2+137*j,(9*a-7*a*a)//2+1071*j,(3*a*a+a)//4+52*j
# integrality of i equals a=16t+e, j=t mod 2
ok=all(adm(a,j)==((a%16 in(0,1)) and ((j-(a//16))%2==0)) for a in range(-400,401) for j in range(-5,6)); print("admissibility equivalence:",ok)
# full image modulo 2520: a runs modulo 16*2*... take a over a full period 2*5040*2
img=set();
for a in range(0,20160):
    if a%16 in(0,1):
        t=a//16
        for j in (t%2,t%2+2,t%2-2): img.add(N(a,j)%2520)
print("classes modulo 2520:",len(img)); r840=sorted({n%840 for n in img}); print("classes modulo 840:",len(r840),r840)
crit={n for n in range(840) if n%24 in(0,3) and n%5 in(0,3,4) and n%7 in(0,3,5,6)}; print("equals Theorem 1 criterion:",crit==set(r840)); print("union mod 2520 is the full preimage of the 840 classes:",len(img)==3*len(r840) and all(((n+840)%2520) in img for n in img))
per=[p for p in range(1,2521) if all((n+p)%2520 in img for n in img)]; print("least positive period:",per[0], " periods up to 2520:",per)
print("mod5 table a->",[ -a*(a+1)%5 for a in range(5)]," mod7 a->",[3*a*a%7 for a in range(7)]," mod9 a->",[3*a%9 for a in range(9)])
chk=all((N(a,j)+a*(a+1))%5==0 and (N(a,j)-3*a*a)%7==0 and (N(a,j)-3*a)%9==0 and (N(a,j)-3*(a%16))%8==0 for a in range(-2000,2001) if a%16 in(0,1) for j in (a//16%2,a//16%2+2)); print("reductions mod 5,7,9,8 hold:",chk)
sm=[n for n in range(-30,31) if n%840 in crit]; print("allowed N in [-30,30]:",sm," first by size:",sorted([n for n in range(-300,301) if n%840 in crit],key=abs)[:16])
with open("data/fig1_family_index_near_zero.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["N","allowed","label"]); lab={-21:"mirror excess",0:"zero",3:"three",24:"next positive"}
    for n in range(-28,29): w.writerow([n,int(n%840 in crit),lab.get(n,"")])
with open("data/fig3_residue_cells.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["remainder","block_b","N_modulo_840","allowed"])
    for r in (0,3):
        for b in range(35): w.writerow([r,b,24*b+r,int(24*b+r in crit)])
for r in (0,3): print("row +%d blocks:"%r,[b for b in range(35) if 24*b+r in crit])
print("text row +0: [0, 1, 2, 7, 11, 15, 16, 21, 22, 25, 30, 32]   text row +3: [0, 3, 8, 10, 13, 14, 15, 20, 24, 28, 29, 34]")
# Table 4
for (n,a,j) in ((0,0,0),(3,1,0),(-21,497,439),(24,272,131),(48,-32,2),(600,-16,1)):
    x=XYZ(a,j); print("Table 4:",n,a,j,"admissible",adm(a,j),"N",N(a,j),"X,Y,Z",x,"B",sum(map(abs,x)))
# B bound
best={}
low=[]
for a in range(-6000,6001):
    if a%16 not in (0,1): continue
    t=a//16
    # B>= (127a^2-3a)/68 ; for each a, j near the minimum: scan j where some of X,Y,Z change sign
    c=[-(a*a+a)/2/137, -(9*a-7*a*a)/2/1071, -(3*a*a+a)/4/52, -(21*a-9*a*a)/4/1260]
    lo=int(min(c))-3; hi=int(max(c))+3
    if a*a<200000: rng=range(lo,hi+1)
    else: rng=[int(v)+k for v in c for k in range(-3,4)]
    for j in rng:
        if (j-t)%2: continue
        x=XYZ(a,j); B=sum(map(abs,x)); assert 68*B>=127*a*a-3*a and B>=abs(N(a,j)) and sum(x)==N(a,j)
        if B<=1200: low.append((B,N(a,j),a,j))
print("all pairs with B<=1200:",sorted(set(low)))
print("(127a^2-3a)/68 at a=17,-17,18,-18:",[ (127*a*a-3*a)/68 for a in (17,-17,18,-18)], "  2520-(9*17^2+21*17)/4 =",2520-(9*289+357)/4)
print("a=-16,-15,16,17: j=1:",[(N(a,1),sum(map(abs,XYZ(a,1)))) for a in(-16,-15,16,17)]," j=-1:",[N(a,-1) for a in(-16,-15,16,17)])
print("a=0,1 with |j|<2 : admissible j:",[(a,[j for j in(-1,0,1) if adm(a,j)]) for a in(0,1)])
# smallest B for each allowed N: finite, since B >= (127a^2-3a)/68
def minB(n):
    best=None
    amax=20000
    a_lim=amax
    a=0
    cand=[]
    k=0
    for m in range(0,amax+1):
        if best is not None and (127*m*m-3*m)/68>best[0]: return best
        for a in ({m,-m}):
            if a%16 not in(0,1): continue
            num=n-(21*a-9*a*a)//4
            if num%1260: continue
            j=num//1260
            if not adm(a,j): continue
            B=sum(map(abs,XYZ(a,j)))
            if best is None or B<best[0]: best=(B,a,j)
    return ("not closed",best)
rows=[]
for n in sorted([n for n in range(-1000,1001) if n%840 in crit],key=lambda n:(abs(n),n)):
    b=minB(n); B,a,j=b; x=XYZ(a,j); rows.append((n,B,a,j)+x)
print("smallest possible B for the first allowed N:");
for r in rows[:16]: print("   N=%d  B=%d  a=%d j=%d  X=%d Y=%d Z=%d"%r)
with open("data/smallest_total_for_each_net_count.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["net_count_N","smallest_sum_of_absolute_sector_indices_B","charge_a","vector_index_j","sector_44","sector_84","sector_128"]); w.writerows(rows)
import collections
print("rows",len(rows)," min B over nonzero others:",sorted(r[1] for r in rows)[:6])
# other small pairs giving N=0 and 3
print("next pairs for N=0,3:");
for n in (0,3):
    l=[]
    for a in range(-3000,3001):
        if a%16 in(0,1) and (n-(21*a-9*a*a)//4)%1260==0:
            j=(n-(21*a-9*a*a)//4)//1260
            if adm(a,j): l.append((sum(map(abs,XYZ(a,j))),a,j))
    print("  N=%d"%n,sorted(l)[:4])
with open("data/three_tests_by_charge.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["modulus","charge_a_modulo","N_modulo"]);
    for m,g in ((5,lambda a:-a*(a+1)%5),(7,lambda a:3*a*a%7),(9,lambda a:3*a%9)):
        for a in range(m): w.writerow([m,a,g(a)])
