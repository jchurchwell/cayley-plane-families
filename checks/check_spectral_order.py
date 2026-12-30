"""Section 13: the ordering of the two fixed backgrounds by a spectral trace. Exact integers.
d_y = multiplicity at A_3 minus multiplicity at A_p; R2(T)=sum d_y (T-y)_+^2 (sharp cutoff with four flat momenta),
R1(T)=sum d_y (T-y)_+. The derivative of R2 is 2 R1."""
import cayley_spectra as spec, csv
from fractions import Fraction as F
TM=520
d={}
for nm,rep,sh in (('SS',16,0),('S16',-256,36)):
    for a,tail,ms in spec.towers(nm)[0]:
        q=sum((x+y)**2 for x,y in zip(tail,(5,3,1)))-156+sh
        for i,t in enumerate(range(a+11,TM,2)):
            m=ms[min(i,len(ms)-1)]
            if m: y=t*t+q; d[y]=d.get(y,0)+rep*m*spec.dimF4((t-11,)+tail)
cs=[sum((x+y)**2 for x,y in zip(tail,(5,3,1)))-156+sh for nm,sh in (('SS',0),('S16',36)) for a,tail,ms in spec.towers(nm)[0]]
print('offsets y-t^2: SS and S16 from',min(cs),'to',max(cs))
top=(TM-2)**2+min(cs); lev=[y for y in sorted(d) if d[y] and y<top]
x0=x1=x2=0; last=None; bad=0; rec=[]; neg=[]
for y in lev:
    if last is not None:
        h=y-last; b=(x2,x2+h*x1,x2+2*h*x1+h*h*x0)       # Bernstein coefficients of the quadratic R2 on [last,y]
        if min(b)<0 or b[2]<=0: bad+=1
        rec.append((last,y,x0,x1,x2,b))
        e0,e1=x1,x1+h*x0
        if e0<0 or e1<0:                                # part of the interval where the linear function R1 is negative
            lo=last if e0<0 else last+F(e0,-x0) ; hi=y if e1<0 else last+F(-e0,x0)
            neg.append((lo,hi))
        x2=b[2]; x1=e1
    x0+=d[y]; last=y
print('levels',len(lev),'intervals',len(rec),'top T',top,'; intervals where R2 is not positive:',bad)
mer=[]
for lo,hi in neg:
    if mer and mer[-1][1]==lo: mer[-1][1]=hi
    else: mer.append([lo,hi])
print('windows with R1<0:',len(mer),' first ten:',[(float(a),float(b)) for a,b in mer[:10]])
R=lambda T,p: sum(v*(T-y)**p for y,v in d.items() if y<T)
print('R1(1244) =',R(1244,1),'  R2(1244) =',R(1244,2)); print('R1(1243.999)=',float(R(F(1243999,1000),1)))
print('relative size R1(1244)/sum|d|(T-y) = %.3e'%(R(1244,1)/sum(abs(v)*(1244-y) for y,v in d.items() if y<1244)))
print('smallest R2/T^2-type ratio: R2/sum|d|(T-y)^2 minimum over levels = %.3e'%min(float(F(rc[4],sum(abs(v)*(rc[0]-y)**2 for y,v in d.items() if y<rc[0]))) for rc in rec[1:300]))
# tail argument: along each class of intervals the Bernstein coefficients are polynomials in n of degree <=20 (exact forward differences)
cls=sorted(set(cs)); lo,hi=min(cs),max(cs)
t0=2*((hi-lo)//4+2); print('levels ordered by t for t >',(hi-lo-1)/2)
by={}
for a,b,X0,X1,X2,bb in rec: by[a]=(b,bb)
okc=0; badc=[]; maxdeg=0
import math
for par in (0,1):
    for c in cls:
        for start in range(200,204):
            t=start
            if t%2!=par: continue
            seq=[]
            while t*t+c in by and len(seq)<60: seq.append(by[t*t+c][1]); t+=2
            if len(seq)<30: continue
            for k in range(3):
                s=[z[k] for z in seq]; diffs=[]; cur=s
                while len(cur)>1 and any(cur): diffs.append(cur[0]); cur=[y-x for x,y in zip(cur,cur[1:])]
                maxdeg=max(maxdeg,len(diffs)-1); okc+=1
                if any(cur) or min(diffs)<0: badc.append((par,c,k,min(diffs)))
            break
print('interval classes x coefficients tested',okc,' highest polynomial degree',maxdeg,' failures',badc)
with open('data/spectral_order.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['T','R2_over_absolute_sum','R1_over_absolute_sum'])
    A1=A2=A0=0; y0=0; ys=sorted(y for y in d if d[y])
    T=0; k=0; S=[0]*6
    for T in list(range(1,2501)):
        s=[0,0,0,0]
        for y in ys:
            if y>=T: break
            v=d[y]; e=T-y; s[0]+=v*e*e; s[1]+=abs(v)*e*e; s[2]+=v*e; s[3]+=abs(v)*e
        w.writerow([T,'%.9g'%(s[0]/s[1]) if s[1] else '', '%.9g'%(s[2]/s[3]) if s[3] else ''])
