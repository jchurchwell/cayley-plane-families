"""Appendices A.2 to A.4: the anomaly polynomial of the five-brane, the remainder R_8, the test on HP^2 and P(B).
Exact rationals, from formal roots."""
import sympy as sp, csv
from sympy import Rational as Q
h=sp.symbols('h')
def chreal(roots,odd,deg=8): # ch of complexified real bundle, h counts form degree/2
    return odd+sum(2*sum((h*r)**(2*k)/sp.factorial(2*k) for k in range(0,3)) for r in roots)
def p(roots,k):
    t=sp.symbols('t'); return sp.expand(sp.prod([1+t*r**2 for r in roots])).coeff(t,k)
def trunc(f): f=sp.expand(f); return sum(f.coeff(h,k)*h**k for k in range(5))
# generic check of the three expansions with numbers for roots (exact)
import random
random.seed(3)
def rnd(n): return [Q(random.randint(-9,9),random.randint(1,5)) for _ in range(n)]
t,n,T2,N2,e,E2=sp.symbols('t n T2 N2 e E2'); y=t+n; Y2=T2+t*n+N2
A8=(7*t**2-4*T2)/5760
I8=sp.expand(6*A8-t*(e-y)/24+(e**2-y**2)/12+(Y2-E2)/6)
print('5760 I8 =',sp.expand(5760*I8))
paper=-960*E2+960*N2+936*T2+480*e**2-480*n**2-240*t*e+240*t*n-198*t**2
print('minus the polynomial in the text:',sp.expand(5760*I8-paper))
R8=sp.expand(I8-6*A8-(Y2-E2)/6); print('R8 =',sp.factor(R8),'; minus the form in the text:',sp.expand(R8-(e-y)*(2*e+2*y-t)/24))
def ahat(roots):
    f=1
    for r in roots: f=trunc(f*(1-(h*r)**2/24+7*(h*r)**4/5760))
    return f
for trial in range(4):
    Tr,Dr,Er=rnd(3),rnd(7),rnd(13)
    val=trunc(ahat(Tr)*(chreal(Er,0)-chreal(Tr+Dr,0))).coeff(h,4)
    sub={t:p(Tr,1),n:p(Dr,1),T2:p(Tr,2),N2:p(Dr,2),e:p(Er,1),E2:p(Er,2)}
    print('roots trial',trial,': index density',val,'polynomial',I8.subs(sub),'equal',val==I8.subs(sub))
# P(B)
def lam2(roots,odd):
    ch=trunc(chreal(roots,odd)); return trunc((ch**2-ch.subs(h,2*h))/2)
def PB(roots,odd):
    d=2*len(roots)+odd; return trunc(lam2(roots,odd)-(d-2)*chreal(roots,odd)+Q(d*(d-3),2))
for d,odd in ((20,0),(26,0),(9,1)):
    r=rnd(d//2); f=PB(r,odd); print('P(B) rank',d,': degrees 0,2,4 (form 0,4,8):',f.coeff(h,0),f.coeff(h,2),f.coeff(h,4),'p2 =',p(r,2))
Er,Ur=rnd(13),rnd(10)
E_,U_=chreal(Er,0),chreal(Ur,0)
tot=trunc(E_-U_+lam2(Ur,0)+23*E_-lam2(Er,0)-17*U_-129)
print('E - U + [L2 U + 23 E] - [L2 E + 17 U + 129]: ',[tot.coeff(h,k) for k in range(5)],' Y2-E2 =',p(Ur,2)-p(Er,2))
nl=26+190+23*26; nr=20+325+17*20+129; print('component count left/right:',nl,nr)
# HP^2: u^2 = 1, p(HP^2) from (1+u)^6/(1+4u); tautological line p(Q_R) = (1+u)^2, u = -c2(Q)
u=sp.symbols('u')
pH=sp.series((1+u)**6/(1+4*u),u,0,3).removeO(); print('p(HP2) =',pH)
tH,T2H=pH.coeff(u,1),pH.coeff(u,2)
print('A8 on HP2 =',Q(7*tH**2-4*T2H,5760),' signature (7p2-p1^2)/45 =',Q(7*T2H-tH**2,45))
eH,E2H=2,1
raw=-Q(tH*eH,24)+Q(eH**2-2*E2H,12); tgt=-Q(E2H,6); print('HP2, W trivial -> Q_R+R^6: change of the index',raw,', of the target',tgt,', of the remainder',raw-tgt)
# all k: Q pulled to SU(2) bundles, symmetric powers as control: change of index with W -> Sym^k-type real bundles
for k in range(1,6):
    # real bundle: Sym^k(Q) realified, weights x*(k,k-2,...), x^2 = u  (c2(Q) = -x^2)
    ws=[k-2*i for i in range(k+1)]
    ch2=Q(2*sum(w**2 for w in ws),2); ch4=Q(2*sum(w**4 for w in ws),24)
    print('  Sym^%d(Q) real rank %d: index change'%(k,2*(k+1)),-Q(tH,24)*ch2+ch4)
# ledger for the table: 5760 x coefficient of each monomial by field
mons=[('t^2',t**2),('T2',T2),('t n',t*n),('n^2',n**2),('N2',N2),('t e',t*e),('e^2',e**2),('E2',E2)]
def ch8(B): # contribution [Ahat ch(B)]_8 for (rank,p1,p2)
    d,p1,p2=B; return sp.expand(5760*(d*A8-t*p1/24+(p1**2-2*p2)/12))
fields=[('left Weyl fermions in E (26)',ch8((26,e,E2))),('right Weyl fermions in U (20)',-ch8((20,y,Y2))),('six right neutral fermions',-ch8((6,0,0)))]
fields.append(('sum = balanced spectrum',sp.expand(sum(f for _,f in fields))))
fields.append(('target (Y2-E2)/6',sp.expand(960*(Y2-E2))))
fields.append(('remainder R8',sp.expand(fields[3][1]-fields[4][1])))
with open('data/brane_anomaly_ledger.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['contribution_times_5760']+[m for m,_ in mons])
    for nm,f in fields:
        pol=sp.Poly(f,t,n,T2,N2,e,E2); row=[pol.coeff_monomial(m) for _,m in mons]; print(nm,row); w.writerow([nm]+row)
raw=sp.expand(fields[0][1]+fields[1][1]); print('raw pair equals the displayed line:',sp.expand(raw-paper)==0)
print('remainder factor:',sp.factor(fields[5][1]))
with open('data/table15_classes.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(['bundle','rank','first_pontryagin','second_pontryagin'])
    for r in (('T',6,'t','T2'),('D (normal)',14,'n','N2'),('U = T + D',20,'y = t + n','Y2 = T2 + t n + N2'),('E = S(V) + W',26,'e','E2')): w.writerow(r)
