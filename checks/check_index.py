"""Section 2 to 8: characteristic classes of the Cayley plane, the characters of Spin(9) and the index formulas
X, Y, Z and N as functions of a and j. Exact (SymPy)."""
import sympy as sp
from itertools import product, combinations
from sympy import Rational as R
u,a,j,q=sp.symbols('u a j q')
# ---- universal pieces: genera of a real bundle with p1=p3=0, only p2 (deg 8) and p4 (deg 16) ----
p2,p4=sp.symbols('p2 p4')
# power sums of squares y=x^2 with e1=e3=0,e2=p2,e4=p4 : P1=0,P2=-2p2,P3=0,P4=2p2^2-4p4
P2=-2*p2; P4=2*p2**2-4*p4
t=sp.symbols('t')
def logcoef(f):   # coefficients of x^4 and x^8 in log f(x)
    s=sp.series(sp.log(f),t,0,10).removeO()
    return sp.nsimplify(s.coeff(t,4)),sp.nsimplify(s.coeff(t,8))
def genus(f):
    c4,c8=logcoef(f)
    A8=c4*P2; A16=c8*P4+(c4*P2)**2/2
    return sp.expand(A8),sp.expand(A16)
Ah=genus((t/2)/sp.sinh(t/2)); L=genus(t/sp.tanh(t)); C=genus(sp.cosh(t/2))
print("A-hat deg8, deg16 :",Ah); print("L     deg8, deg16 :",L); print("prod cosh(x/2) deg8, deg16:",C)
# ---- solve for the Cayley plane from Euler=3 cells: signature 1, A-hat 0 ----
X2,X4=sp.symbols('X2 X4')  # X2 = p2^2[X], X4 = p4[X]
def num(e):
    e=sp.Poly(sp.expand(e),p2,p4); return sum(c*(X2 if m==(2,0) else X4) for m,c in e.terms())
sol=sp.solve([num(L[1])-1,num(Ah[1])],[X2,X4],dict=True); print("signature=1 and A-hat=0 give p2^2, p4 =",sol)
sub={p2:6*u,p4:39*u**2}
AhX=1+Ah[0].subs(sub)+Ah[1].subs(sub); chS=sp.expand(256*(1+C[0].subs(sub)+C[1].subs(sub)))
print("A-hat(TX) =",sp.expand(AhX),"   ch(Sigma)/256 =",sp.expand(chS/256))
def top(e): return sp.expand(e).coeff(u,2)
for s in range(1,7):
    print("s",s,"first grading index",top(AhX*chS**(s-1)),"  binom*256^(s-2)",sp.binomial(s,2)*sp.Integer(256)**(s-2))
# product grading: A-hat*(e/A-hat)^(s-1), e=3u^2
e=3*u**2; inv=sp.series(1/AhX,u,0,3).removeO()
print("product grading s=1..4:",[top(sp.expand(AhX*sp.expand(e*inv)**(s-1))) for s in range(1,5)])
# ---- canonical V : (1+p2 u + q u^2)(1+6u+39u^2)=1
aa,bb=sp.symbols('aa bb'); ex=sp.expand((1+aa*u+bb*u**2)*(1+6*u+39*u**2)); print("p(V) canonical:",sp.solve([ex.coeff(u,1),ex.coeff(u,2)],[aa,bb]))
# ---- characters by explicit weights of Spin(9) ----
x=sp.symbols('x1:5');
def ps(ws,d): # degree-d homogeneous part of sum exp(w.x), ws list of weights
    return sp.expand(sum(sp.expand(sum(w[i]*x[i] for i in range(4))**d) for w in ws)/sp.factorial(d))
h=R(1,2)
nine=[(0,0,0,0)]+[tuple(s if k==i else 0 for k in range(4)) for i in range(4) for s in (1,-1)]
sixt=list(product((h,-h),repeat=4))
def add(v,w): return tuple(p+q_ for p,q_ in zip(v,w))
sym2=[add(nine[i],nine[k]) for i in range(9) for k in range(i,9)]; sym2.remove((0,0,0,0)); w44=sym2
w84=[add(add(nine[i],nine[k]),nine[l]) for i,k,l in combinations(range(9),3)]
prod=[add(v,w) for v in nine for w in sixt]
from collections import Counter
c=Counter(prod); c.subtract(Counter(sixt)); w128=list(c.elements())
print("dims",len(w44),len(w84),len(w128))
# express symmetric polynomials with e1=e3=0 : substitute y-roots of y^4+ p2 y^2 + p4 =0 (e1=e3=0): y=±r, ±s with r^2+s^2=-p2, r^2 s^2=p4
r,s_=sp.symbols('r s_')
def reduce_deg(ws,d):
    # power sums via generating: evaluate on x_i^2 = r,-r,s,-s ; polynomial even in each x so replace x_i^2
    P=sp.Poly(ps(ws,d),*x); out=0
    vals=[r,-r,s_,-s_]
    for m,c_ in P.terms():
        assert all(k%2==0 for k in m)
        t_=c_
        for k,v in zip(m,vals): t_*=v**(k//2)
        out+=t_
    out=sp.expand(out)
    if d==4: # = c*(r^2+s^2) -> -c p2
        return -out.coeff(r,2).subs(s_,0)*p2
    P=sp.Poly(out,r,s_); A=P.coeff_monomial(r**4); B=P.coeff_monomial(r**2*s_**2)
    # A(r^4+s^4)+B r^2 s^2 = A p2^2 + (B-2A) p4
    return sp.expand(A*p2**2+(B-2*A)*p4)
ch={}
for n,ws in (('9',nine),('16',sixt),('44',w44),('84',w84),('128',w128)):
    ch[n]=(len(ws),sp.nsimplify(reduce_deg(ws,4)),sp.nsimplify(reduce_deg(ws,8))); print("ch",n,"deg8:",ch[n][1]," deg16:",sp.factor(ch[n][2]))
d0=[ch['44'][k]+ch['84'][k]-ch['128'][k] for k in range(3)]; print("ch(44+84-128): ",d0, " expected (p2^2-4p4)/16")
print("44+84-128 lower root degrees 2,6:",[sp.expand(ps(w44,d)+ps(w84,d)-ps(w128,d)) for d in (2,4,6)])
print("dims moments 0:",44+84-128)
# full Euler polynomial, 8 positive spinor weights
pos=[w for w in sixt if w[0]>0]; E=sp.expand(sp.prod([sum(w[i]*x[i] for i in range(4)) for w in pos]))
deg8=sp.expand(ps(w44,8)+ps(w84,8)-ps(w128,8)); print("deg-8 part equals product of spinor weights:", sp.expand(deg8-E)==0, " opposite sign:",sp.expand(deg8+E)==0)
# Friedrich type formula in p1..p4
y=[xx**2 for xx in x]; e1=sum(y); e2=sum(y[i]*y[k] for i,k in combinations(range(4),2)); e3=sum(y[i]*y[k]*y[l] for i,k,l in combinations(range(4),3)); e4=y[0]*y[1]*y[2]*y[3]
print("256*E == (p1^2-4p2)^2 -64 p4 :", sp.expand(256*E-((e1**2-4*e2)**2-64*e4))==0)
# ---- indices ----
s2={p2:-6*a*u,p4:q*u**2}
def ind(n):
    d,c8,c16=ch[n]; return sp.expand(top((1-u/240)*(d+c8.subs(s2)+c16.subs(s2))))
I={n:ind(n) for n in ch}
qs=sp.solve(I['9']-j,q)[0]; print("q =",sp.expand(qs))
print("32 i =",sp.expand(32*I['16'].subs(q,qs)))
X=sp.expand(I['44'].subs(q,qs)); Y=sp.expand(I['84'].subs(q,qs)); Z=sp.expand(-I['128'].subs(q,qs)); N=sp.expand(X+Y+Z)
print("X44 =",X); print("Y84 (from the exterior cube) =",Y); print("Z128 =",Z); print("N =",N)
print("tensor square index:",sp.expand(top((1-u/240)*sp.expand((9+ch['9'][1].subs(s2)+ch['9'][2].subs(s2))**2)).subs(q,qs)))
dbl=9+16*ch['9'][1].subs(s2)+256*ch['9'][2].subs(s2); print("doubled roots index:",sp.expand(top((1-u/240)*dbl).subs(q,qs)))
i=sp.symbols('i'); print("ind128 - (8i+16j-a^2) =",sp.expand(I['128'].subs(q,qs)-(8*I['16'].subs(q,qs)+16*j-a**2)))
tt,ep=sp.symbols('t e'); n=sp.expand(N.subs(a,16*tt+ep));
for ee in (0,1): print("a=16t+%d: N ="%ee, sp.expand(n.subs(ep,ee)),"  text:",sp.expand(3*ee+(84-72*ee)*tt-576*tt**2+1260*j), "  a(a-1)/16 =",sp.expand(((16*tt+ee)*(16*tt+ee-1))/16))
print("X+Z-3Y/17 =",sp.factor(sp.expand(X+Z-R(3,17)*Y)))
print("canonical a=1,j=0: indices 44,84,128(unsigned):",[I[k].subs(q,qs).subs({a:1,j:0}) for k in ('44','84','128')])
