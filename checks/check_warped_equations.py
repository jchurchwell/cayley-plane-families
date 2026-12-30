"""Sections 14 and 15, Appendix G: the field equations (6) and (7), the coefficient (G.4), the functions M, d and e,
Table 22 and all thresholds. Exact (SymPy), decimals by mpmath."""
import sympy as sp
from sympy.calculus.euler import euler_equations
print("== A. Field equations by varying the reduced action in D=4+16")
y=sp.symbols('y'); lam,Lam,Rh=sp.symbols('lambda Lambda Rhat')
w=sp.Function('w')(y); s=sp.Function('s')(y)
u2=sp.Function('u2')(y); u4=sp.Function('u4')(y); u7=sp.Function('u7')(y)
n=16
# internal metric g=e^{2s} ghat, fields depend on one flat coordinate y, ghat has scalar curvature Rh(y) at the point
Rhf=sp.Function('Rhat')(y)
sp1=s.diff(y); sp2=s.diff(y,2)
Rg=sp.exp(-2*s)*(Rhf-2*(n-1)*sp2-(n-2)*(n-1)*sp1**2)
Lapw=sp.exp(-2*s)*(w.diff(y,2)+(n-2)*sp1*w.diff(y))
grad2=sp.exp(-2*s)*w.diff(y)**2
R20=4*lam/w**2+Rg-8*Lapw/w-12*grad2/w**2      # scalar curvature of w^2 g4 + g
U2=u2*sp.exp(-4*s); U4=u4*sp.exp(-8*s); U7=u7*sp.exp(-14*s)
L=sp.exp(n*s)*w**4*(R20/2-Lam-U2-U4-U7)
Ew,Es=[e.lhs for e in euler_equations(L,[w,s],[y])]
Ew=sp.expand(Ew/(sp.exp(n*s)*w**3)); Es=sp.expand(Es/(sp.exp(n*s)*w**4))
eq6=9*(Rg-4*Lapw/w)-(16*Lam+20*U2+24*U4+30*U7)
A=sp.log(w); LapA=Lapw/w-grad2/w**2; dA2=grad2/w**2
eq7=lam/w**2-LapA-4*dA2-(Lam-U2-3*U4-6*U7)/9
al,be=sp.symbols('al be')
for name,eq in (('(6) with a six-form',eq6),('(7) with a six-form',eq7)):
    ex=sp.expand(sp.simplify(eq-al*Ew-be*Es))
    # solve for al, be from Lambda and lambda coefficient
    sol=sp.solve([ex.coeff(lam),ex.coeff(Lam)],[al,be],dict=True)
    print(name,'combination',sol,' residual =',sp.simplify(ex.subs(sol[0])))
print("general p: external coefficient -(p-1)/9; internal trace 9*[2p-16(p-1)/9] =",[ (p,18*p-16*(p-1)) for p in (0,2,4,7)])

print("== B. scalar coefficient (G.4)")
b,L0,U_2,U_4,la,dA,DA=sp.symbols('b Lambda U2 U4 lamexp dA2 DeltaA')
Rg_=(16*L0+20*U_2+24*U_4)/9+4*(DA+dA)
coef=Rg_/4-(b*DA+b**2*dA)
DAsol=la-4*dA-(L0-U_2-3*U_4)/9
claim=((3+b)*L0+(6-b)*U_2+(9-3*b)*U_4)/9+(1-b)*la+(b-1)*(3-b)*dA
print('difference from (G.4) =',sp.simplify(sp.expand(coef.subs(DA,DAsol)-claim)))
print("weighted identity, one dimensional test (u=w^b, psi=u*phi): |psi'|^2 - u^2 phi'^2 + (u''/u) psi^2 = total derivative")
u=sp.Function('u')(y); ph=sp.Function('phi')(y); psi=u*ph
print('  residual:',sp.simplify(psi.diff(y)**2-u**2*ph.diff(y)**2+u.diff(y,2)/u*psi**2-sp.diff(u*u.diff(y)*ph**2,y)))
r,f,h=sp.symbols('r f h',positive=True)
Lr=72*(2+r); M=8*(3+b)*(2+r); d=(6-b)*(1-r)/144; e=(3-b)*r/59136
mine=((3+b)*Lr+(6-b)*(1-r)/16*f**2+(9-3*b)*72*r/1419264*h**2)/9
print('M+d f^2+e h^2 - this =',sp.simplify(mine-M-d*f**2-e*h**2))
print("== C. canonical round solution in (6),(7): f^2=2304, h^2=1419264, R=576, w=1, lambda=0")
U2c=(1-r)/16*2304; U4c=72*r/1419264*1419264
print('  (6):',sp.simplify(9*576-(16*Lr+20*U2c+24*U4c)),' (7):',sp.simplify(Lr-U2c-3*U4c))
print("== D. simple thresholds")
for bb in (sp.Integer(1),sp.Rational(3,2)):
    fourMd=sp.factor((4*M*d).subs(b,bb)); print(' b=',bb,' 4Md =',fourMd,' at r=0:',fourMd.subs(r,0))
    for nm,C2 in (('spin 9/2',sp.Rational(9,2)),('vector 4',sp.Integer(4)),('vector 8/9 (h=0 only)',sp.Rational(8,9))):
        root=[q for q in sp.solve(fourMd-C2,r) if q>0][0]; print('   ',nm,'r* =',sp.simplify(root),sp.N(root,16))
print(' stationary weight of (3+b)(6-b):',sp.solve(sp.diff((3+b)*(6-b),b),b))
print("== E. Table 22")
P=M-2/(9*d)-252*d**2/(4*e)
import mpmath as mp; mp.mp.dps=30
pol={}
for bb,den in ((sp.Integer(1),30*r*(1-r)),(sp.Rational(3,2),18*r*(1-r))):
    num=sp.expand(sp.simplify(sp.together(P.subs(b,bb))*den)); num=sp.Poly(sp.cancel(num),r)
    pol[bb]=num
    print(' b=',bb,' numerator over',den,':',num.as_expr())
    print('   real roots:',[str(sp.N(q,20)) for q in num.nroots(n=30)])
    print('   signs at .8,.9,.95,1,2:',[sp.sign(num.eval(v)) for v in (sp.Rational(8,10),sp.Rational(9,10),sp.Rational(95,100),1,2)])
print(" best weight b for the vector end point with lambda<=0 (1<=b<=3), numerically:")
def root(bv):
    Pn=sp.lambdify(r,P.subs(b,bv),'mpmath'); return mp.findroot(Pn,(0.905,0.925),solver='anderson',tol=1e-20)
best=max(((root(sp.Rational(k,200)),sp.Rational(k,200)) for k in range(260,341,2)),key=lambda q:q[0]); print('   ',mp.nstr(best[0],15),best[1], float(best[1]))
print("== F. limits of the pointwise test")
for t in (sp.Rational(1,5),sp.Rational(16,81)):
    q=[v for v in sp.solve((2+r)*(1-r)-t,r) if v>0][0]; print('  (2+r)(1-r)=',t,' r=',q,sp.N(q,14))
print('  forms in the text:',sp.N((sp.sqrt(sp.Rational(41,5))-1)/2,14),sp.N((sp.sqrt(665)/9-1)/2,14))
for bb in (1,sp.Rational(3,2)):
    print('  M-2/(9d)=0 at b=',bb,':',[sp.N(v,14) for v in sp.solve((M-2/(9*d)).subs(b,bb),r) if v>0])
print('  pointwise Einstein data: Lambda - sqrt(8/9*16*Lambda/(1-r)) sign change at (2+r)(1-r) =',sp.Rational(8,9)*16/72)
print('  same data with the spin constant 9/2:  (2+r)(1-r) =',sp.Rational(9,2)*16/72,' -> r =',sp.N((sp.sqrt(5)-1)/2,14))
print("== G. index arithmetic for j=0")
rows=[]
for a in range(-200,201):
    if (a*(a-1))%32==0: rows.append((a,sp.Rational(21*a-9*a*a,4)))
rows.sort(key=lambda q:abs(q[1])); print('  j=0:',[(a,int(N)) for a,N in rows[:12]])
print('  i=j=0: a in',sp.solve(sp.Symbol('a')*(sp.Symbol('a')-1)))
print("== H. the example at r=1: r=1, Lambda=",72*3,' Ric=Lambda/9=',72*3/9,' R_g/4=',16*24/4,' x=Lambda/324=',sp.Rational(216,324),' m^2=-72x=',-72*sp.Rational(216,324),' H^2=24/3 -> -6H^2=',-6*8)
