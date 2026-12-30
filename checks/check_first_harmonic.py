"""Appendix I: the matrix (I.3), Table 27, the thresholds, Figure 8 and the inequalities for the higher levels with their
shifted polynomials. Exact rationals, eigenvalues in FP64."""
import sympy as sp, numpy as np, scipy.linalg as sl
g,r,et,ka,E,y,b,t,p=sp.symbols('gamma r eta kappa E y b t p'); d=1-g; R=sp.Rational
def ok(n,c,x=''): print(('OK   ' if c else 'DIFF ')+n,x)
# blocks from c1 plus the pure gauge t^2 Hessian: r=0: 36E(E-56); r=1: 144(H9/3+11H126/42)
H9=E*(E+96)/16; H126=7*E*(E-48)/8; H0=sp.expand(H9+H126); ok('H0=15E^2/16-36E',sp.expand(H0-(15*E**2/16-36*E))==0)
C0=1728*E+36*E*(E-56); C1=1728*E+144*(H9/3+11*H126/42)
ok('C0=36E(E-8)',sp.expand(C0-36*E*(E-8))==0)
def L(E_,g_,r_,et_,ka_):
    d_=1-g_
    M=sp.zeros(3,3)
    M[0,0]=g_*(90*E_+1152+2304*r_)+d_*90*E_+64*et_
    M[0,1]=M[1,0]=g_*(288+144*r_)*E_
    M[1,1]=g_*((1-r_)*C0+r_*C1).subs(E,E_)
    M[0,2]=M[2,0]=d_*216*E_+4*et_*E_
    M[2,2]=d_*36*E_*(E_-24)+4*et_*E_*(E_-36)
    k=(36*ka_-1728*g_*d_)*E_
    M[1,1]+=k; M[2,2]+=k; M[1,2]-=k; M[2,1]-=k
    return M
def K(E_,g_):
    d_=1-g_; m=sp.Matrix([0,g_,d_]); M=sp.zeros(3,3)
    M[0,0]=90; M[0,1]=M[1,0]=216*g_; M[0,2]=M[2,0]=216*d_
    M+=-864*m*m.T; M[1,1]+=36*E_*g_; M[2,2]+=36*E_*d_
    return M
A=(L(sp.Integer(48),g,r,et,ka)/48).applyfunc(sp.expand)
Ap=sp.Matrix([[g*(114+48*r)+90*d+R(4,3)*et,g*(288+144*r),216*d+4*et],[g*(288+144*r),g*(1440+720*r),0],[216*d+4*et,0,864*d+48*et]])+(36*ka-1728*g*d)*sp.Matrix([[0,0,0],[0,1,-1],[0,-1,1]])
ok('(I.3)',(A-Ap).applyfunc(sp.expand)==sp.zeros(3,3))
h=R(1,2)
rows=[(h,18,0,0),(h,18,h,1),(h,10,0,R(1,10)),(h,10,0,12)]
paper=['2.148, 66.942, 170.910','13.245, 73.057, 179.698','-3.273, 61.241, 125.544','43.739, 61.243, 126.129']
def ev(E_,g_,r_,et_,ka_):
    return sl.eigh(np.array(L(sp.nsimplify(E_),g_,r_,et_,ka_).evalf(30).tolist(),float),np.array(K(sp.nsimplify(E_),g_).evalf(30).tolist(),float),eigvals_only=True)
print('Table 27 (FP64)')
for q,s in zip(rows,paper): print('  ',q,np.round(ev(48,q[0],q[2],q[1],q[3]),4),' paper',s)
for rr in (0,1):
    m=A.subs({g:h,et:18,ka:0,r:rr}); print(' minors r=',rr,[m[:k,:k].det() for k in (1,2,3)])
det=sp.factor(A.subs({g:h,et:10,r:0}).det()); print(' det(gamma=1/2,eta=10,r=0) =',det,' zero at',sp.solve(det,ka)[0],float(sp.solve(det,ka)[0]))
print(' inertia at kappa=0.1:',np.sign(ev(48,h,0,10,R(1,10))))
# uncorrected block positive for all 0<g<1, 0<=r<1, eta>=0
U=A.subs(ka,48*g*d)
print(' uncorrected minors: ',[sp.factor(sp.expand(U[:k,:k].det())) for k in (1,2)]); D3=sp.expand(U.det()); D3=sp.Poly(D3.subs(g,1/(1+sp.Symbol('q'))).together().as_numer_denom()[0],sp.Symbol('q'),r,et); print('  numerator of det with gamma=1/(1+q): all coefficients >0:',all(c>0 for c in D3.coeffs()),D3.as_expr())
# threshold kappa*(gamma, eta, r) from det=0 (linear in kappa)
kst=sp.factor(sp.solve(A.det(),ka)[0]); print(' kappa* =',kst)
print(' kappa*(1/2,10,0)=',kst.subs({g:h,et:10,r:0}),' kappa*(1/2,18,0)=',kst.subs({g:h,et:18,r:0}),' ~',float(kst.subs({g:h,et:18,r:0})))
et0=sp.solve(sp.numer(sp.together(kst.subs({g:h,r:0}))),et); print(' eta where kappa*=0 at gamma=1/2, r=0:',et0,[float(q) for q in et0])
print(' eta where kappa*=0 at gamma=1/2, r=1:',[sp.N(q) for q in sp.solve(sp.numer(sp.together(kst.subs({g:h,r:1}))),et)])
for gg in (R(1,4),h,R(3,4)): print('  gamma',gg,' eta (sigma/2 =',18*(1-gg),') kappa*=0 at eta =',[sp.N(q,6) for q in sp.solve(sp.numer(sp.together(kst.subs({g:gg,r:0}))),et)])

print('--- higher tower: shifted polynomials')
def pos(expr,name,start=104):
    n,dn=sp.together(expr).as_numer_denom(); n=sp.Poly(sp.expand(n.subs(E,start+y)),y); dn=sp.Poly(sp.expand(dn.subs(E,start+y)),y)
    if dn.eval(0)<0: n,dn=-n,-dn
    a=all(c>0 for c in n.all_coeffs()) and all(c>0 for c in dn.all_coeffs())
    print(('OK   ' if a else 'FAIL ')+name,' value at',start,':',sp.nsimplify(expr.subs(E,start)),'=',sp.N(expr.subs(E,start),8)); print('       numerator with E=%d+y:'%start,n.as_expr()); print('       denominator:',dn.as_expr()); return a
cP=36*(E-24)-R(216**2,90); pos(cP-1728,'c_P>1728')
h0=(E-72)*(E-24)/(4*(E-56)); pos(h0,'h0')
hs=lambda s:(E+2*s)/4-8*(E-36+s)/(E-56)
ok('h0 formula s=-4',sp.simplify(hs(-4)-h0)==0); ok('s=20 is (E-72)(E+24)/(4(E-56))',sp.simplify(hs(20)-(E-72)*(E+24)/(4*(E-56)))==0)
c0=36*(E-8)-288**2*E/(90*E+1152)-144*H0/(E*h0); pos(c0-1728,'c_0>1728')
ok('identity gt^2+dp^2-gd(t-p)^2=(gt+dp)^2',sp.expand(g*t**2+d*p**2-g*d*(t-p)**2-(g*t+d*p)**2)==0)
Q=1419264
Pv=144*(704*(E-46)-15840)/sp.Integer(Q); Us=(E-72)/4+72*(H126/2+5*H9/28)/H0
Dt2=(144*(R(1,2)-R(5,28)))**2*H9*H126/H0; Dv2=R(144*3168,Q)**2*224*R(4,9)*(E-48)*H0/(16*H126)
h1=sp.factor(sp.together(Us-Dv2/Pv)); A1=90+3456/E; m1=432/A1
c1=sp.together(1728+144/E*(H9/3+11*H126/42)-432**2/A1-Dt2/(E*h1))
pos(Pv,'P_v'); pos(h1,'h_1'); pos(c1,'c_1'); print(' c1(104) =',sp.N(c1.subs(E,104),8),' paper 1668.12;  c1(168) =',sp.N(c1.subs(E,168),8))
br=sp.Matrix([[c1+90*m1**2-1728,-216*m1+1728],[-216*m1+1728,cP+90*R(144,25)-1728]])
pos(sp.together(br[0,0]),'bracket leading minor'); pos(sp.together(br[1,1]),'bracket pp'); pos(sp.together(br.det()),'bracket determinant')
print(' bracket pp simplified:',sp.expand(br[1,1]))
# exact minimisation of two b squares
be=sp.symbols('beta'); m=sp.symbols('m1'); aA=sp.symbols('A1')
expr=g*aA*(be+m*t)**2+d*90*(be+R(12,5)*p)**2; bs=sp.solve(sp.diff(expr,be),be)[0]
ok('two b squares',sp.simplify(expr.subs(be,bs)-g*d*90*aA/(g*aA+90*d)*(m*t-R(12,5)*p)**2)==0)
print('--- the nonscalar levels E=156 and E=224')
def sh(E_,f,pp): return R(E_-72,4)+36*f*(1-R(6336,2464+pp))+R(90,7)*(1-f)*(1-R(19,6))
print(' E=156, f=5/8, p=1950:',sh(156,R(5,8),1950),'text 93477/123592 =',float(R(93477,123592)))
print(' E=224, p=1500: f=0',sh(224,0,1500),' f=1',sh(224,1,1500),float(sh(224,1,1500)))
import csv
with open('data/fig08_lowest_mass_vs_link.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['link_strength_kappa','lowest_squared_mass','second_squared_mass','third_squared_mass'])
    for i in range(0,81):
        kk=R(i,40); e=ev(48,h,0,10,kk); w.writerow([float(kk)]+['%.6f'%q for q in e])
with open('data/fig08_markers.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['label','link_strength_kappa','lowest_squared_mass'])
    e0=ev(48,h,0,10,0)[0]; w.writerow(['no link','0','%.6f'%e0]); w.writerow(['value quoted in the caption','0.1','%.6f'%ev(48,h,0,10,R(1,10))[0]]); w.writerow(['crossing 1984/2145','%.9f'%(1984/2145),'0']); w.writerow(['sufficient bound 48 gamma d',12,'%.6f'%ev(48,h,0,10,12)[0]]); w.writerow(['right end','2','%.6f'%ev(48,h,0,10,2)[0]])
print(open('data/fig08_markers.csv').read())
