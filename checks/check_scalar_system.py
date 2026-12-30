"""Table 8, Appendices I.3 and I.4: backgrounds, the (u,v,z) system and its agreement with (I.1), the 2x2 matrix, the
constraints of the canonical branch and the common reduction of the warp. Exact (SymPy)."""
import sympy as sp
E,l,c,tau,rho,u,v,z,a,b,t,p,g,r,eta,kap,x,th=sp.symbols('E ell c tau rho u v z a b t p gamma r eta kappa x theta')
d=1-g
S=sp.simplify; F=sp.factor
def show(n,ok,extra=''): print(('OK   ' if ok else 'DIFF ')+n,extra)

print('--- A. background of the trivial-bundle branch')
s,e_,L,dl,X=sp.symbols('sigma eta_ Lambda delta X')
# Einstein in 20 D, trace reversed: R_MN = K dP dP + g_MN*(2 Lbar + 2 U_P - tr(KB))/18
Lbar=sp.symbols('Lbar')
B=x; UP=s/2*16*x+e_/2*16*(x-1)**2
K=s+2*e_*(x-1)
ell=(2*Lbar+2*UP-16*K*x)/18
# internal: 36x = K x + ell
sol=sp.solve(sp.Eq(36*x,K*x+ell),Lbar)[0].subs({s:18,e_:18})
print(' Lbar(x) =',sp.expand(sol)); show('Lbar=486x-180x^2-144',sp.expand(sol-(486*x-180*x**2-144))==0)
lx=sp.factor((36*x-K*x).subs({s:18,e_:18})); print(' ell(x) =',lx); show('ell=x(54-36x)',sp.expand(lx-x*(54-36*x))==0)
V0=x**8*(Lbar-144*x+144*(x-1)**2)
# reduced potential from the action: e^{..}: -R/2 + Lbar + U_P, R=576x
Vred=x**8*(-288*x+Lbar+UP.subs({s:18,e_:18})); show('V0 formula',sp.expand(V0-Vred)==0)
m2=sp.diff(V0,x,2)*x**2/(36*4)/x**8*4/1
# kinetic: K=144 (d log L)^2/2 with x=1/L^2 -> d log L = -dx/(2x); m2 in Einstein frame = V''(phi); product units divide by x^8
m2=sp.diff(V0,x,2)*(2*x)**2/144/x**8
m2s=sp.factor(sp.simplify(m2.subs(Lbar,sol)))
print(' size mass^2 (product units) =',m2s); show('4x(20x-27)',sp.expand(m2s-4*x*(20*x-27))==0)
cc=2*18*x**2; show('-2l+2c/9 = 4x(20x-27)',sp.expand(-2*lx+2*cc/9-4*x*(20*x-27))==0)
show("V0''/(36 x^6)",sp.simplify(sp.diff(V0,x,2)/(36*x**6)-m2)==0)
for dd,xx in ((0,sp.Rational(9,4)),(sp.Rational(567,4),sp.Rational(3,2)),(sp.Rational(567,4),sp.Rational(6,5)),(144,sp.Rational(29,20))):
    print('  row delta',dd,'x',xx,'Lbar residual',(sol-sp.Rational(153,4)-dd).subs(x,xx),'ell',lx.subs(x,xx),'m2',m2s.subs(x,xx),' tau',(36*x-lx).subs(x,xx),' c',cc.subs(x,xx),' 2ell/3',2*lx.subs(x,xx)/3,' 48x',48*xx)
print(' both roots for each delta:',[ (dd,sp.solve(sol-sp.Rational(153,4)-dd,x)) for dd in (0,sp.Rational(567,4),144)])

print('--- B. gauge with pi present: constraints and the (u,v,z) system')
# div(Hess f) = (rho-E) df ; tr Hess f = -E f
H=16*u-E*v; aa=-H/4
mom=sp.expand((u+(rho-E)*v)-2*aa-2*tau*z)      # div q - 2 da = 2 tau pi
show('2 tau z = 9u+(rho-3E/2)v',sp.expand(mom+2*tau*z-(9*u+(rho-3*E/2)*v))==0)
V=v-2*z; HU=16*u-E*V; DU=u+(rho-E)*V
bu=(E-2*l+2*c)*u-2*c*HU/18; bv=(E-2*l+2*c)*v-4*c*z; bz=(E-2*l)*z+c/tau*DU
# (I.1) on q=u f g+V Hess f:  Delta_L commutes -> E ;  -(c/tau) L_D g = -(2c/tau) DU Hess f
show('(I.1) coefficient of g',sp.expand(bu-((E-2*l+2*c)*u-2*c*HU/18))==0)
show('(I.1) coefficient of Hess f',sp.simplify(bv-2*bz-((E-2*l+2*c)*V-2*c/tau*DU))==0)
trace=sp.simplify(16*bu-E*bv-((E-2*l)*H+4*c*HU/18)); show('external trace equation 4cH_U/18',trace==0)
cons=9*u+(rho-3*E/2)*v-2*tau*z
Lc=9*bu+(rho-3*E/2)*bv-2*tau*bz
res=sp.simplify(sp.expand(Lc.subs(z,sp.solve(cons,z)[0]).subs(rho,l+tau))); show('mixed constraint propagates (rho=l+tau)',res==0,str(res))
# independent derivation of the equations for u,v,z from Einstein + map in this gauge:
# (i) internal Ricci: (-box + Delta_L) q^g + L_{v} g = 2 delta(source_ij)
# source_ij = K_ab dP dP + L g ; delta B = x( L_pi g - q^g ) = -x U,  delta K=2 eta dB -> delta(K dPdP)= tau/x..
# = tau (L_pi g)_ij - c U_ij  (tau=xk, c=2 eta x^2) ; delta L = c H_U/18 ; L=l
# v_i = div q^g - 1/2 d(H+8a) with h_mu nu=2a g -> v_i=(div q^g -4da - dH/2)
vi=(u+(rho-E)*v)-4*aa-H/2      # times d_i f ; L_v g = 2 vi Hess f
# internal eq: -box u + E u (g) , -box v + E v + 2 vi (Hess) = 2[ tau*2z Hess - c(u g+V Hess) + l (u g + v Hess) + (c H_U/18) g ]
bu2=E*u-2*(-c*u+l*u+c*HU/18); bv2=E*v+2*vi-2*(2*tau*z-c*V+l*v)
show('box u from Einstein eq',sp.simplify(bu2-bu)==0);
bv2c=sp.simplify(sp.expand((bv2-bv).subs(z,sp.solve(cons,z)[0]).subs(rho,l+tau))); show('box v from Einstein eq + constraint',bv2c==0,str(bv2c))
# (ii) map equation:
print('--- C. two by two matrix')
CE=sp.Rational(15,16)*E-rho
M=(E-2*l+2*c)*sp.eye(2)-sp.diag(32*c/18,0)+2*c/tau*sp.Matrix([[E/16,-sp.sqrt(E*CE)/4],[-sp.sqrt(E*CE)/4,CE]])
# (I.1) in basis (f g, Hess f): matrix N acting on (u,V)
N=sp.Matrix([[sp.diff(bu.subs(v,X+2*z),w) for w in (u,X)],[sp.diff(sp.expand((bv-2*bz).subs(v,X+2*z)),w) for w in (u,X)]]).applyfunc(sp.simplify)
# orthonormal: e1=f g/4, e2=(Hess f + E f g/16)/sqrt(E CE);  |Hess0|^2=E(E-rho)-E^2/16 = E*CE
print(' |traceless Hess|^2 =',sp.factor(E*(E-rho)-E**2/16),' E*C_E=',sp.factor(E*CE))
q1=sp.Matrix([sp.Rational(1,4),0]); n2=sp.sqrt(E*CE); q2=sp.Matrix([E/16/n2,1/n2])
P=sp.Matrix.hstack(q1,q2); Mo=(P.inv()*N*P).applyfunc(sp.simplify)
show('2x2 matrix equals (I.1) in the orthonormal basis',(Mo-M).applyfunc(sp.simplify)==sp.zeros(2,2),'')
print('--- D. co-closed gradient sector')
E1=sp.symbols('E1');
m=E1-2*l+2*c+(c/tau)*(E1-2*rho); show('(E1-2l)(1+c/tau)',sp.simplify(m.subs(rho,l+tau)-(E1-2*l)*(1+c/tau))==0)
print('--- E. kernel of the change of variables')
# q^g=L_pi g: a=-(1/2)div pi ; div L_pi g = -Delta1 pi +2 rho pi + d div pi
print(' exact field: (3E-2l), co-closed: (E1-2l); at E=48x, E1=72x, l=36x-tau: ',sp.expand(3*48*x-2*(36*x-tau)),sp.expand(72*x-2*(36*x-tau)))

print('--- F. three-family branch: constraints and kinetic form')
f=sp.symbols
Mm=g*t+d*p
theta=(2*a+16*b)/E
mom=sp.expand(2*b+(72-2*E)*theta-2*a -72*theta); print(' left side minus 72 theta =',sp.simplify(mom)); show('-30b-6a',sp.simplify(mom+30*b+6*a)==0)
KK=2*a**2+(16*b**2-2*b*th*E+th**2*E*(E-36))+36*E*(g*(th+t)**2+d*(th+p)**2)
KK=sp.expand(KK.subs(th,theta)); KK=sp.expand(sp.simplify(KK.subs(a,-5*b-12*Mm)))
MM=sp.symbols('M')
target=90*b**2+432*b*Mm-864*Mm**2+36*E*(g*t**2+d*p**2)
show('K as printed',sp.simplify(KK-target)==0)
show('K completed square',sp.simplify(sp.expand(target-(90*(b+12*Mm/5)**2+36*(E-sp.Rational(192,5))*Mm**2+36*E*g*d*(t-p)**2)))==0)

print('--- G. static forms (second variation x 2) from the warped density')
ep=sp.symbols('ep')
def quad(expr,*vars_):  # coefficient of ep^2
    return sp.expand(sp.series(expr,ep,0,3).removeO().coeff(ep,2))
def lin(expr): return sp.expand(sp.series(expr,ep,0,2).removeO().coeff(ep,1))
grad=-E*(12*a**2+120*a*b+210*b**2)   # 2 x( -1/2 ) (12|dA|^2+120 dA.dB+210|dB|^2), integral |df|^2=E
w=lambda n,m: sp.exp(ep*(n*a+m*b))
# ordinary gauge system r=0 : 144 e^{4A+16B} (Lambda) + 144 e^{4A+12B}(1 -E t f/4*... )
# linear gauge variation of |F|^2 under Dw with trace Hess=-E f : each lower index contributes -E f t/16
def pot(r_):
    lam=72*(2+r_)
    q=lam*w(4,16)+144*(1-r_)*w(4,12)+72*r_*w(4,8)-288*w(4,14)
    Q=2*quad(q)
    l2=144*(1-r_)*(4*a+12*b)*(2*2*(-E/16)*t)+72*r_*(4*a+8*b)*(2*4*(-E/16)*t)
    return sp.expand(Q+2*l2+grad)
LFraw=pot(r)
sta=sp.solve(sp.diff(LFraw,a),a)[0]; print(' stationary warp, gauge system:',sp.factor(sta)); show('a=-5b-12t for every r',sp.simplify(sta+5*b+12*t)==0)
LF=sp.expand(LFraw.subs(a,sta)); print(' L_F without the pure t^2 gauge Hessian:',sp.collect(sp.expand(LF),[b,t]))
LPraw=grad-72*E*(4*a+14*b)*p+36*E*(E-72)*p**2
# derive cross term: 18 e^{4A+14B}(16+2 div pi)
qp=2*quad(288*w(4,14)-288*w(4,14)); cr=2*18*(4*a+14*b)*(-2*E*p); show('map cross term',sp.expand(cr+72*E*(4*a+14*b)*p)==0 and qp==0)
stp=sp.solve(sp.diff(LPraw,a),a)[0]; LP=sp.expand(LPraw.subs(a,stp)); print(' stationary warp, map system:',sp.factor(stp),' L_P =',LP)
show('L_P printed',sp.expand(LP-(90*E*b**2+432*E*b*p+36*E*(E-24)*p**2))==0)
# common system
full=g*LFraw+d*LPraw; stc=sp.solve(sp.diff(full,a),a)[0]; show('common warp = momentum constraint',sp.simplify(stc-(-5*b-12*Mm))==0)
diff=sp.factor(sp.simplify(full.subs(a,stc)-g*LF-d*LP)); print(' common minus separate =',diff); show('-1728 g d E (t-p)^2',sp.simplify(diff+1728*g*d*E*(t-p)**2)==0)
show('warp dependence -12E{..}',sp.simplify(full-(g*LF+d*LP)-(-12*E*(g*(a+5*b+12*t)**2+d*(a+5*b+12*p)**2)))==0)
strain=sp.expand(4*p**2*E*(E-36)+4*b**2*16+2*(2*p)*(-2*b)*(-E)); show('strain 4[16b^2+2Ebp+E(E-36)p^2]',sp.expand(strain-4*(16*b**2+2*E*b*p+E*(E-36)*p**2))==0)
# size mode: a=-8b homogeneous
hom=sp.expand((g*(2*quad(72*(2+r)*w(4,16)+144*(1-r)*w(4,12)+72*r*w(4,8)-288*w(4,14)))+eta*64*b**2).subs(a,-8*b)); kin=2*64*b**2+16*b**2
print(' size mass:',sp.factor(hom/kin)); show('8g(1+2r)+4eta/9',sp.simplify(hom/kin-(8*g*(1+2*r)+4*eta/9))==0)
