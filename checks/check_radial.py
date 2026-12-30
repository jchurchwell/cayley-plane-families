"""Section 29: a potential that depends on the length of the field alone.  python -B check_radial.py
Exact check of the summed second variation, of the constraints and of the kinetic sum (sympy), and a numerical check of the
formula on a product of two 8-spheres in 18 dimensions (FP64, numpy). Also the margins of the example with 27 scalars."""
import numpy as np, sympy as sp
from numpy.polynomial.legendre import leggauss
R=sp.Rational
results=[]
def ok(n,c): results.append(bool(c)); print(('ok   ' if c else 'FAIL ')+n)
u,m,b,t,f,G2=sp.symbols('u m b t f G2'); c=R(12,5)
# action: F, field equation
s=sp.symbols('s',positive=True)
F=504*((13+s)/14)**8-216
ok('F,F1,F2 at 1 = 288,288,144',[F.subs(s,1),F.diff(s).subs(s,1),F.diff(s,2).subs(s,1)]==[288,288,144])
# conformal curvature coefficient, n=16: sqrt(g)R -> e^{14p}(R-30 lap p-210|dp|^2); by parts +30*14
ok('conformal coefficient 105',R(30*14-210,2)==105)
l=-u*f*t-u*(1-u*f**2)*t**2/2
I=sp.exp(16*b*f*t)*F.subs(s,sp.exp(2*l-2*b*f*t))-sp.exp(14*b*f*t)*(288+105*b**2*t**2*G2)
I2=sp.expand(I.diff(t,2).subs(t,0))
P=sp.Poly(I2,f,G2)
tot=0
for (i,j),k in P.terms():
    tot+=k*{(0,0):m,(2,0):1/u,(0,1):16}[(i,j)]
claim=-576*((m-17)*u+(u-c)*(13*u+c)/u)
ok('equation (4)',sp.simplify(tot.subs(b,-c)-claim)==0)
# is b=-12/5 forced by the constraints?
w=sp.symbols('w'); lam=16*u
sol=sp.solve([32*b-2*w*lam,2*b+2*w*(36-lam)-72*(1+w)],[b,w],dict=True)
ok('constraints force b=-12/5, w=-12/(5u)',sol[0][b]==-c and sp.simplify(sol[0][w]+c/u)==0)
w0=-c/u; hess2=16*(16*u-36)
q2=4*(16*c**2/u+2*(-c)*w0*(-16)+w0**2*hess2)
K=sp.simplify(q2/4+36*(1+w0)**2*16+R(504,13)*(m-17))
ok('kinetic sum',sp.simplify(K-(576*(u-c)/u+R(504,13)*(m-17)))==0)
ok('Cayley bound -91728/2095',(claim/K).subs({u:3,m:26})==-R(91728,2095))
ok('Grassmannian bound -40872/785',(claim/K).subs({u:R(18,5),m:27})==-R(40872,785))
# classification numbers
h=sp.symbols('h'); ok('Hessian roots 3,-6',set(sp.solve(2*h**2+6*h-36,h))=={3,-6})
# 27-component example
be,ep=20736,100; la,nu=R(288,5),R(144,5)
ok('margins',be-288*la==R(20736,5) and be-36*la-R(3636,23)*nu==R(1622592,115))
A=R(9,10)*be;B0=R(5184,5);wv=R(ep**2)/(2*A); loss=R(5,18)*wv+(B0+wv)**2/A
ok(f'loss {float(loss):.3f} < 58 < T-216 = {float(504*R(13,14)**8-216):.3f}',loss<58<504*R(13,14)**8-216)
# numerical test: X = S8 x S8, Ric=36 on each factor, in R^18
rho=np.sqrt(7/36); U=1/(2*rho**2); mm=18; bb=-2.4
x,W=leggauss(200); wt=W*(1-x**2)**3; wt/=wt.sum()
def flow(q,T):   # exact flow of v-u f q on the sphere of radius 1/sqrt(U), axis 0; integrated by RK4, no closed form used
    v=np.zeros_like(q); v[0]=1; n=200; dt=T/n
    g=lambda y: v-U*y[0]*y
    for _ in range(n):
        k1=g(q);k2=g(q+dt/2*k1);k3=g(q+dt/2*k2);k4=g(q+dt*k3); q=q+dt/6*(k1+2*k2+2*k3+k4)
    return q
def Q(p): # p: (theta, one angle on S7, one angle on second S8), reduced coordinates; other angles equal by symmetry
    th,a,e=p; return np.array([rho*np.cos(th),rho*np.sin(th)*np.cos(a),rho*np.sin(th)*np.sin(a),rho*np.cos(e),rho*np.sin(e)])
def strains(th,T,d=1e-5):
    p=np.array([th,.7,.3]); out=[]
    for i,scale in enumerate([rho,rho*np.sin(th),rho]):
        dp=np.zeros(3);dp[i]=d
        D=(flow(Q(p+dp),T)-flow(Q(p-dp),T))/(2*d)/scale; out.append(D@D)
    return out   # squared stretches: 1 direction, 7 directions, 8 directions
def energy(T):
    tot=0
    for xi,wi in zip(x,wt):
        th=np.arccos(xi); fv=rho*xi; g2=(1-xi**2)
        s1,s7,s8=strains(th,T); e=np.exp(-2*bb*fv*T)
        D=np.sqrt((1+s1*e/13)*(1+s7*e/13)**7*(1+s8*e/13)**8)
        Uu=504*(13/14)**8*D-216
        tot+=wi*(np.exp(16*bb*fv*T)*Uu-np.exp(14*bb*fv*T)*(288+105*bb**2*T**2*g2))
    return tot
pred=float(claim.subs({u:R(18,7),m:18}))
for h_ in (.04,.02,.01):
    e0,e1,e2,e3,e4=[energy(k*h_) for k in(-2,-1,0,1,2)]
    per=(-e0+16*e1-30*e2+16*e3-e4)/(12*h_**2)
    print(f'S8xS8 step {h_}: E(0) {e2:.1e}, first derivative {(e3-e1)/(2*h_):.1e}; sum over 18 axes {18*per:.4f}, formula {pred:.4f}, difference {18*per-pred:.4f}')
ok('S8xS8 agrees to 2e-5',abs(18*per/pred-1)<2e-5)
print('PASS' if all(results) else 'FAIL'); raise SystemExit(not all(results))
