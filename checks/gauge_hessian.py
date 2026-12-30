"""Table 20: masses of the nine extra gauge directions in the background A_p for 0<=r<1, from first principles (FP64).
The second variation of a|F|^2+b|F^F|^2 is formed as explicit tensors from nine Clifford matrices. Sections of a
homogeneous bundle on F4/Spin(9) are evaluated on the highest weight vector with the Iwasawa decomposition, so covariant
derivatives become matrices linear in the first doubled weight mu = t-11. No Casimir recoupling enters."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import itertools, sys
import numpy as np
np.set_printoptions(linewidth=170, precision=10, suppress=True)
# nine real symmetric anticommuting 16x16 matrices
s0=np.eye(2); sx=np.array([[0,1.],[1,0]]); sz=np.diag([1.,-1]); e=np.array([[0,1.],[-1,0]])
def kr(*m):
    o=np.eye(1)
    for x in m: o=np.kron(o,x)
    return o
# seven real antisymmetric 8x8 anticommuting
L=[kr(e,sx,s0),kr(e,sz,s0),kr(s0,e,sx),kr(s0,e,sz),kr(sx,s0,e),kr(sz,s0,e),kr(e,e,e)]
for i in range(7):
    for j in range(7): assert np.allclose(L[i]@L[j]+L[j]@L[i],-2*(i==j)*np.eye(8))
P=[np.kron(e,l) for l in L]+[np.kron(sx,np.eye(8)),np.kron(sz,np.eye(8))]
for i in range(9):
    assert np.allclose(P[i],P[i].T)
    for j in range(9): assert np.allclose(P[i]@P[j]+P[j]@P[i],2*(i==j)*np.eye(16))
pairs=list(itertools.combinations(range(9),2))
# F4 = so(9)+16. L_ij on the 9: E_ij-E_ji =: V ; on the 16: s*P_iP_j/2 ; bracket [e_a,e_b] = kappa sum_{i<j}(P_iP_j)_ab L_ij
def V9(i,j):
    m=np.zeros((9,9)); m[i,j]=1; m[j,i]=-1; return m
V=[V9(i,j) for i,j in pairs]; PP=[P[i]@P[j] for i,j in pairs]
# spin action sign: require [S_ij, P_k] = -(V_ij P)_k i.e. intertwining: S P_k - P_k S = sum_l P_l (V_ij)_lk
for sg in (1,-1):
    if all(np.allclose(sg/2*PP[n]@P[k]-P[k]@(sg/2*PP[n]), sum(P[l]*V[n][l,k] for l in range(9))) for n in range(36) for k in range(9)): S=[sg/2*p for p in PP]; sgn=sg
print('spin sign',sgn)
# Jacobi on three e's: [[e_a,e_b],e_c]+cyc=0 with [L,e_c]=S(L)_{dc}e_d
Rt=np.einsum('nab,ndc->abcd...'.replace('...',''),np.array(PP),np.array(S))   # [ [ea,eb],ec ]_d / kappa
print('Jacobi defect',np.abs(Rt+Rt.transpose(1,2,0,3)*0+np.einsum('bcad->abcd',Rt)+np.einsum('cabd->abcd',Rt)).max())
# Ric: with nabla-curvature R(a,b)=-ad[ea,eb]; Ric_bc = sum_a <R(a,b)c,a>
for kap in (2,-2):
    ric=np.einsum('abca->bc',-kap*Rt)
    print('kappa',kap,'Ric',ric[0,0], 'offdiag',np.abs(ric-ric[0,0]*np.eye(16)).max())
    if ric[0,0]>0: K0=kap
kappa=K0
# curvature of the canonical connection on a bundle with action tau: F_ab = -tau([ea,eb])
F0=-kappa*np.einsum('nab,nij->abij',np.array(PP),np.array(V))
two=list(itertools.combinations(range(16),2)); four=list(itertools.combinations(range(16),4)); three=list(itertools.combinations(range(16),3))
print('|F0|^2 =',sum((F0[a,b]**2).sum() for a,b in two),'(paper 2304)')
def wedge22(A,B):  # (A^B)_{abcd}, matrix valued 2-forms given as arrays [a,b,...]
    a,b,c,d=np.array(four).T
    m=lambda x,y: np.einsum('nij,njk->nik',x,y)
    return m(A[a,b],B[c,d])-m(A[a,c],B[b,d])+m(A[a,d],B[b,c])+m(A[c,d],B[a,b])-m(A[b,d],B[a,c])+m(A[b,c],B[a,d])
G0=wedge22(F0,F0); print('|F0^F0|^2 =',(G0**2).sum(),'(paper 1419264)')
# ---- second variation per off-diagonal column: a(|Y|^2-<F0,W>)+b(|F0^Y|^2-<G0,F0^W+W^F0+Y^Y^T>), Y=Dv, W=v^v^T
i2={p:n for n,p in enumerate(two)}
nY=120*9
def eps(p,q): # two-form split sign for a<b<c<d
    pass
# matrix of Y -> F0^Y (1820*9 x 1080)
Z2=np.zeros((1820,9,120,9))
M4=np.zeros((120,9,120,9))   # quadratic form <G0,Y^Y^T>
for n,(a,b,c,d) in enumerate(four):
    for (p,q,sg) in (((a,b),(c,d),1),((a,c),(b,d),-1),((a,d),(b,c),1),((c,d),(a,b),1),((b,d),(a,c),-1),((b,c),(a,d),1)):
        Z2[n,:,i2[q],:]+=sg*F0[p[0],p[1]]
        # (Y^Y^T)_ij = sg Y_p,i Y_q,j
        M4[i2[p],:,i2[q],:]+=sg*G0[n]
Z2=Z2.reshape(1820*9,1080); M4=M4.reshape(1080,1080); M4=(M4+M4.T)/2
QY2=np.eye(1080); QY4=Z2.T@Z2-M4
# N: -<F0,W>, -<G0,F0^W+W^F0>, W_ab,ij=v_ai v_bj - v_bi v_aj ; <F0,W>=sum_{a<b} = sum_{a,b} F0_ab,ij v_ai v_bj
N2=-np.einsum('abij->aibj',F0).reshape(144,144); N2=(N2+N2.T)/2
H=np.zeros((16,16,9,9))   # <G0,F0^W+W^F0> = sum_{a<b} <H_ab, W_ab>
for n,(a,b,c,d) in enumerate(four):
    for (p,q,sg) in (((a,b),(c,d),1),((a,c),(b,d),-1),((a,d),(b,c),1),((c,d),(a,b),1),((b,d),(a,c),-1),((b,c),(a,d),1)):
        h=sg*(F0[p[0],p[1]].T@G0[n]+G0[n]@F0[p[0],p[1]].T)   # <G,F W>+<G,W F>
        H[q[0],q[1]]+=h; H[q[1],q[0]]-=h
N4=-np.einsum('abij->aibj',H).reshape(144,144); N4=(N4+N4.T)/2
# kinetic matrices
Z1=np.zeros((560,9,16,9))
for n,(a,b,c) in enumerate(three):
    Z1[n,:,c,:]+=F0[a,b]; Z1[n,:,b,:]-=F0[a,c]; Z1[n,:,a,:]+=F0[b,c]
Z1=Z1.reshape(5040,144); K4=Z1.T@Z1
ev,ct=np.unique(np.round(np.linalg.eigvalsh(K4),8),return_counts=True); print('Z1*Z1 eigenvalues',dict(zip(ev,ct)),'(paper 448 on 16, 196 on 128)')
Z0=sum(F0[a,b].T@F0[a,b] for a,b in two); print('Z0*Z0 = ',Z0[0,0],'I:',np.allclose(Z0,256*np.eye(9)))
# ---- Iwasawa: rates of ad(e_0), derivative rule
ad0=np.array([[0.]*16]*16)
# [e0,ea]=kappa sum PP_0a L ; choose basis where e_0 unit vector 0
Kgen=lambda a: kappa*np.array([PP[n][0,a] for n in range(36)])   # coefficients of k_a=[e0,ea] in L_ij
spin=np.array(S); vec=np.array(V)
R0=np.array([-(np.einsum('n,nij->ij',Kgen(a),spin)[:,0]) for a in range(16)]).T   # [e0,[e0,ea]] = -[k_a,e0]= -S(k_a)e0
rates2=-np.diag(R0); assert np.allclose(R0,np.diag(np.diag(R0))); rate=np.sqrt(rates2); print('rates',rate,' sum',rate.sum(),'(22)')
kT=[np.einsum('n,nij->ij',Kgen(a),spin) for a in range(16)]; kV=[np.einsum('n,nij->ij',Kgen(a),vec) for a in range(16)]
E9=np.eye(9); E16=np.eye(16)
def Dp(tau,mu):
    """nabla' for a bundle with k-action list tau[a]: psi -> array [a] ; nabla = i nabla'"""
    n=tau[1].shape[0]
    return [(-mu*np.eye(n) if a==0 else -(1/rate[a])*tau[a]) for a in range(16)]
tau1=[np.kron(kT[a],E9)+np.kron(E16,kV[a]) for a in range(16)]                 # T x 9
tau0=kV
# two-tensor bundle T x T x 9: act on array [b,c,i]
def nab2(a,Z,mu):   # Z shape [b,c,i,cols]
    if a==0: return -mu*Z
    return -(1/rate[a])*(np.einsum('bd,dcin->bcin',kT[a],Z)+np.einsum('cd,bdin->bcin',kT[a],Z)+np.einsum('ij,bcjn->bcin',kV[a],Z))
I0=np.array([p[0] for p in two]); I1=np.array([p[1] for p in two])
def hess(mu,Q,N,cols=np.eye(144)):
    d=Dp(tau1,mu); g=np.array([d[a]@cols for a in range(16)]).reshape(16,16,9,-1)     # nabla'_a v_b
    Y=g-g.transpose(1,0,2,3); y=Y[I0,I1].reshape(1080,-1); z=(Q@y).reshape(120,9,-1)
    Z=np.zeros((16,16,9,z.shape[-1])); Z[I0,I1]=z; Z[I1,I0]=-z
    out=np.zeros((16,9,z.shape[-1]))
    for a in range(16): out+=nab2(a,Z,mu)[a]
    return out.reshape(144,-1)+N@cols
def scal(mu,Kin):   # D*KD on 9-valued functions
    d=Dp(tau0,mu); g=np.array(d).reshape(144,9); z=Kin@g; dd=Dp(tau1,mu)
    out=np.zeros((9,9))
    for a in range(16): out+=(dd[a]@z).reshape(16,9,9)[a]
    return out
# formulas of Table 20
def En(t,tail): return t*t+sum((x+y)**2 for x,y in zip(tail,(5,3,1)))-156
def table20(t,a,b):
    u=a+448*b; v=a+196*b; o={}
    f=lambda E:(E+96)/9; l=lambda E:8*(E-48)/9; U=lambda E:(a+224*b)*E-32*a-3584*b
    E=En(t,(0,0,0)); o['A']=((a+392*b)*(l(E)/u+f(E)/v),1); o['V']=(U(E)/(a+256*b),1)
    E=En(t,(1,1,1)); o['W']=(U(E)/(a+256*b),8)
    m=((a*a+604*a*b+78512*b*b)*E-32*a*a-16320*a*b-1189888*b*b)/(u*v)
    p=U(E)*((a*a+536*a*b+61152*b*b)*E-32*a*a-14720*a*b-852992*b*b)/(v*v*u); q=np.sqrt(m*m-p); o['C+']=(m+q,8); o['C-']=(m-q,8)
    E=En(t,(2,0,0)); x=(a*(E-32)+64*b*(19*E-444)/3)/u; y=(a*(E-32)+128*b*(4*E-33)/3)/v; oo=512*b*b*(E*E-72**2)/(9*u*v)
    q=np.sqrt((x-y)**2/4+oo); o['B+']=((x+y)/2+q,7); o['B-']=((x+y)/2-q,7); o['x72']=(x,0)
    E=En(t,(2,2,0)); o['D']=((a*(E-32)+32*b*(5*E-68))/v,21)
    E=En(t,(3,1,1)); o['E']=((a*(E-32)+4*b*(43*E-376))/v,48)
    E=En(t,(2,2,2)); o['F']=((a*(E-32)+56*b*(3*E-32))/v,35)
    return o
if __name__=='__main__':
    worst=0
    for t in (15.,16.,17.,19.,23.,30.5):
        for r in (0.,2/15,1/2,2/3,9/10,0.99,1.0):
            a=1-r; b=r/1232; Kin=a*np.eye(144)+b*K4
            Hs=hess(t-11,a*QY2+b*QY4,a*N2+b*N4)
            ev=np.linalg.eigvals(np.linalg.solve(Kin,Hs)); assert np.abs(ev.imag).max()<1e-4*max(1,abs(ev).max()); ev=np.sort(ev.real)
            pp=table20(t,a,b); want=np.sort([0.]*9+sum([[pp[k][0]]*pp[k][1] for k in ('A','B+','B-','C+','C-','D','E','F')],[]))
            vv=np.sort(np.linalg.eigvals(scal(t-11,Kin)).real)/(a+256*b); wv=np.sort([pp['V'][0]]+[pp['W'][0]]*8)
            e1=np.abs(ev-want).max()/want.max(); e2=np.abs(vv-wv).max()/wv.max(); worst=max(worst,e1,e2)
            if t in (15.,16.,23.) and r in (0.,2/15,0.9): print('t=%g r=%.4f scalars rel.dev %.1e vectors %.1e'%(t,r,e1,e2),{k:round(pp[k][0],6) for k in ('A','B+','B-','C+','C-','D','E','F','V','W')})
    print('largest relative deviation, 42 cases:',worst)
