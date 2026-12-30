"""Appendix I: the curvature of the Cayley plane from nine real 16x16 Clifford matrices, its curvature operator, the
norms of F, F^F and of w, and the normalization of the spin action. Pointwise tensor algebra (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, itertools, math
np.set_printoptions(linewidth=160,suppress=True)
# real symmetric 16x16 gammas: 8 block-off-diagonal from octonion left multiplication built by Kronecker products
I=np.eye(2); X=np.array([[0,1],[1,0.]]); Z=np.diag([1.,-1]); e=np.array([[0,1],[-1,0.]])   # e antisymmetric
def kr(*a):
    m=np.eye(1)
    for q in a: m=np.kron(m,q)
    return m
# seven real antisymmetric 8x8 anticommuting matrices
L7=[kr(e,I,X)*1,kr(e,I,Z),kr(X,e,I),kr(Z,e,I),kr(I,X,e),kr(I,Z,e),kr(e,e,e)]
for i,j in itertools.product(range(7),repeat=2):
    assert np.allclose(L7[i]@L7[j]+L7[j]@L7[i],-2*(i==j)*np.eye(8)),(i,j)
G=[np.kron(e,m) for m in L7]          # antisym x antisym = symmetric, square +1
G+= [np.kron(X,np.eye(8)),np.kron(Z,np.eye(8))]
G=np.array(G)
for i,j in itertools.product(range(9),repeat=2):
    assert np.allclose(G[i]@G[j]+G[j]@G[i],2*(i==j)*np.eye(16)); assert np.allclose(G[i],G[i].T)
pairs=list(itertools.combinations(range(9),2))
J=np.array([G[a]@G[b] for a,b in pairs])      # 36 antisymmetric
R=np.einsum('pmn,pkl->mnkl',J,J)               # R_mnkl, sectional K(m,n)=R_mnmn
Ric=np.einsum('mnml->nl',R); print('Ric = 36 g:',np.allclose(Ric,36*np.eye(16)))
print('first Bianchi:',np.allclose(R+np.transpose(R,(0,2,3,1))+np.transpose(R,(0,3,1,2)),0))
rng=np.random.default_rng(1); ks=[]
for _ in range(4000):
    q,_r=np.linalg.qr(rng.normal(size=(16,2))); ks.append(np.einsum('mnkl,m,n,k,l',R,q[:,0],q[:,1],q[:,0],q[:,1]))
ks=np.array(ks); print('sectional curvatures of 4000 random planes: min %.3f max %.3f'%(ks.min(),ks.max()),' 16 coordinate values:',sorted(set(np.round(np.einsum('mnmn->mn',R)[0],6))))
print('|Riem|^2 =',np.sum(R**2),' bivector operator eigenvalues (8 P36):',sorted(set(np.round(np.linalg.eigvalsh(np.array([[R[a,b,c,d_] for c,d_ in itertools.combinations(range(16),2)] for a,b in itertools.combinations(range(16),2)])),6))))
# R on symmetric tensors (R q)_ij=R_ikjl q_kl
sym=[(i,j) for i in range(16) for j in range(i,16)]
Rop=lambda q: np.einsum('ikjl,kl->ij',R,q)
def rs(n):
    a=rng.normal(size=(16,16)); a=(a+a.T)/2; a-=np.trace(a)/16*np.eye(16)
    c=np.einsum('aij,ij->a',G,a)/16; s9=np.einsum('a,aij->ij',c,G); return s9,a-s9
s9,s126=rs(0)
print('curvature operator on 9:',np.round((Rop(s9)*s9).sum()/(s9**2).sum(),6),np.allclose(Rop(s9),20*s9),' on 126:',np.allclose(Rop(s126),-4*s126),' on g:',np.allclose(Rop(np.eye(16)),36*np.eye(16)))
# vector-valued curvature F^{ab}=2 Gamma_a Gamma_b (spin rep: (1/2) sum_{a<b} F^{ab} G_ab reproduces R)
F=np.zeros((9,9,16,16))
for k,(a,b) in enumerate(pairs): F[a,b]=2*J[k]; F[b,a]=-2*J[k]
two=list(itertools.combinations(range(16),2)); three=list(itertools.combinations(range(16),3)); four=list(itertools.combinations(range(16),4))
i2=np.array(two); i3=np.array(three); i4=np.array(four)
def n2(f): return (f[:,:,i2[:,0],i2[:,1]]**2).sum()
print('|F|^2 =',n2(F))
# wedge product of matrix-valued two forms  (A^B)_{ijkl}= sum over splittings
def w22(A,B):
    out=np.zeros((9,9,len(four)))
    for (p,q,r,s,sg) in ((0,1,2,3,1),(0,2,1,3,-1),(0,3,1,2,1),(1,2,0,3,1),(1,3,0,2,-1),(2,3,0,1,1)):
        out+=sg*np.einsum('acn,cbn->abn',A[:,:,i4[:,p],i4[:,q]],B[:,:,i4[:,r],i4[:,s]])
    return out
def w12(u,B,order=1):  # u:(9,9,16)
    out=np.zeros((9,9,len(three)))
    for (p,q,r,sg) in ((0,1,2,1),(1,0,2,-1),(2,0,1,1)):
        if order==1: out+=sg*np.einsum('acn,cbn->abn',u[:,:,i3[:,p]],B[:,:,i3[:,q],i3[:,r]])
        else: out+=sg*np.einsum('acn,cbn->abn',B[:,:,i3[:,q],i3[:,r]],u[:,:,i3[:,p]])
    return out
def w11(u,v): return np.einsum('aci,cbj->abij',u,v)-np.einsum('acj,cbi->abij',u,v)
GG=w22(F,F); Q=(GG**2).sum(); print('|F^F|^2 =',Q,' symmetric matrix:',np.allclose(GG,np.transpose(GG,(1,0,2))),' trace zero:',np.allclose(np.einsum('aan->n',GG),0))
# electric pairing of w=i_X F, |X|=1
Xv=rng.normal(size=16); Xv/=np.linalg.norm(Xv); w=np.einsum('m,abmi->abi',Xv,F)
print('ordinary electric norm (1/8)|w|^2 =',(w**2).sum()/8,'  quartic electric norm 144|w^F+F^w|^2/Q =',144*((w12(w,F)+w12(w,F,2))**2).sum()/Q,'   (text: 36)')
# spin action of w on I16/4: sum_i |rho_S(w_i)/4|^2 , rho_S(w_i)= (1/4) w_i^{ab} Gamma_ab
rho=0.25*np.einsum('abi,amn,bnk->imk',w,G,G); print('|rho_S(w)/4|^2 =',(rho**2).sum()/16,' (text: 36);  trace of each spin matrix:',np.abs(np.trace(rho,axis1=1,axis2=2)).max())
print('  spin trace / vector trace =',(rho**2).sum()/(w**2).sum(),'(text: 2)')
# derivation action of symmetric H on forms:  (D_H F)_ij = H_ik F_kj + H_jk F_ik
D=lambda H,f: np.einsum('ik,abkj->abij',H,f)+np.einsum('jk,abik->abij',H,f)
Dg=lambda H: w22(D(H,F),F)+w22(F,D(H,F))
one=[('trace g/4',np.eye(16)/4),('type 9',s9/np.sqrt((s9**2).sum())),('type 126',s126/np.sqrt((s126**2).sum()))]
print('unit tensor      |D_h F|^2/|F|^2   |D_h(F^F)|^2/Q   quartic pure gauge form   ordinary pure gauge')
res={}
for n,H in one:
    y=D(H,F); z1=w22(y,F)+w22(F,y); z2=w22(y,y)
    qf=72/Q*2*((z1**2).sum()+2*(GG*z2).sum()); of=2/16*n2(y); res[n]=(qf,of)
    print('  %-10s %14.8f %16.8f %18.6f %18.6f'%(n,n2(y)/n2(F),(z1**2).sum()/Q,qf,of))
# w^w terms per unit |grad f|^2
ww=w11(w,w)/1.0; wwm=ww  # (w^w)_{ij}=w_i w_j-w_j w_i
o_w=2/16*2*(F[:,:,i2[:,0],i2[:,1]]*wwm[:,:,i2[:,0],i2[:,1]]).sum(); q_w=72/Q*2*2*(GG*(w22(F,wwm)+w22(wwm,F))).sum()
print('w^w terms per |grad f|^2: ordinary',o_w,' quartic',q_w,'(sign of w^w relative to Dw fixed by F -> F + Dw + w^w with F=dA+A^A)')
E=np.array([48.,104,168,240,320]); H9=E*(E+96)/16; H126=7*E*(E-48)/8; Ht=E**2/16
for lab,k,tgt in (('ordinary',1,36*E*(E-56)),('quartic',0,144*(H9/3+11*H126/42))):
    base=res['trace g/4'][k]*Ht+res['type 9'][k]*H9+res['type 126'][k]*H126
    for sg in (1,-1):
        print(' t^2 pure gauge',lab,'sign',sg,(base+sg*(o_w if k else q_w)*E)/tgt)
