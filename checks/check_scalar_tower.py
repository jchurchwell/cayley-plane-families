"""Appendix I: the coupled scalar block at the harmonic levels n=1, 2, 3 from explicit fields, compared with the formulas
and the lower bounds of the text (FP64). The exact blocks have no negative mode in the examples."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, scipy.sparse as sps, scipy.linalg as sl, itertools, csv, sys, time
exec(open('cayley_harmonics.py',encoding='utf8').read())
print=__builtins__.print if hasattr(__builtins__,'print') else __import__('builtins').print
T0=time.time()
pi=np.array(pairs); tw={t:k for k,t in enumerate(two)}; fo={t:k for k,t in enumerate(four)}; pk={t:k for k,t in enumerate(pairs)}
# F^{ab} as sparse list over a<b: F_ab,mn = 2 J
Fp=np.array([[2*J[k][i,j] for (i,j) in two] for k in range(36)])    # 36 x120
# Z: Y (a<b, i<j) -> (F^Y+Y^F)_{ab, ijkl} ordered symmetric (a<=b stored with weight)
def sg4(p):
    s=1
    for x in range(4):
        for y in range(x):
            if p[y]>p[x]: s=-s
    return s
wedge={}   # (k1,k2)->(four index, sign)
for k1,(i,j) in enumerate(two):
    for k2,(l,m) in enumerate(two):
        if len({i,j,l,m})==4:
            q=(i,j,l,m); o=np.argsort(q); wedge[k1,k2]=(fo[tuple(sorted(q))],sg4(tuple(np.argsort(o))))
def ent(a,b): return (pk[(a,b)],1) if a<b else ((pk[(b,a)],-1) if b<a else (None,0))
rows=[];cols=[];vals=[]
wk=[[(k2,)+wedge[k1,k2] for k2 in range(120) if (k1,k2) in wedge] for k1 in range(120)]
Fnz=[[(k,Fp[P,k]) for k in range(120) if abs(Fp[P,k])>1e-12] for P in range(36)]
for a in range(9):
    for b in range(a,9):
        wt=1. if a==b else np.sqrt(2.); r0=(a*9+b)*1820
        for c in range(9):
            P1,s1=ent(a,c); P2,s2_=ent(c,b)
            if not s1 or not s2_: continue
            # F_ac ^ Y_cb + Y_ac ^ F_cb
            for k1,fv in Fnz[P1]:
                for k2,ix,sg_ in wk[k1]: rows.append(r0+ix);cols.append(P2*120+k2);vals.append(wt*s1*s2_*fv*sg_)
            for k1,fv in Fnz[P2]:
                for k2,ix,sg_ in wk[k1]: rows.append(r0+ix);cols.append(P1*120+k2);vals.append(wt*s1*s2_*fv*sg_)   # two forms commute
Zm=sps.csr_matrix((vals,(rows,cols)),shape=(81*1820,4320)); del rows,cols,vals
Gv=0.5*(Zm@Fp.reshape(-1)); print('|F^F|^2 from sparse operator',Gv@Gv)
U=(Zm.T@Zm).tocsr(); print(' smallest eigenvalue of U on 4320 coordinates:',np.linalg.eigvalsh(U.toarray())[0],' (text: >=704)')
# S: <G, Y1^Y2 + Y2^Y1> bilinear on (a<b,i<j)
Gm=Gv.reshape(81,1820)
rows=[];cols=[];vals=[]
for a in range(9):
    for b in range(9):
        aa,bb=(a,b) if a<=b else (b,a); wt=1. if a==b else 1/np.sqrt(2.); g4=Gm[aa*9+bb]*wt
        for c in range(9):
            P1,s1=ent(a,c); P2,s2_=ent(c,b)
            if not s1 or not s2_: continue
            for k1 in range(120):
                for k2,ix,sg_ in wk[k1]:
                    if abs(g4[ix])>1e-12: rows.append(P1*120+k1);cols.append(P2*120+k2);vals.append(s1*s2_*sg_*g4[ix])
S=sps.csr_matrix((vals,(rows,cols)),shape=(4320,4320)); S=S+S.T; del rows,cols,vals
# W: vector -> quadratic of u^u in <F,u^u> and <G,{F,u^u}>:   (u^u)_{ab,ij}= sum_c u_ac,i u_cb,j - (i<->j)
Lq=(S@Fp.reshape(-1)).reshape(36,120)          # <G,F^W+W^F> = sum Lq W   (a<b,i<j)
def full9(M):  # 36x120 -> 9,9,16,16
    o=np.zeros((9,9,16,16))
    for k,(a,b) in enumerate(pairs):
        m=np.zeros((16,16)); m[i2[:,0],i2[:,1]]=M[k]; m-=m.T; o[a,b]=m; o[b,a]=-m
    return o
F9=full9(Fp); L9=full9(Lq)
# ordered sums: <F,W>_ordered-ab,i<j = sum_ab,ij (1/2) F W, W_ab,ij = 2 u_ac,i u_cb,j antisym -> F_ab,ij u_ac,i u_cb,j
def uu(M9,u): return float(np.einsum('abij,aciD,cbjD->',M9,u,u,optimize=True))
def forms(E,ops,hh,us):
    """2x static second variation for shape hh (unit) and one forms us (list, arrays a,b,i,D), ordinary and quartic endpoint. returns matrices over [h]+us"""
    Ys=[]
    for u in us:
        d=np.zeros((36,120,u.shape[-1]))
        for k,(a,b) in enumerate(pairs):
            for m_ in range(16):
                x=(ops[m_]@u[a,b].T).T      # nabla_m u_i
                for k2,(i,j) in enumerate(two):
                    if m_==i: d[k,k2]+=x[j]
                    elif m_==j: d[k,k2]-=x[i]
        Ys.append(d.reshape(4320,-1))
    nu=len(us); oM=np.zeros((nu+1,nu+1)); qM=oM.copy()
    Dh=None
    if hh is not None:
        Dh=np.zeros((36,120,hh.shape[-1]))
        for k,(a,b) in enumerate(pairs):
            f=F9[a,b]; t_=np.einsum('ikD,kj->ijD',hh,f); t_=t_-np.transpose(t_,(1,0,2)); Dh[k]=t_[i2[:,0],i2[:,1]]
        Dh=Dh.reshape(4320,-1)
        n=ip(hh,hh); oM[0,0]=(E-72)/4*n+1/16*2*ip(Dh,Dh); qM[0,0]=(E-72)/4*n+72/Q*ip(U@Dh,Dh)
    for i in range(nu):
        if Dh is not None:
            oM[0,i+1]=-2/16*2*ip(Dh,Ys[i]); qM[0,i+1]=-144/Q*ip(U@Dh,Ys[i])
        for j in range(i,nu):
            up,um=us[i]+us[j],us[i]-us[j]
            oM[i+1,j+1]=2/16*2*ip(Ys[i],Ys[j])+2/16*2*(uu(F9,up)-uu(F9,um))/4
            qM[i+1,j+1]=144/Q*(ip(U@Ys[i],Ys[j])+ip(S@Ys[i],Ys[j])+(uu(L9,up)-uu(L9,um))/4)   # <G,{F,W}> = (1/2) sum over ordered indices
    sy=lambda m: np.triu(m)+np.triu(m,1).T
    return sy(oM),sy(qM),Ys,Dh
def compress(arrs):
    M=np.concatenate([a.reshape(-1,a.shape[-1]) for a in arrs]); g_=M.T@M if M.shape[1]<4000 else None
    w_,v_=np.linalg.eigh(g_); return v_[:,w_>1e-9*w_.max()]
spin=lambda u: 0.25*np.einsum('abiD,abmk->imkD',u,np.einsum('amn,bnk->abmk',G,G),optimize=True)/4    # rho_S(u_i) I/4
def scalar_level(n):
    ops,f0,E=harmonic(n)
    df=np.array([o@f0 for o in ops]); Hs=np.array([[ops[j]@df[i] for i in range(16)] for j in range(16)])
    w=np.einsum('abki,kD->abiD',F9,df)
    out=dict(E=E)
    H0_=Hs+E/16*np.einsum('ij,D->ijD',np.eye(16),f0); c9=np.einsum('aij,ijD->aD',G,H0_)/16; h9=np.einsum('aD,aij->ijD',c9,G); h126=H0_-h9; n9,n126=ip(h9,h9),ip(h126,h126)
    # link: divergence of rho_S(w) and overlap with grad phi for phi=f I and phi=c9.Gamma
    rw=spin(w); print('  |rho_S(w)/4|^2/(36E)=',ip(rw,rw)/(36*E),end='');
    for nm,ph in (('phi=f I',np.einsum('mk,D->mkD',np.eye(16),f0)),('phi=9-part',np.einsum('aD,amk->mkD',c9,G))):
        gp=np.array([(o@ph.reshape(256,-1).T).T.reshape(ph.shape) for o in ops]); print('  <grad',nm,', rho_S(w)>=%.1e'%ip(gp,rw),' rough eigenvalue %.4f'%(ip(gp,gp)/ip(ph,ph)),end='')
    print()
    if n126<1e-9:
        o,q,_,_=forms(E,ops,None,[w]); print('  t^2 ordinary/formula',o[1,1]/(36*E*(E-56)),' quartic/formula',q[1,1]/(144*(n9/3+11*n126/42))); return out
    hh=h9*np.sqrt(n126/n9)-h126*np.sqrt(n9/n126); hh/=np.sqrt(ip(hh,hh))
    B=np.zeros((9,9,16,len(f0)))
    for m_ in range(16):
        x=(ops[m_]@hh.reshape(256,-1).T).T.reshape(hh.shape)  # nabla_m h_ji
        B+=np.einsum('jiD,abj->abiD',x,F9[:,:,m_,:])*-1
    v=B-w*ip(B,w)/ip(w,w); v/=np.sqrt(ip(v,v)/8)
    o,q,Ys,Dh=forms(E,ops,hh,[w,v])
    rv=spin(v);
    # quartic electric norm of v
    t3=0
    for c in range(0,len(f0),400):
        vv=v[...,c:c+400]
        for (p,q_,r_,g_) in ((0,1,2,1),):
            pass
        o_=np.zeros((9,9,len(three),vv.shape[-1]))
        for (p,q_,r_,g_) in ((0,1,2,1),(1,0,2,-1),(2,0,1,1)):
            o_+=g_*(np.einsum('acnD,cbn->abnD',vv[:,:,i3[:,p],:],F9[:,:,i3[:,q_],i3[:,r_]],optimize=True)+np.einsum('acn,cbnD->abnD',F9[:,:,i3[:,q_],i3[:,r_]],vv[:,:,i3[:,p],:],optimize=True))
        t3+=ip(o_,o_)
    elq=144/Q*t3
    Pv=144*(704*(E-46)-15840)/Q; Dv2=(144*3168/Q)**2*224*4/9*(E-48)*(n9+n126)/(16*n126); Dt2=(144*(1/2-5/28))**2*n9*n126/(n9+n126)
    print('  H9,H126 ratio to formulas',n9/(E*(E+96)/16),n126/(7*E*(E-48)/8))
    print('  ordinary: hh %.6f tt/36E(E-56) %.9f tv %.1e vv-(E-56) %.1e ht %.6f hv %.6f'%(o[0,0],o[1,1]/(36*E*(E-56)),o[1,2],o[2,2]-(E-56),o[0,1],o[0,2]))
    print('  quartic: hh %.6f (paper U %.6f) tt/formula %.9f tv %.1e vv/4 %.6f (paper P_v %.6f) ht^2 %.4f (D_t^2 %.4f) hv^2/4 %.6f (D_v^2 %.6f)'%(q[0,0],(E-72)/4+72*(n126/2+5*n9/28)/(n9+n126),q[1,1]/(144*(n9/3+11*n126/42)),q[1,2],q[2,2]/4,Pv,q[0,1]**2,Dt2,q[0,2]**2/4,Dv2))
    print('  electric norm of v: quartic/ordinary %.6f ; link |rho_S(v)/4|^2 = %.6f, overlap with w %.1e'%(elq,ip(rv,rv),ip(rv,rw)))
    out.update(o=o,q=q,elq=elq); return out
def full(o,g,r,eta,kap):
    d=1-g;E=o['E'];V=np.zeros((5,5));m=(1-r)*o['o']+r*o['q']
    V[0,0]=g*(90*E+1152+2304*r)+d*90*E+64*eta; V[0,1]=g*(288+144*r)*E; V[0,2]=d*216*E+4*eta*E
    V[1,1]=g*(1728*E+m[1,1]); V[1,4]=g*m[1,2]; V[4,4]=g*m[2,2]+kap; V[2,2]=d*36*E*(E-24)+4*eta*E*(E-36)
    k=(36*kap-1728*g*d)*E; V[1,1]+=k;V[2,2]+=k;V[1,2]-=k; V[3,3]=g*m[0,0]+d*E/4+eta; V[1,3]=g*m[0,1]; V[3,4]=g*m[0,2]
    # strain: |L_{p grad f} g - 2 b f g - h|^2 : h is orthogonal to the first two
    V=np.triu(V)+np.triu(V,1).T; K=np.zeros((5,5)); K[0,0]=90; K[0,1]=216*g; K[0,2]=216*d
    mm=np.array([g,d]); K[1:3,1:3]=np.triu(-864*np.outer(mm,mm)+36*E*np.diag(mm)); K=np.triu(K)+np.triu(K,1).T; K[3,3]=.25; K[4,4]=g*((1-r)+r*o['elq']); return V,K
if __name__=='__main__':
    res={}
    for n in (1,2,3):
        res[n]=scalar_level(n); print('   time %.0f s'%(time.time()-T0)); sys.stdout.flush()
    for lab,a in (('primary pair g=1/2 eta=18 r=0 kappa=1',(.5,0,18,1)),('g=1/2 eta=18 r=0 kappa=0',(.5,0,18,0)),('g=1/2 eta=18 r=1/2 kappa=1',(.5,.5,18,1)),('g=1/2 eta=10 r=0 kappa=1/10',(.5,0,10,.1))):
        for n in (2,3):
            V,K=full(res[n],*a); print(' E=%d'%res[n]['E'],lab,np.round(sl.eigh(V,K,eigvals_only=True),4))
    # exact threshold data with the two endpoint blocks
    for n in (2,3):
        o=res[n]; mn=1e9
        for g in np.linspace(.02,.98,25):
            for r in (0,1):
                V,K=full(o,g,r,0,0); mn=min(mn,sl.eigh(V,K,eigvals_only=True)[0])
        print(' E=%d lowest squared mass over 0.02<=gamma<=0.98, r=0 and 1, eta=kappa=0: %.4f'%(o['E'],mn))
