"""Module: octonions and the Albert algebra in integer arithmetic.
Octonions by Cayley-Dickson doubling: (a,b)(c,d) = (ac - conj(d) b, d a + b conj(c)).
Basis of J: E1,E2,E3, then v12(e_k), v13(e_k), v23(e_k), k=0..7, where v_ij(u) has u at (i,j) and conj(u) at (j,i).
The Jordan product is u o v = (uv+vu)/2, so all structure constants of 2*(u o v) are integers."""
import numpy as np
def cd_mul(n):
    """structure constants m[i,j,k]: e_i e_j = sum_k m[i,j,k] e_k in dimension n=2^p"""
    if n==1: return np.ones((1,1,1),dtype=np.int64)
    h=n//2; m=cd_mul(h); c=np.ones(h,dtype=np.int64); c[1:]=-1
    M=np.zeros((n,n,n),dtype=np.int64)
    M[:h,:h,:h]=m                                             # a c
    # - conj(d) b : b=e_i(second), d=e_j(second)
    M[h:,h:,:h]=-np.einsum('jik,j->ijk',m,c)
    # d a : a=e_i(first), d=e_j(second)
    M[:h,h:,h:]=np.einsum('jik->ijk',m)
    # b conj(c) : b=e_i(second), c=e_j(first)
    M[h:,:h,h:]=np.einsum('ijk,j->ijk',m,c)
    return M
OM=cd_mul(8)
CONJ=np.ones(8,dtype=np.int64); CONJ[1:]=-1
def omul(a,b,OM=OM): return np.einsum('i,j,ijk->k',a,b,OM)
PAIRS=[(0,1),(0,2),(1,2)]
def idx(i,j,k): return 3+8*PAIRS.index((i,j))+k
def to_mat(x):
    """27-vector -> 3x3x8 array"""
    A=np.zeros((3,3,8),dtype=x.dtype)
    for i in range(3): A[i,i,0]=x[i]
    for (i,j) in PAIRS:
        A[i,j]=x[idx(i,j,0):idx(i,j,0)+8]; A[j,i]=A[i,j]*CONJ
    return A
def from_mat(A):
    x=np.zeros(27,dtype=A.dtype)
    for i in range(3):
        assert np.all(A[i,i,1:]==0) if A.dtype.kind=='i' else np.allclose(A[i,i,1:],0)
        x[i]=A[i,i,0]
    for (i,j) in PAIRS:
        d=A[j,i]-A[i,j]*CONJ
        assert np.all(d==0) if A.dtype.kind=='i' else np.allclose(d,0)
        x[idx(i,j,0):idx(i,j,0)+8]=A[i,j]
    return x
def matmul(A,B,OM=OM): return np.einsum('ija,jkb,abc->ikc',A,B,OM)
def build(OM=OM):
    """T[a,b,c] integer: 2*(b_a o b_b) = sum_c T[a,b,c] b_c"""
    I=np.eye(27,dtype=np.int64); T=np.zeros((27,27,27),dtype=np.int64)
    mats=[to_mat(I[a]) for a in range(27)]
    for a in range(27):
        for b in range(27):
            T[a,b]=from_mat(matmul(mats[a],mats[b],OM)+matmul(mats[b],mats[a],OM))
    return T
T=build()
def Lop(x,T=T):
    """matrix of 2 L_x (acts on column vectors)"""
    return np.einsum('a,abc->cb',x,T)
TR=np.zeros(27,dtype=np.int64); TR[:3]=1
# Gram matrix of the trace form <u,v> = tr(u o v): 1 on E_i, 2 on v_ij(e_k)
GRAM=np.array([1]*3+[2]*24)
