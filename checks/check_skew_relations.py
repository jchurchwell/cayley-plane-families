"""Appendix D: the antisymmetric channel relations and the trace identity on input 9 (FP64)."""
import numpy as np; np.set_printoptions(legacy='1.25')     # plain numbers in the printed output
import numpy as np, io, re
from fractions import Fraction as Fr
src=io.open('check_low_levels.py',encoding='utf-8').read()
i=src.index('# ---- T matrix');
import contextlib,io as _io
with contextlib.redirect_stdout(_io.StringIO()):
    exec('import numpy as np, itertools\nfrom gauge_hessian import *\n'+src[i:src.index("for d,nm in ((p16")])
W,UU=np.linalg.eigh(T+C2*1e-3); key=np.round(W,3); Pr={}
for kx in np.unique(key):
    s=UU[:,key==kx]; Pr[s.shape[1]]=s
def M(c):
    x=Pr[c].T@al                      # c x (a, 144)
    x=x.reshape(c,16,144); l=np.einsum('nae,ef->naf',x,p16); r=np.einsum('nae,ef->naf',x,p128)
    return np.einsum('nae,nbf->aebf',l,r,optimize=True)
m={c:M(c) for c in (9,36,84,126)}
def sym(q):
    X=sum(k*m[c] for c,k in q.items()); return np.abs(X+X.transpose(2,1,0,3)).max(), np.abs(X).max()
print('3 M36 - M84      : symmetric part, size',sym({36:3,84:-1}))
print('7 M9-4 M36-M126  : symmetric part, size',sym({9:7,36:-4,126:-1}))
print('single channel 36: symmetric part, size',sym({36:1}))
print('row Z: 352 z36+416*3 z36+448(7 z9-4 z36) =',448*7,'z9 +',352+416*3-448*4,'z36   (paper 3136, -192)')
E=Fr(200); print('skew trace on 9: lhs',8*(E+96)/9-8*(E-48)/9,' rhs',-Fr(1,36)*(8*16*(36-32-36)-128*(72-32-36)))
