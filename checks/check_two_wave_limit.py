"""Two waves with the star rule (Appendix J.3): U, D, E = alpha A + beta S A S with one complex A, S = diag(1, 1, -1), complex alpha, beta.
python -B check_two_wave_limit.py      a few seconds
1 the inequalities of the proof at the input values, and with interval arithmetic for a box of 1 percent around them
2 random inputs drawn with the published errors   3 random matrices that obey the rule must never be excluded   4 the best fits found
Needs numpy, scipy and mpmath. Inputs and errors: arXiv:1612.04329, Table 3 (masses in GeV at 2e16 GeV)."""
import sys, numpy as np
from mpmath import iv, mpf
iv.dps = 30
names = 't c u b s d tau mu e Vus Vcb Vub delta'.split()
C = np.array([74.51, .238, .000442, .994, .02158, .00114, 1.68923, .0993658, .000470692, .2254, .04856, .0042, 1.207])
SIG = np.array([.65, .007, .000149, .009, .00114, .00011, .00168, .0000993, .00000047, .0006, .0006, .00013, .054])
class Fl:                                       # plain numbers
    sqrt = staticmethod(np.sqrt); sin = staticmethod(np.sin); cos = staticmethod(np.cos)
    lo = hi = staticmethod(lambda x: x)
class Iv:                                       # intervals
    sqrt = staticmethod(lambda x: iv.sqrt(x)); sin = staticmethod(iv.sin); cos = staticmethod(iv.cos)
    lo = staticmethod(lambda x: iv.mpf(x).a); hi = staticmethod(lambda x: iv.mpf(x).b)
def data(x, m):
    q = m.sqrt; n = []
    for i in (0, 3, 6):                         # normalised spectra, each quotient once (tight for intervals)
        a, b, c = x[i:i+3]; n += [1/q(1 + (b/a)**2 + (c/a)**2), 1/q(1 + (a/b)**2 + (c/b)**2), 1/q(1 + (a/c)**2 + (b/c)**2)]
    s13 = x[11]; c13 = q(1 - s13**2); s12 = x[9]/c13; s23 = x[10]/c13; c12 = q(1 - s12**2); c23 = q(1 - s23**2); co, si = m.cos(x[12]), m.sin(x[12])
    b, s, d = n[3:6]; ab = lambda u, v: u*u + v*v + 2*u*v*co     # |u + v e^{i delta}|^2
    td = ab(s12*s23, -c12*c23*s13); ts = ab(c12*s23, s12*c23*s13); tb = (c23*c13)**2; cd = ab(s12*c23, c12*s23*s13); cs = ab(c12*c23, -s12*s23*s13)
    Kuu = b*b*s13**2 + s*s*x[9]**2 + d*d*(c12*c13)**2; Kcc = b*b*x[10]**2 + s*s*cs + d*d*cd
    B, S = b*b - d*d, s*s - d*d                 # K_ij = d^2 1 + B V_ib V_jb^* + S V_is V_js^*
    Ktu = q(ab(B*c23*c13*s13 - S*s12*c13*s12*c23*s13, -S*s12*c13*c12*s23)); Kcu = q(ab(B*s23*c13*s13 - S*s12*c13*s12*s23*s13, S*s12*c13*c12*c23))
    # K_tc = B V_tb V_cb^* + S V_ts V_cs^*,  V_ts V_cs^* = -(c12 s23 + s12 c23 s13 e)(c12 c23 - s12 s23 s13 e^*)
    re = B*c23*s23*c13**2 - S*(c12**2*s23*c23 - s12**2*s23*c23*s13**2 + c12*s12*s13*co*(c23**2 - s23**2)); im = -S*c12*s12*s13*si*(c23**2 + s23**2)
    Ktc = q(re*re + im*im)
    det = (b*s)**2*td + (b*d)**2*ts + (s*d)**2*tb; tr = Kuu + Kcc; g = q((tr + q(tr*tr - 4*det))/2); l = q(det)/g
    J = c12*c23*c13**2*s12*s23*s13*si; ph = J*(b*b - s*s)*(b*b - d*d)*(s*s - d*d)/(Ktc*Ktu*Kcu)
    ar = lambda v: q((v[0]*v[1])**2 + (v[0]*v[2])**2 + (v[1]*v[2])**2)
    cf = q((b*s)**2*cd + (b*d)**2*cs + (s*d)**2*x[10]**2)
    return dict(J13=cf, U=n[:3], D=n[3:6], E=n[6:], g=g, l=l, eps0=q(tr), Kuu=Kuu, Kcc=Kcc, Ktc=Ktc, Ktu=Ktu, Kcu=Kcu, S=ph,
        LU=ar(n[:3]), LD=ar(n[3:6]), LE=ar(n[6:]), dU=n[0]*n[1]*n[2], dD=n[3]*n[4]*n[5], dE=n[6]*n[7]*n[8], M0=q(det/(Kcc*n[2]**2 + Kuu*n[1]**2)))
def cert(x, m=Fl, out=None):
    try: return cert_(x, m, out)
    except Exception as e: return 'interval too wide: ' + type(e).__name__
def cert_(x, m=Fl, out=None):
    k_ = data(x, m); q, lo, hi = m.sqrt, m.lo, m.hi; t, k, u = k_['U']; b, s, d = k_['D']; ta, mu, e = k_['E']; H = lambda n: hi(k_[n]); L = lambda n: lo(k_[n])
    say = (lambda **a: out.update({n: float(iv.mpf(v).mid) if m is Iv else float(v) for n, v in a.items()})) if out is not None else (lambda **a: None)
    yes = lambda c: c is True or c is np.True_ or (isinstance(c, (bool, np.bool_)) and bool(c))
    if not yes(L('M0') > 1): return 'amplification'
    h = hi(1/L('M0')); As = hi(1/q(1 - h*h)); Dn = lo(1 - As*As*h*h)
    if not yes(Dn > 0): return 'D'
    Gs = hi((H('LD') + As**2*H('LU'))/Dn); Cs = hi(H('LU') + h*h*Gs); n0 = lo(q((1 - h*h)/3)); N2 = lo(1 - h*h - (Cs/n0)**2)
    if not yes(N2 > .5): return 'N'
    N = lo(q(N2)); mm = hi(Cs/N); K = hi(k); gg = H('g')
    def T(x):
        den = lo((1 - As*x)*N - K*K/N); return hi(x*(gg + K/N)/den) if yes(den > 0) else None
    TH = T(h)
    if TH is None: return 'tilt'
    f = lambda A, Z: lo((lo(mu) - Z*K)*(1 - A*h)/(gg + A*K) - Z*h)
    def P(w):
        B = hi(As**2*(1 + w*w)/Dn); p = lo((L('LE') - B*H('LU'))/H('LD')); return p if yes(p > w*w + h*h*B) else None
    r = f(As, As); P1 = P(1.0)
    if P1 is None or not yes(P1 > 1) or not yes(r > 0): return 'P1'
    A = hi(As/(2*q(P1*P1 - 1)))
    for _ in range(40):
        if yes(r > 1): break
        Z = hi(q(As**2*(1 - r*r) + A*A)); A = Z/P1 if yes(hi(Z/P1) < A) else A; A = hi(A); r = f(A, Z)
        if not yes(r > 0): return 'R<=1'
    if not yes(r > 1): return 'R<=1'
    best = 'R*'
    for R in (1.44, 1.2, 1.3, 1.4, 1.5, 1.35, 1.25, 1.1):     # the paper uses 1.44; any value whose tests close is allowed
        p = P(R)
        if p is None or not yes(p > R): continue
        res = branches(k_, m, h, As, Dn, Gs, Cs, N, mm, TH, T, R, yes, say)
        if res == 'excluded': return res
        if R == 1.44 or best == 'R*': best = res
    return best
def branches(k_, m, h, As, Dn, Gs, Cs, N, mm, TH, T, R, yes, say):
    q, lo, hi = m.sqrt, m.lo, m.hi; H = lambda n: hi(k_[n]); L = lambda n: lo(k_[n]); t, k, u = k_['U']; Am = lo(q(1 - 1/iv.mpf(R)**2)) if m is Iv else np.sqrt(1 - R**-2)
    # odd
    f0 = hi((H('dU')/L('dD') + h*h/Am)/Dn); den = lo((1 - As**3*f0)*R*R)
    if not yes(den > 0): return 'odd Z0'
    Z0 = hi(As*(H('dE')/L('dD') + As**3*f0)/den)
    if not yes(Z0 < 1): return 'odd Z0'
    Q0 = hi((H('LE') + Z0**2*Cs)/(1 - Z0**2))
    if not yes(2*Q0**2 < 1): return 'odd Q0'
    s0 = lo(q(1 - 2*Q0**2)); ls = lo(L('g') - TH - As*mm); q2 = hi(q(Gs*Q0)/s0); say(q=q2, ls=ls)
    if not yes(q2 < ls): return 'odd q<l*'
    if not yes(lo(Am*N*ls) > H('LD')): return 'odd minor'
    B = hi((H('eps0') + TH)/s0); Q = hi(Q0*B/s0); W = hi(As**2*Cs + B*Q + 2*As*mm*B)
    if not yes(B < 1) or not yes(W < L('LD')): return 'odd W'
    w2 = lo(((L('LD') - W)/As)**2 - Q*Q)
    if not yes(w2 > 0): return 'odd w0'
    x0 = hi(((H('dD')/q(1 - B*B) + As**2*H('dU'))/Dn + mm*B*Q)/(N*q(w2))); dd = lo(lo(t)**2 - mm**2 - h*h*x0**2)
    if not yes(dd > 0): return 'odd rho'
    rho = hi((h*h*Q*x0 + h*mm*(B + x0))/dd); lm = hi((q(As**2*mm**2 + x0**2) + rho)/q(1 - rho**2)); say(l_max=lm, l_need=L('l'))
    if not yes(lm < L('l')): return 'odd l'
    # even
    nd = lo((1 - H('dE')/(L('dD')*R**3))*Dn/(As**2*(1 + 1/(iv.mpf(R) if m is Iv else R)**2)) - h*h)
    if not yes(nd > 0): return 'even H2'
    H2 = hi(H('dU')/L('dD')/nd); H2 = h if yes(H2 > h) else H2; eta = T(H2); ep = hi(H('eps0') + eta)
    for side in 'RL':
        fr = hi((H2*ep)**2 + (H2*ep*mm if side == 'R' else 0)); j = hi((fr + eta**2)/lo(k)**2); ss = hi(q(j*j + eta**2)); w = hi(ss + ss**2 + eta**2); ds = hi(w*ep + eta)
        e23 = hi(ds*(q(H('Kuu')) + ep)); et = hi(eta + eta**2 + ds)
        if side == 'R':
            v = hi(As*mm*(q(H('Kuu')) + ds) + e23); say(K23_max=v, K23_need=L('Kcu'))
            if not yes(v < L('Kcu')): return 'even R'
        else:
            # complex matrix: areas of row pairs
            if not yes(L('l') > eta) or not yes(ep < 1): return 'even L eta'
            CC = hi(H('LU') + H2*H2*Gs); ps = hi((H('J13') + H('LD')*(w + 2*eta + eta**2))/q(1 - ep**2)); Ms = hi(CC*ps)
            b2 = lo((L('g') - eta)**2*(L('l') - eta)**2 - mm**2*(q(H('Kuu')) + ds)**2)
            if not yes(b2 > 0): return 'even L rows'
            vs = hi((H('dD') + Ms)/q(b2)); vs = 1.0 if yes(vs > 1) else vs; top = 0; n_ = 20
            for i in range(n_):
                l_, u_ = lo(vs*i/n_), hi(vs*(i + 1)/n_); rhs = lambda r: hi(H('dE')/r**3 + Ms*(1 + 1/r**2 - 2*l_**2)/(1 - H2*H2))
                x, y = R, 64.0
                if not yes(rhs(m.lo(y) if m is Fl else iv.mpf(y)) < L('dD')): return 'even L R'
                for _ in range(16):
                    z = (x + y)/2
                    if yes(rhs(z if m is Fl else iv.mpf(z)) < L('dD')): y = z
                    else: x = z
                cap = hi(q((CC + y*y*q(u_**2*ep**2 + ep**4/4))**2 + (y*H('LD'))**2)); top = max(top, float(cap.b) if m is Iv else cap)
                if not yes(cap < L('LE')): return 'even L'
            say(LE_max=top, LE_need=L('LE'))
    return 'excluded'
def box(c, r): return [iv.mpf([mpf(float(a)) - mpf(float(b)), mpf(float(a)) + mpf(float(b))]) for a, b in zip(c, r)]
def mats(p):
    z = p[::2] + 1j*p[1::2]; e = np.zeros((3, 3), complex); d = np.zeros((3, 3), complex)
    e[:2, :2] = z[:4].reshape(2, 2); e[2, 2] = z[4]; d[2, :2] = z[5:7]; d[:2, 2] = z[7:9]
    return [z[9+2*i]*e + z[10+2*i]*d for i in range(3)]
def obs(M):
    L = []; o = []
    for m in M: l, s, _ = np.linalg.svd(m); L.append(l[:, ::-1]); o += list(s)
    V = L[0].conj().T@L[1]; q = -V[0, 0]*V[0, 2].conj()*V[1, 0].conj()*V[1, 2]
    dl = np.angle(q - abs(V[0, 0]*V[1, 2]*V[0, 2])**2/(1 - abs(V[0, 2])**2)); return np.r_[o, abs(V[0, 1]), abs(V[1, 2]), abs(V[0, 2]), dl]
from scipy.optimize import least_squares
BEST = np.array([0.452965189, -0.0283033283, -4.00865894e-17, 3.24490691e-19, 4.20081685e-17, -1.11785841e-19, -1.00604723e-05, -8.22181995e-07, 0.00139521037, 4.51963961e-05, 0.00936098391, 0.000475438793, 0.000414181806, -2.890256e-05, 0.0778653997, 0.00317633183, 0.00073561898, -5.49310606e-05, 164.04536, 0.720801571, 5.06827053, -30.2546477, 1.96420958, 0.095818857, 5.58519975, 0.797359386, 2.69093691, 0.0940758984, 0.111207053, 14.909765])     # best local fit found, in units of the published errors
NEAR = np.array([0.246897641, -0.0728308797, -9.9856644e-18, 9.20981036e-18, 9.38933644e-17, -4.7164885e-17, -1.45614427e-05, -2.94320265e-06, 0.000828679613, 0.000557332594, -0.000459711145, -0.00655535846, 0.000510834442, -0.000689342347, 0.059416905, -0.0467034856, 0.000586310387, -0.000135381475, 244.819634, 62.5265481, -42.1457037, 18.302322, 3.66652604, -0.716302685, -0.533303351, -7.53052131, 2.00400393, 0.545136309, -0.169688634, 18.2032325])     # smallest largest relative error found
if __name__ == '__main__':
    rng = np.random.default_rng(41); o = {}
    print('1 input values:', cert(C, Fl, o)); need = dict(l_max='l_need', K23_max='K23_need', LE_max='LE_need')
    for k, v in need.items(): print(f'    {k:8} {o[k]:.6f}   required {o[v]:.6f}')
    print('  box of 1 percent, interval arithmetic:', cert(box(C, .01*C), Iv))
    n = 2000; print('2 inputs drawn with the published errors, share excluded:', sum(cert(C + SIG*rng.normal(size=13)) == 'excluded' for _ in range(n))/n)
    m = bad = close = 0; pool = [BEST, NEAR]
    for i in range(8000):
        q = pool[rng.integers(len(pool))]; p = q + np.hypot(q[::2], q[1::2]).repeat(2)*rng.normal(size=30)*rng.choice([1e-3, .01, .05, .1]); y = obs(mats(p))
        if not 0 < y[12] < 1.56: continue
        w = abs(y/C - 1).max(); m += 1; close += w < .8; bad += cert(y) == 'excluded'
        if w < .8 and len(pool) < 200: pool.append(p)
    print(f'3 matrices that obey the rule: {m} cases, {close} with no value more than 80 percent off, wrongly excluded: {bad}')
    y = obs(mats(NEAR)); print(f'4 smallest largest relative error found: {100*abs(y/C - 1).max():.2f} percent')
    r = least_squares(lambda k: (obs(mats(k)) - C)/SIG, BEST*(1 + .01*rng.normal(size=30)), x_scale=np.hypot(BEST[::2], BEST[1::2]).repeat(2), max_nfev=300); y = obs(mats(r.x))
    print(f'  best fit found: chi^2 {2*r.cost:.2f}'); print('   ', ' '.join(f'{a}:{(b - c)/d:+.1f}' for a, b, c, d in zip(names, y, C, SIG)), '(in published errors)')
    print(f'    down quark {1e3*y[5]:.3f} MeV, input {1e3*C[5]:.2f} MeV')
