"""Heavy neutrino masses for the model of Section 29: what equal masses give, and why a free matrix is no prediction.
python -B check_heavy_neutrinos.py      under a minute. Uses check_third_matrix.py (the exact fit of the 13 charged values). Needs mpmath and numpy.
For comparison, measured at low energy (arXiv:2410.05380, Table 1, rounded): 34, 8.6 and 43 degrees, and 0.030. No running is included."""
import contextlib, io, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
with contextlib.redirect_stdout(io.StringIO()):
    from check_third_matrix import mp, mats, obs, T, x
U, D, E = mats(x); N = (3*D + E).apply(mp.conj) - 3*U                # neutrino Dirac matrix
print('charged values, largest relative error', mp.nstr(max(abs(a/b - 1) for a, b in zip(obs(x), T)), 3))
ascending = lambda M: mp.eighe(M*M.H)                                # squared values, left vectors
L = ascending(E)[1]
def light(J):                                                        # J = inverse of the heavy matrix, any common scale
    h, V = ascending(N*J*N.T); W = L.H*V; p = [[abs(W[i, j])**2 for j in range(3)] for i in range(3)]
    s = [p[0][1]/(1 - p[0][2]), p[0][2], p[1][2]/(1 - p[0][2])]
    return [mp.nstr(mp.degrees(mp.asin(mp.sqrt(v))), 6) for v in s], mp.nstr((h[1] - h[0])/(h[2] - h[0]), 5)
print('singular values of N in GeV', [mp.nstr(v, 6) for v in mp.svd_c(N, compute_uv=False)])
print('equal heavy masses: angles 12, 13, 23 and ratio of the mass splittings', *light(mp.eye(3)))
a, b, c, d, e, f = [mp.mpf(s) for s in '3.600448e-5 4.994874e-4 1.926872e-4 -1 -1.449153e-2 1.107130e-2'.split()]
J = mp.matrix([[a, b, c], [b, d, e], [c, e, f]]); m = mp.svd_r(mp.inverse(J), compute_uv=False)
print('a real matrix chosen by search:                                       ', *light(J))
print('its heavy masses, relative to the smallest', [mp.nstr(v/m[2], 6) for v in m])
