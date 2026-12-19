#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Exact series of the physical frequency of the scheme of Le Roux (2022), against its formula (69).

Question. Le Roux (2022), Theorem 7.2, states, for (alpha, beta, gamma, delta) = (1,0,0,1) or (1,1,0,0) and
1 <= n <= 16 (obtained there by computer algebra), the expansion (69) of the physical root of (57) as h -> 0 at
fixed k, c1, c3 (h = H/n the nodal spacing, H the cell size). Is (69) right, coefficient by coefficient?

Method (exact, no floating point). With K = kH, eps = c1 H^2/c3 and A_t = M1^{-1}(D + Thetahh_t(e^{iK}))
the article's frequencies are omega = -(i c3/H^3) mu, mu an eigenvalue of
T(K) = eps A_alpha + A_beta A_gamma A_delta. At K = 0 the eigenvalue 0 of T is algebraically
simple (right null vector the constants, left null vector M1*ones, non-orthogonal), so the
physical eigenvalue mu(K) is analytic and its Taylor coefficients follow from
Rayleigh-Schroedinger perturbation in the ring Q(i)[rho][[K]], with eps = rho K^2 and
rho = c1/(c3 k^2):  T0 v_j - mu_j v0 = sum_{i<j} mu_i v_{j-i} - sum_{i=1..j} T_i v_{j-i},
normalised by l0^T v_j = 0, solved with the bordered matrix [[T0, -v0], [l0^T, 0]].
Then omega/(c3 k^3) = -i sum_j mu_j K^{j-3}, and K = n kh converts to the article's units.

The same machinery gives (b) the physical eigenvalue of the upwind advection symbol A_1 alone
and (c) the first-order (in eps) perturbation coefficient of the KdV symbol, for comparison.

Outcome (`--nmax 16 --check` asserts it). All four lines of (69) are exactly right for every degree
n = 2..16, and (1,1,0,0) gives the same series as (1,0,0,1). For n = 1 the first three lines are right
but the last is not: the exact coefficient of (kh)^6 in omega/(c3 k^3) is
(28 rho^2 + 152 rho - 1)/108864, while (69) gives -(7 rho^2 - 19 rho + 8)/13608; in the bracket of that
line the c3 k^4 coefficient is -1/8 (printed (n+1)(2n^2-5n-1) = -8) and the c1^2/c3 coefficient is +7/2
(printed -(2n+5) = -7); the c1 k^2 coefficient 19 is right. The explicit root of the quadratic
characteristic polynomial (nodal_degree_one.py) confirms it independently. The series has no term
between (kh)^1 and (kh)^{2n}. The c1-linear coefficients of the KdV symbol differ from those of pure
upwind advection from (kH)^{2n+2} on: -2(n+2) C_n/((2n+1)(2n+3)) and i (n+3) C_n/(2(2n+1)^2) against
+2(n+1) C_n/((2n+1)(2n+3)) and i (n+1) C_n/(2(2n+1)^2).
"""
import argparse
import os
import sys
from fractions import Fraction as Fr

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nodal  # noqa: E402


# ----------------------------------------------------------------------------------------
# Gaussian rationals and polynomials in rho with Gaussian-rational coefficients
# ----------------------------------------------------------------------------------------
class G:
    """Gaussian rational a + i b with Fraction parts."""
    __slots__ = ('a', 'b')

    def __init__(self, a=0, b=0):
        self.a = a if isinstance(a, Fr) else Fr(a)
        self.b = b if isinstance(b, Fr) else Fr(b)

    def __add__(self, o):
        return G(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        return G(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        return G(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a)

    def __neg__(self):
        return G(-self.a, -self.b)

    def iszero(self):
        return self.a == 0 and self.b == 0

    def __eq__(self, o):
        return self.a == o.a and self.b == o.b

    def sym(self):
        return sp.Rational(self.a.numerator, self.a.denominator) + sp.I * sp.Rational(
            self.b.numerator, self.b.denominator)

    def __repr__(self):
        return str(self.sym())


ZERO = G(0, 0)
ONE = G(1, 0)
IU = G(0, 1)


def gpow_i(m):
    """i^m as a Gaussian rational."""
    return [G(1, 0), G(0, 1), G(-1, 0), G(0, -1)][m % 4]


def from_sym(x):
    """Exact conversion of a SymPy Gaussian rational (never through nsimplify, which can
    rewrite an exact rational such as -28757/52254720 as a product of surds)."""
    x = sp.expand(sp.sympify(x))
    re, im = sp.re(x), sp.im(x)
    if not (re.is_Rational and im.is_Rational):
        raise ValueError(f'not a Gaussian rational: {x}')
    return G(Fr(int(re.p), int(re.q)), Fr(int(im.p), int(im.q)))


def mat_from_sym(Msym):
    return [[from_sym(Msym[i, j]) for j in range(Msym.shape[1])] for i in range(Msym.shape[0])]


def mat_zero(N):
    return [[G() for _ in range(N)] for _ in range(N)]


def mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A))] for i in range(len(A))]


def mat_mul(A, B):
    N = len(A)
    C = mat_zero(N)
    for i in range(N):
        Ai = A[i]
        for k in range(N):
            aik = Ai[k]
            if aik.iszero():
                continue
            Bk = B[k]
            Ci = C[i]
            for j in range(N):
                bkj = Bk[j]
                if not bkj.iszero():
                    Ci[j] = Ci[j] + aik * bkj
    return C


def mat_vec(A, v):
    N = len(A)
    out = []
    for i in range(N):
        s = G()
        for k in range(N):
            if not A[i][k].iszero() and not v[k].iszero():
                s = s + A[i][k] * v[k]
        out.append(s)
    return out


def is_zero_mat(A):
    return all(x.iszero() for row in A for x in row)


# polynomial in rho: dict degree -> value (value is G for scalars, list[G] for vectors)
def pvec_add(p, q):
    out = {d: list(v) for d, v in p.items()}
    for d, v in q.items():
        if d in out:
            out[d] = [a + b for a, b in zip(out[d], v)]
        else:
            out[d] = list(v)
    return out


def pvec_scale(ps, pv):
    """(scalar polynomial) * (vector polynomial)."""
    out = {}
    for d1, s in ps.items():
        if s.iszero():
            continue
        for d2, v in pv.items():
            w = [s * x for x in v]
            d = d1 + d2
            out[d] = [a + b for a, b in zip(out[d], w)] if d in out else w
    return out


def pvec_neg(p):
    return {d: [-x for x in v] for d, v in p.items()}


# ----------------------------------------------------------------------------------------
# Taylor coefficients of the article's Bloch symbols in K (z = e^{iK})
# ----------------------------------------------------------------------------------------
def A_series(t, n, J):
    """List [A_0, ..., A_J] of exact Taylor coefficients of M1^{-1}(D + Thetahh_t(e^{iK}))."""
    M1, D = nodal.exact_matrices(n)
    Minv = M1.inv()
    t = t if isinstance(t, sp.Basic) else sp.Rational(str(t))
    out = []
    for m in range(J + 1):
        B = sp.zeros(n + 1, n + 1)
        if m == 0:
            B = D + nodal.theta_hathat(t, sp.Integer(1), n)
        else:
            fact = sp.factorial(m)
            # z = sum (iK)^m/m!, 1/z = sum (-iK)^m/m!
            B[n, 0] += (1 - t) * sp.I ** m / fact
            B[0, n] += -t * (-sp.I) ** m / fact
        out.append(mat_from_sym(sp.expand(Minv * B)))
    return out


def series_conv(S1, S2, J):
    """Cauchy product of two matrix series truncated at order J."""
    N = len(S1[0])
    out = []
    for j in range(J + 1):
        acc = mat_zero(N)
        for a in range(j + 1):
            acc = mat_add(acc, mat_mul(S1[a], S2[j - a]))
        out.append(acc)
    return out


def physical_eigen_series(T0list, T1list, J, n):
    """Taylor coefficients mu_0..mu_J (polynomials in rho) of the eigenvalue of
    T(K) = sum_j (T0list[j] + rho T1list[j]) K^j that vanishes at K = 0.

    Returns (mus, info) with mus[j] = dict degree -> G.
    """
    N = n + 1
    T0 = sp.Matrix([[T0list[0][i][j].sym() for j in range(N)] for i in range(N)])
    assert all(x.iszero() for row in T1list[0] for x in row)
    v0 = sp.ones(N, 1)
    assert sp.simplify(T0 * v0) == sp.zeros(N, 1), 'constants are not in the kernel of T0'
    ns = (T0.T).nullspace()
    assert len(ns) == 1, 'left kernel of T0 is not one-dimensional'
    l0 = ns[0]
    l0v0 = (l0.T * v0)[0, 0]
    assert l0v0 != 0, 'zero eigenvalue of T0 is not algebraically simple'
    bord = sp.zeros(N + 1, N + 1)
    bord[:N, :N] = T0
    bord[:N, N] = -v0
    bord[N, :N] = l0.T
    binv = mat_from_sym(bord.inv())
    # the bordered inverse is real rational; apply to [r; 0]
    v = [{0: [ONE for _ in range(N)]}]
    mus = [{0: G()}]
    for j in range(1, J + 1):
        r = {}
        for i in range(1, j):
            r = pvec_add(r, pvec_scale(mus[i], v[j - i]))
        for i in range(1, j + 1):
            for d, vec in v[j - i].items():
                w0 = mat_vec(T0list[i], vec)
                if any(not x.iszero() for x in w0):
                    r = pvec_add(r, {d: [-x for x in w0]})
                if not is_zero_mat(T1list[i]):
                    w1 = mat_vec(T1list[i], vec)
                    if any(not x.iszero() for x in w1):
                        r = pvec_add(r, {d + 1: [-x for x in w1]})
        vj = {}
        muj = {}
        for d, rd in r.items():
            rhs = rd + [G()]
            sol = mat_vec(binv, rhs)
            vj[d] = sol[:N]
            muj[d] = sol[N]
        v.append(vj)
        mus.append(muj)
    info = {'l0': l0, 'l0v0': l0v0}
    return mus, info


def kdv_series(params, n, J):
    """Physical eigenvalue series of T = rho K^2 A_alpha + A_beta A_gamma A_delta."""
    a, b, g, d = params
    Aa = A_series(a, n, J)
    Ab = A_series(b, n, J)
    Ag = A_series(g, n, J)
    Ad = A_series(d, n, J)
    S = series_conv(Ab, series_conv(Ag, Ad, J), J)
    N = n + 1
    T1 = [mat_zero(N), mat_zero(N)] + [Aa[j - 2] for j in range(2, J + 1)]
    return physical_eigen_series(S, T1, J, n)


def advection_series(alpha, n, J):
    Aa = A_series(alpha, n, J)
    N = n + 1
    return physical_eigen_series(Aa, [mat_zero(N) for _ in range(J + 1)], J, n)


def poly_sym(p, rho):
    return sp.expand(sum(c.sym() * rho ** d for d, c in p.items()))


# ----------------------------------------------------------------------------------------
# Comparison with (69)
# ----------------------------------------------------------------------------------------
def printed_coefficients(n, rho):
    """Coefficient of (kh)^p in omega/(c3 k^3) according to (69), as polynomials in rho."""
    P = (sp.Integer(n) ** (n + 1) * sp.factorial(n) / sp.factorial(2 * n + 1)) ** 2
    c = {0: rho - 1}
    c[2 * n + 1] = P * (-sp.I / (2 * n)) * (rho + 1)
    c[2 * n + 2] = P * (-sp.Integer(1) / ((2 * n + 1) * (2 * n + 3))) * ((n + 2) * rho + n)
    c[2 * n + 3] = P * (sp.I * n / (4 * (2 * n + 1) ** 2)) * ((n + 3) * rho + (n - 1))
    c[2 * n + 4] = P * (sp.Integer(n) ** 2 / (2 * (2 * n - 1) * (2 * n + 5) * (2 * n + 1) ** 3)) * (
        (n + 1) * (2 * n ** 2 - 5 * n - 1) + (2 * n ** 3 + 9 * n ** 2 + 6 * n + 2) * rho
        - (2 * n + 5) * rho ** 2)
    return {p: sp.expand(v) for p, v in c.items()}


def compare(n, params=(1, 0, 0, 1), extra=1, verbose=True):
    """Return the exact coefficients of omega/(c3 k^3) in powers of kh up to (kh)^{2n+4+extra},
    the (69) prediction, and the list of disagreements."""
    rho = sp.Symbol('rho')
    J = 2 * n + 7 + extra
    mus, info = kdv_series(params, n, J)
    coeffs = {}
    for j in range(J + 1):
        p = j - 3
        val = sp.expand(-sp.I * poly_sym(mus[j], rho) * sp.Integer(n) ** p) if p >= 0 else \
            sp.expand(-sp.I * poly_sym(mus[j], rho))
        coeffs[p] = val
    pred = printed_coefficients(n, rho)
    bad = []
    for p in range(-3, 2 * n + 5):
        exact = coeffs.get(p, 0)
        printed = pred.get(p, 0)
        if sp.simplify(exact - printed) != 0:
            bad.append((p, exact, printed))
    if verbose:
        print(f'--- n = {n}, (alpha,beta,gamma,delta) = {params}, l0 = {list(info["l0"])}')
        for p in range(0, J - 2):
            ex = coeffs.get(p, 0)
            if ex != 0 or p in pred:
                print(f'  (kh)^{p:2d}: exact = {sp.factor(ex)}   |   (69): {sp.factor(pred.get(p, 0))}')
        print('  disagreements up to (kh)^{2n+4}:', 'none' if not bad else [(p) for p, _, _ in bad])
    return coeffs, pred, bad, mus


def cell_units(n, coeffs):
    """Rewrite the error terms as multiples of C_n (kH)^p, C_n = (1/2)[n!/(2n+1)!]^2."""
    Cn = sp.Rational(1, 2) * (sp.factorial(n) / sp.factorial(2 * n + 1)) ** 2
    out = {}
    for p, v in coeffs.items():
        if p >= 1 and v != 0:
            out[p] = sp.factor(sp.expand(v / sp.Integer(n) ** p / Cn))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmax', type=int, default=5)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    rho = sp.Symbol('rho')
    summary = {}
    for n in range(1, args.nmax + 1):
        c1, pred, bad1, mus1 = compare(n, (1, 0, 0, 1))
        c2, _, bad2, mus2 = compare(n, (1, 1, 0, 0), verbose=False)
        same = all(sp.simplify(c1.get(p, 0) - c2.get(p, 0)) == 0 for p in c1)
        print(f'  (1,1,0,0) gives the same series as (1,0,0,1): {same}')
        cu = cell_units(n, c1)
        print('  error terms in units C_n (kH)^p, rho = c1/(c3 k^2), omega/(c3 k^3) = rho - 1 + ...:')
        for p in sorted(cu):
            print(f'     (kH)^{p}: {cu[p]}')
        # (b) pure upwind advection and first-order KdV perturbation
        J = 2 * n + 6
        adv, _ = advection_series(1, n, J)
        Cn = sp.Rational(1, 2) * (sp.factorial(n) / sp.factorial(2 * n + 1)) ** 2
        # advection: omega/(c1 k) = -i eig(A_1)/K
        adv_c = {j - 1: sp.expand(-sp.I * poly_sym(adv[j], rho)) for j in range(1, J + 1)}
        print('  pure upwind advection, omega/(c1 k) - 1 in units C_n (kH)^p:',
              {p: sp.factor(v / Cn) for p, v in adv_c.items() if p >= 1 and v != 0})
        # first-order coefficient in eps of the KdV physical eigenvalue: coefficient of rho^1 of mu_j,
        # omega contribution c1 k * (-i) * [rho^1 of mu_j] K^{j-3}; per unit c1 k:
        first = {}
        for j in range(len(mus1)):
            cval = mus1[j].get(1, ZERO)
            if not cval.iszero():
                first[j - 3] = sp.expand(-sp.I * cval.sym())
        print('  KdV, c1-linear part omega/(c1 k) - 1 in units C_n (kH)^p:',
              {p: sp.factor(v / Cn) for p, v in first.items() if p >= 1 and v != 0})
        summary[n] = (bad1, bad2, same)
    if args.check:
        ok = True
        for n, (bad1, bad2, same) in summary.items():
            got = [p for p, _, _ in bad1]
            expected = [2 * n + 4] if n == 1 else []
            if not same or got != expected:
                ok = False
                print(f'FAIL: n = {n}: same = {same}, disagreements {got}, expected {expected}')
        print('series computed; disagreements with (69):',
              {n: [p for p, _, _ in s[0]] for n, s in summary.items()})
        print('PASS' if ok else 'FAIL')

if __name__ == '__main__':
    main()
