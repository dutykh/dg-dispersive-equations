#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Independent check of formula (69) of Le Roux (2022), Theorem 7.2, for n = 1.

Question. For n = 1 the dispersion relation (57) is a quadratic in omega, so the physical
root can be written in closed form and expanded exactly. Does the last line of (69) hold
at n = 1? (The series of nodal_series.py say that it does not: the c3 k^4 coefficient inside
the bracket would be -1/8 instead of (n+1)(2n^2-5n-1) = -8, and the c1^2/c3 one +7/2
instead of -(2n+5) = -7.)

Method. n = 1, h = H (cell size), K = kh, eps = c1 h^2/c3 = rho K^2 with rho = c1/(c3 k^2).
omega h^3/c3 = -i mu, mu the eigenvalue of T = eps A_alpha + A_beta A_gamma A_delta near 0,
for (alpha, beta, gamma, delta) = (1,0,0,1) and (1,1,0,0). Closed-form root of the quadratic,
series in K to order K^9, compared with (69) divided by c3 k^3.

Outcome: lines 1-3 of (69) hold at n = 1; the last line does not: exact - (69) =
(3 + 4 rho^2) C_1^2 (kh)^6, a second-order term in C_1. The reason why n = 1 is special: the square
of the leading error, C_n^2 (kH)^{4n+2}, has the order (kH)^{2n+4} of the last line exactly when n = 1.
"""
import os
import sys

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nodal import exact_matrices, theta_hathat  # noqa: E402

K, rho = sp.symbols('K rho')
n = 1
M1, D = exact_matrices(n)
Minv = M1.inv()
zK = sp.exp(sp.I * K)


def A(t):
    return Minv * (D + theta_hathat(t, zK, n, sp.exp(-sp.I * K)))


ORDER = 12


def physical_series(quad):
    a, b, g, d = quad
    eps = rho * K ** 2
    T = eps * A(a) + A(b) * A(g) * A(d)
    mu = sp.Symbol('mu')
    p = sp.expand((mu * sp.eye(2) - T).det())
    tr = sp.simplify(T.trace())
    det = sp.simplify(T.det())
    # roots: (tr +- sqrt(tr^2 - 4 det))/2; the physical one tends to 0 as K -> 0
    disc = sp.series(tr ** 2 - 4 * det, K, 0, ORDER + 4).removeO()
    trs = sp.series(tr, K, 0, ORDER + 4).removeO()
    # sqrt(disc) with the branch that equals tr at leading order
    lead = sp.series(trs, K, 0, 1).removeO()
    sq = sp.series(sp.sqrt(sp.expand(disc)), K, 0, ORDER + 2).removeO()
    # choose sign so that mu_phys = (tr - s*sqrt)/2 -> 0
    for s in (1, -1):
        cand = sp.expand(sp.series((trs - s * sq) / 2, K, 0, ORDER + 1).removeO())
        if sp.simplify(cand.subs(K, 0)) == 0 and sp.simplify(cand.coeff(K, 0)) == 0:
            # check it is a root to the order considered
            res = sp.series(p.subs(mu, cand), K, 0, ORDER + 1).removeO()
            if sp.simplify(sp.expand(res)) == 0:
                return cand
    raise RuntimeError('physical root not found')


def article_69_over_c3k3():
    """(69) divided by c3 k^3, written with x = kh = K and rho = c1/(c3 k^2), n = 1."""
    nn = sp.Integer(1)
    pref = (nn ** (nn + 1) * sp.factorial(nn) / sp.factorial(2 * nn + 1)) ** 2
    x = K
    # c1 k + c3 k^3 = c3 k^3 (rho + 1); etc.
    t1 = -sp.I / (2 * nn) * (rho + 1) * x ** (2 * nn + 1)
    t2 = -1 / ((2 * nn + 1) * (2 * nn + 3)) * ((nn + 2) * rho + nn) * x ** (2 * nn + 2)
    t3 = sp.I * nn / (4 * (2 * nn + 1) ** 2) * ((nn + 3) * rho + (nn - 1)) * x ** (2 * nn + 3)
    # fifth line: [ (n+1)(2n^2-5n-1) c3 k^4 + (2n^3+9n^2+6n+2) c1 k^2 - (2n+5) c1^2/c3 ] k^{2n+3} h^{2n+4}
    #   / (c3 k^3) = [ (n+1)(2n^2-5n-1) + (2n^3+9n^2+6n+2) rho - (2n+5) rho^2 ] (kh)^{2n+4}
    t4 = nn ** 2 / (2 * (2 * nn - 1) * (2 * nn + 5) * (2 * nn + 1) ** 3) * (
        (nn + 1) * (2 * nn ** 2 - 5 * nn - 1) + (2 * nn ** 3 + 9 * nn ** 2 + 6 * nn + 2) * rho
        - (2 * nn + 5) * rho ** 2) * x ** (2 * nn + 4)
    return sp.expand(pref * (t1 + t2 + t3 + t4))


def main():
    art = article_69_over_c3k3()
    for quad in ((1, 0, 0, 1), (1, 1, 0, 0)):
        mu = physical_series(quad)
        # omega/(c3 k^3) = (h^3/c3) omega / (kh)^3 = -i mu / K^3
        w = sp.expand(sp.series(-sp.I * mu / K ** 3, K, 0, ORDER - 3).removeO())
        # omega_AN/(c3 k^3) = rho - 1
        dev = sp.expand(w - (rho - 1))
        print(f'(alpha,beta,gamma,delta) = {quad}: omega/(c3 k^3) - (rho - 1) =')
        for p in range(3, 9):
            c = sp.factor(dev.coeff(K, p))
            ca = sp.factor(art.coeff(K, p))
            print(f'   (kh)^{p}: exact {c}    (69): {ca}    equal: {sp.simplify(c - ca) == 0}')
    C1 = sp.Rational(1, 72)
    diff6 = sp.factor(sp.Rational(1, 108864) * (28 * rho ** 2 + 152 * rho - 1)
                      + sp.Rational(1, 13608) * (7 * rho ** 2 - 19 * rho + 8))
    print('C_1 =', C1, '; exact - (69) at order (kh)^6 =', diff6,
          '=', sp.factor(diff6 / C1 ** 2), 'x C_1^2  (a second-order term in C_1: it has order',
          '(kh)^{4n+2}, which equals (kh)^{2n+4} only for n = 1)')


if __name__ == '__main__':
    main()
