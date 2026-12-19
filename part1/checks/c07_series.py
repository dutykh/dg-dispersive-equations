#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the exact asymptotics of the physical branch of the Airy scheme (1, 1, 0).

Mathematics.  For the traces (alpha, beta, gamma) = (1, 1, 0), L(z) = A_1 A_1 A_0, cell size h = 1,
theta = kh.  At theta = 0, lambda = 0 is a simple eigenvalue of L(1) (kernel = constants, and the
range of L(1) consists of mean-zero functions), so the physical eigenvalue lambda(theta), the root of
det(lambda I - L(exp(i theta))) = 0 through lambda(0) = 0, is analytic, and we write
lambda(theta) = (i theta)^3 (1 + eps(theta)).  The claim is
    eps = i C_n theta^{2n+1} + (2n/((2n+1)(2n+3))) C_n theta^{2n+2}
          - i ((n-1)/(2(2n+1)^2)) C_n theta^{2n+3} + O(theta^{2n+4}),     C_n = (1/2)[n!/(2n+1)!]^2,
equivalently omega = -i lambda = -k^3 - i C_n k^{2n+4} h^{2n+1} - C2 k^{2n+5} h^{2n+2} + ..., with the
third coefficient being the value of Le Roux (2022), Theorem 7.2, written in cell units.  In particular eps
vanishes through theta^{2n}.

Method.  det(lambda I - L(z)) is computed exactly as a polynomial in lambda with Laurent polynomial
coefficients in z (c01 machinery); z^m = exp(i m theta) is expanded as a truncated power series with
Gaussian rational coefficients, and lambda(theta) is obtained by Newton's iteration on truncated
series starting from lambda = 0, iterated to its exact fixed point modulo theta^{2n+7}; then
eps = lambda/(i theta)^3 - 1 through theta^{2n+3}.  Each coefficient is compared exactly with the
claim; a disagreement is reported as FAIL together with the exact value found.  n = 1..6 by default;
the option --nmax N extends the range.
"""

import argparse

import sympy as sp
from sympy import Rational

import ldg_symbol as L

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--nmax', type=int, default=6, help='largest polynomial degree (default 6)')
args = parser.parse_args()

log = L.CheckLog()
word = (1, 1, 0)
N = 3
I = sp.I

for n in range(1, args.nmax + 1):
    order = N + 2 * n + 4                       # lambda through theta^{2n+6}, eps through theta^{2n+3}
    lam = L.physical_branch(L.charpoly_laurent(word, n), order)
    lead_ok = all(lam.coeff_sympy(j) == 0 for j in range(N)) and lam.coeff_sympy(N) == I**N
    log.check(lead_ok, 'n=%d: lambda(theta) = (i theta)^3 + O(theta^4)' % n)
    eps = L.relative_error(lam, N)
    C = L.C_const(n)
    low = [eps.coeff_sympy(j) for j in range(2 * n + 1)]
    log.check(all(x == 0 for x in low), 'n=%d: eps = O(theta^%d) (coefficients of theta^0..theta^%d vanish)'
              % (n, 2 * n + 1, 2 * n))
    expected = {
        2 * n + 1: I * C,
        2 * n + 2: Rational(2 * n, (2 * n + 1) * (2 * n + 3)) * C,
        2 * n + 3: -I * Rational(n - 1, 2 * (2 * n + 1)**2) * C,
    }
    labels = {2 * n + 1: 'i C_n', 2 * n + 2: '(2n/((2n+1)(2n+3))) C_n',
              2 * n + 3: '-i ((n-1)/(2(2n+1)^2)) C_n (Le Roux 2022, Thm 7.2)'}
    for j in (2 * n + 1, 2 * n + 2, 2 * n + 3):
        found = sp.expand(eps.coeff_sympy(j))
        ok = sp.expand(found - expected[j]) == 0
        log.check(ok, 'n=%d: coefficient of theta^%d in eps = %s: found %s = (%s) C_n, C_n = %s'
                  % (n, j, labels[j], L.sstr(found), L.sstr(sp.expand(found / C)), L.sstr(C)))

log.finish()
