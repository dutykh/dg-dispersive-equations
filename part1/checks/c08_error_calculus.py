#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the error calculus for products of DG derivatives (Theorem A of the article).

Mathematics.  For a word of traces (d_1, ..., d_N), none equal to 1/2, L(z) = A_{d_1}(z) ... A_{d_N}(z)
is the Bloch symbol of u_t + d_x^N u = 0 (cell size h = 1, theta = kh).  At theta = 0, lambda = 0 is a
simple eigenvalue of L(1) (kernel = constants, range in the mean-zero functions), so the physical
eigenvalue is analytic in theta; write lambda(theta) = (i theta)^N (1 + eps(theta)).  With
c_j = c_n(d_j), c_n(d) = 1 - 2d for even n and 1/(1 - 2d) for odd n, and C_n = (1/2)[n!/(2n+1)!]^2,
the claim is
    eps = -i C_n S1 theta^{2n+1} + C_n S2 theta^{2n+2} + O(theta^{2n+3}),
    S1 = sum_j c_j,
    S2 = -N(n+1)/(2n+3) + (1/2) sum_j c_j^2 + (1/(2(2n+1))) sum_{j cyclic} c_j c_{j+1},
the cyclic sum running over the N pairs (c_1, c_2), ..., (c_{N-1}, c_N), (c_N, c_1); for N = 1 it is
c_1^2, for N = 2 it is 2 c_1 c_2.

Method.  As in c07: exact characteristic polynomial as a polynomial in lambda with Laurent polynomial
coefficients in z, z = exp(i theta) as a truncated series with Gaussian rational coefficients, Newton's
iteration on truncated series for the branch through lambda(0) = 0, then eps = lambda/(i theta)^N - 1.
For each word and n in {1, 2, 3}: the coefficients of theta^0..theta^{2n} of eps vanish, and those of
theta^{2n+1} and theta^{2n+2} equal the claim; a disagreement prints the exact value found.  The
coefficient of theta^{2n+3}, beyond the claim, is printed as information.  Words of lengths N = 1..4,
corner words and rational traces, some outside [0, 1].
"""

import sympy as sp
from sympy import Rational as R

import ldg_symbol as L

log = L.CheckLog()
I = sp.I

words = [
    (0,), (1,), (R(1, 4),), (R(3, 2),),
    (0, 1), (1, 1), (R(1, 8), R(5, 8)), (R(2, 5), R(7, 4)),
    (1, 1, 0), (1, 0, 1), (0, 0, 0), (R(3, 4), R(1, 4), 1), (1, 1, R(1, 4)), (R(3, 4), R(3, 4), R(1, 4)),
    (0, 1, 0, 1), (1, 1, 0, 0), (R(1, 3), 2, R(-1, 2), R(3, 5)),
]


def predicted(word, n):
    N = len(word)
    c = [L.trace_constant(n, d) for d in word]
    S1 = sum(c)
    cyclic = sum(c[j] * c[(j + 1) % N] for j in range(N))
    S2 = -R(N * (n + 1), 2 * n + 3) + R(1, 2) * sum(x**2 for x in c) + cyclic / (2 * (2 * n + 1))
    return sp.Rational(S1), sp.Rational(S2)


for word in words:
    word = tuple(R(x) for x in word)
    N = len(word)
    wtag = '(%s)' % ', '.join(L.sstr(x) for x in word)
    for n in (1, 2, 3):
        C = L.C_const(n)
        S1, S2 = predicted(word, n)
        order = N + 2 * n + 4                    # eps through theta^{2n+3}
        lam = L.physical_branch(L.charpoly_laurent(word, n), order)
        eps = L.relative_error(lam, N)
        low_ok = all(eps.coeff_sympy(j) == 0 for j in range(2 * n + 1))
        log.check(low_ok, 'N=%d n=%d %s: eps = O(theta^%d)' % (N, n, wtag, 2 * n + 1))
        e1 = sp.expand(eps.coeff_sympy(2 * n + 1))
        e2 = sp.expand(eps.coeff_sympy(2 * n + 2))
        e3 = sp.expand(eps.coeff_sympy(2 * n + 3))
        log.check(sp.expand(e1 + I * C * S1) == 0,
                  'N=%d n=%d %s: theta^%d coefficient = -i C_n S1, S1 = %s; found (%s) C_n'
                  % (N, n, wtag, 2 * n + 1, L.sstr(S1), L.sstr(sp.expand(e1 / C))))
        log.check(sp.expand(e2 - C * S2) == 0,
                  'N=%d n=%d %s: theta^%d coefficient = C_n S2, S2 = %s; found (%s) C_n'
                  % (N, n, wtag, 2 * n + 2, L.sstr(S2), L.sstr(sp.expand(e2 / C))))
        L.CheckLog.info('N=%d n=%d %s: theta^%d coefficient of eps = (%s) C_n'
                        % (N, n, wtag, 2 * n + 3, L.sstr(sp.expand(e3 / C))))

log.finish()
