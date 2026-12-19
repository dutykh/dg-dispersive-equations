#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check that the corner dispersion relations are cubic in z = exp(i theta).

Mathematics.  For a corner trace delta in {0, 1}, B_delta(z) depends on z through a single rank-one
term (delta z rho ell^T or -(1 - delta) z^{-1} ell rho^T), so each of the three derivatives couples a
cell to one neighbour through one interface value.  The claim is that for (1, 1, 0) and its cyclic
permutations (0, 1, 1), (1, 0, 1), for every n,
    z^k det(lambda I - L(z)) = c_3(lambda) z^3 + c_2(lambda) z^2 + c_1(lambda) z + c_0(lambda)
for a suitable integer k, with c_3 and c_0 not identically zero: a cubic in z whose coefficients are
polynomials in lambda of degree at most n + 1.  For comparison, the exact relation of
u_xxx = lambda u over one cell of length h = 1 is
    z^3 - F(mu) z^2 + F(-mu) z - 1 = 0,    F(mu) = 3 sum_m mu^m/(3m)!,    mu = lambda h^3,
since the three cell multipliers are exp(r_j) with r_j^3 = mu, sum r_j = 0, and
sum exp(r_j) = F(mu), sum exp(-r_j) = F(-mu).

Method.  The exact characteristic polynomial (c01 machinery) gives det(lambda I - L(z)) as a Laurent
polynomial in z with coefficients in QQ[lambda]; the check requires its z-degrees to span exactly
four consecutive values k0 .. k0 + 3, with nonzero extreme coefficients (k = -k0), and the cleared
form P(lambda, z) = z^k det(lambda I - L) of ldg_symbol.charpoly_cleared to have the same k and
degree 3 in z.  As information only, the normalised coefficients -c_2/c_3, c_1/c_3 and -c_0/c_3
are expanded in powers of mu = lambda and compared with F(mu), F(-mu) and 1, and the first power at
which each expansion departs from the exact one is printed.  n = 1..6, Legendre basis.
"""

import sympy as sp
from sympy import Rational
from sympy.polys.domains import QQ

import ldg_symbol as L

log = L.CheckLog()
lam = L.LAM
words = [(1, 1, 0), (0, 1, 1), (1, 0, 1)]
ORDER = 10          # number of Taylor coefficients compared, mu^0 .. mu^9


def F_coeffs(sign, order):
    """Taylor coefficients of F(sign * mu) = 3 sum_m (sign mu)^m / (3m)!."""
    return [3 * Rational(sign)**m / sp.factorial(3 * m) for m in range(order)]


def ratio_coeffs(num, den, order):
    """Taylor coefficients at mu = 0 of num/den for coefficient lists num, den (lowest first)."""
    if den[0] == 0:
        raise ZeroDivisionError('denominator vanishes at mu = 0')
    num = list(num) + [0] * order
    den = list(den) + [0] * order
    out = []
    for k in range(order):
        s = num[k] - sum(out[j] * den[k - j] for j in range(k))
        out.append(sp.Rational(s) / den[0])
    return out


def first_departure(found, exact):
    for j, (f, e) in enumerate(zip(found, exact)):
        if f != e:
            return j
    return None


reference = {}
for n in range(1, 7):
    for word in words:
        lau = L.charpoly_laurent(word, n)
        powers = sorted({m for d in lau.values() for m in d})
        zmin, zmax = powers[0], powers[-1]
        c = []
        for j in range(4):
            poly = sum(QQ.to_sympy(lau[k].get(zmin + j, QQ.zero)) * lam**k for k in lau)
            c.append(sp.expand(poly))
        P, k_cleared = L.charpoly_cleared(word, n)
        ok = zmax - zmin == 3 and c[0] != 0 and c[3] != 0 and \
            all(sp.Poly(cj, lam).degree() <= n + 1 for cj in c if cj != 0) and \
            k_cleared == -zmin and P.degree(L.Z) == 3 and \
            sp.expand(P.as_expr() - sum(c[j] * L.Z**j for j in range(4))) == 0
        wtag = '(%s)' % ', '.join(str(x) for x in word)
        log.check(ok, 'n=%d %s: z^%d det(lambda - L) is a cubic polynomial in z (z-degrees %d..%d), '
                  'coefficients of degree at most n+1 in lambda' % (n, wtag, -zmin, zmin, zmax))
        L.CheckLog.info('n=%d %s: k = %d' % (n, wtag, -zmin))
        for j in (3, 2, 1, 0):
            L.CheckLog.info('n=%d %s:   c_%d(lambda) = %s' % (n, wtag, j, sp.sstr(c[j])))
        if word == words[0]:
            reference[n] = c
        else:
            same = all(sp.expand(x - y) == 0 for x, y in zip(c, reference[n]))
            L.CheckLog.info('n=%d %s: coefficients identical to those of (1, 1, 0): %s' % (n, wtag, same))
        if word != words[0]:
            continue
        coeff_lists = [sp.Poly(cj, lam).all_coeffs()[::-1] if cj != 0 else [0] for cj in c]
        c0, c1, c2, c3 = coeff_lists
        comparisons = [
            ('-c_2/c_3', ratio_coeffs([-x for x in c2], c3, ORDER), F_coeffs(1, ORDER), 'F(mu)'),
            ('c_1/c_3', ratio_coeffs(c1, c3, ORDER), F_coeffs(-1, ORDER), 'F(-mu)'),
            ('-c_0/c_3', ratio_coeffs([-x for x in c0], c3, ORDER), [1] + [0] * (ORDER - 1), '1'),
        ]
        for name, found, exact, target in comparisons:
            j = first_departure(found, exact)
            if j is None:
                L.CheckLog.info('n=%d %s: %s = %s through mu^%d' % (n, wtag, name, target, ORDER - 1))
            else:
                L.CheckLog.info('n=%d %s: %s = %s + O(mu^%d); coefficient of mu^%d: %s (exact %s)'
                                % (n, wtag, name, target, j, j, sp.sstr(found[j]), sp.sstr(exact[j])))

log.finish()
