#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the cyclic invariance of the Airy dispersion relation, which holds for the spectra only, and of the
reflection invariance that completes it.

Mathematics.  For square matrices X and Y, XY and YX have the same characteristic polynomial; with
X = A_a and Y = A_b A_g this gives
    det(lambda I - A_a A_b A_g) = det(lambda I - A_b A_g A_a) = det(lambda I - A_g A_a A_b)
for every z and every degree n, so the cyclic permutations of (alpha, beta, gamma) share their
dispersion relation (Le Roux 2022, Property 2, states it from Maple computations for 1 ⩽ n ⩽ 16).  The
products themselves are different matrices, so the identity concerns spectra, not operators; the L^2
behaviour of the three products, which can differ (transient growth), is not examined here.

Reflection.  The reflection xi -> 1 - xi of the cell acts on the Legendre basis as P = diag((-1)^l), and
P D P = -D, P rho = ell, P ell = rho, P M P = M.  Hence P B_delta(z) P = -B_{1-delta}(1/z), and with
B_{1-delta}(z) = -B_delta(z)^H (c01), whose entries have real coefficients, this is
    P B_delta(z) P = B_delta(z)^T,    so    A_delta(z)^T = Q A_delta(z) Q^{-1},   Q = M P,
with Q independent of delta.  Transposing a word therefore gives a matrix similar to the reversed word:
(A_{d_1} ... A_{d_N})^T = Q A_{d_N} ... A_{d_1} Q^{-1}, and every word shares its characteristic
polynomial with its reverse.  Together with the cyclic invariance, the dispersion relation of a word
depends only on its class under rotations and reflection (the dihedral group).  For N = 3 this group is
all of S_3: the Airy dispersion relation is a symmetric function of (alpha, beta, gamma).  For N = 4 it
is not the full symmetric group, and a transposition of two neighbouring traces changes the relation.

Method.  Exact characteristic polynomials of z^N L over QQ[a, b, g, z] with symbolic traces
(DomainMatrix), compared coefficient by coefficient: the cyclic shifts of (a, b, g) and their reverses
(g, b, a), (a, g, b), (b, a, g), n = 1..3, Legendre basis.  The reflection identity P B_delta P = B_delta^T and the
similarity A_delta^T = Q A_delta Q^{-1} entrywise for symbolic delta and z, n = 1..5.  For N = 4, the
rational word (1/3, 2, -1/2, 3/5) against its reverse and against the swap of its first two traces,
n = 1..3.
"""

import sympy as sp
from sympy import Rational as R

import ldg_symbol as L

log = L.CheckLog()
a, b, g = sp.symbols('a b g')
delta = sp.Symbol('delta')

for n in range(1, 4):
    cp0, ring0, _ = L.charpoly_scaled((a, b, g), n)
    nterms = sum(len(c.terms()) for c in cp0)
    cp1, ring1, _ = L.charpoly_scaled((b, g, a), n)
    cp2, ring2, _ = L.charpoly_scaled((g, a, b), n)
    log.check(ring0 == ring1 and cp0 == cp1,
              'n=%d: det(lambda - A_a A_b A_g) = det(lambda - A_b A_g A_a), symbolic a, b, g (%d terms)'
              % (n, nterms))
    log.check(ring0 == ring2 and cp0 == cp2,
              'n=%d: det(lambda - A_a A_b A_g) = det(lambda - A_g A_a A_b), symbolic a, b, g' % n)
    reversed_words = [(g, b, a), (a, g, b), (b, a, g)]
    ok = all(L.charpoly_scaled(word, n)[0] == cp0 for word in reversed_words)
    log.check(ok, 'n=%d: the reverses (g,b,a), (a,g,b), (b,a,g) of the cyclic shifts have the same '
              'characteristic polynomial (all six permutations agree)' % n)
    X0, _, _ = L.scaled_word_matrix((a, b, g), n)
    X1, _, _ = L.scaled_word_matrix((b, g, a), n)
    log.check(X0 != X1, 'n=%d: A_a A_b A_g and A_b A_g A_a are different matrices' % n)

for n in range(1, 6):
    P = sp.diag(*[(-1)**l for l in range(n + 1)])
    M = L.cell_matrices(n)[0]
    B = L.bloch_B(n, delta)
    A = L.bloch_A(n, delta)
    Q = M * P
    ok = L.is_zero_matrix(P * B * P - B.T) and L.is_zero_matrix(A.T * Q - Q * A)
    log.check(ok, 'n=%d: P B_delta P = B_delta^T and A_delta^T = Q A_delta Q^-1, Q = M P, P = diag((-1)^l) '
              '(symbolic delta, z)' % n)

word4 = (R(1, 3), 2, R(-1, 2), R(3, 5))
swapped4 = (word4[1], word4[0], word4[2], word4[3])
for n in range(1, 4):
    cp, _, _ = L.charpoly_scaled(word4, n)
    ok = L.charpoly_scaled(word4[::-1], n)[0] == cp and L.charpoly_scaled(swapped4, n)[0] != cp
    log.check(ok, 'n=%d: N=4 word (1/3, 2, -1/2, 3/5): its reverse has the same characteristic polynomial, '
              'the swap of its first two traces does not' % n)

log.finish()
