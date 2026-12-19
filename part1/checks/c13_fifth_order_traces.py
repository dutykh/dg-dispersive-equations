#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the middle trace of the LDG scheme for u_t + u_xxxxx = 0 (the proposition on the fifth-order
equation in the article).

Mathematics.  Cell size h = 1, cell energy ||u||^2 = u^H M u.  For the words (0, 1, c, 0, 1) and
(1, 0, c, 1, 0) the symbol is L = A_d1 A_d2 A_c A_d4 A_d5 and u_t = -L u.  With the middle variable
r = A_d4 A_d5 u and the Bloch jump J(v) = w^H v, w = rho - z^{-1} ell, the claim is
    2 Re(u^H M u_t) = (2c - 1) |J(r)|^2,
the Bloch form of (1/2) d/dt ||u||^2 = (c - 1/2) sum [r]^2.  As Hermitian forms, with G = -B_d1 A_d2 A_c A_d4 A_d5
(so that u^H M u_t = u^H G u) and Y = A_d4 A_d5, this is the matrix identity
    G + G^H = (2c - 1) Y^H w w^H Y,
checked entrywise as Laurent polynomials in z, conjugation on |z| = 1 being z -> 1/z, for a symbolic trace c,
n = 1..4, in the Legendre and Lagrange bases.  Second, the first-order dissipation sum of the two words is
c_n(0) + c_n(1) + c_n(c) + c_n(0) + c_n(1) = c_n(c), negative for c > 1/2 (the necessary conditions for stability of the article, part (i), M = 2).
Third, for n = 1 at z = 1 the Legendre coefficient vector of phi_1 is an eigenvector of L with the eigenvalue
6^5 (1 - 2c), which is -7776 for the published corner choice c = 1 of Yan and Shu (J. Sci. Comput. 17 (2002),
eq. (4.6)), and +7776 for the corrected choice c = 0.
"""

import sympy as sp

import ldg_symbol as L

log = L.CheckLog()
c = sp.Symbol('c')
z = L.Z

WORDS = {'0 1 c 0 1': (0, 1, c, 0, 1), '1 0 c 1 0': (1, 0, c, 1, 0)}

# (i) the energy identity as an identity of Hermitian forms
for basis in L.BASES:
    for n in range(1, 5):
        w = L.jump_vector(n, z, basis)
        wwH = w * L.hconj(w, z)
        for name, (d1, d2, d3, d4, d5) in WORDS.items():
            B1 = L.bloch_B(n, d1, z, basis)
            A2, A3, A4, A5 = (L.bloch_A(n, d, z, basis) for d in (d2, d3, d4, d5))
            G = -(B1 * A2 * A3 * A4 * A5)
            Y = A4 * A5
            lhs = G + L.hconj(G, z)
            rhs = (2 * c - 1) * L.hconj(Y, z) * wwH * Y
            log.check(L.is_zero_matrix(lhs - rhs),
                      'n=%d %s, word %s: G + G^H = (2c - 1) Y^H w w^H Y, so 2 Re(u^H M u_t) = (2c - 1)|J(r)|^2 '
                      '(symbolic c and z)' % (n, basis, name))

# (ii) the first-order dissipation sum
for n in range(1, 5):
    cn = lambda d: ((1 - d) + (-1)**(n + 1) * d) / ((1 - d) + (-1)**n * d)
    total = sp.simplify(cn(0) + cn(1) + cn(c) + cn(0) + cn(1) - cn(c))
    neg = all(sp.nsimplify(cn(sp.Rational(k, 7))) < 0 for k in (4, 5, 7, 9, 14, 30))
    log.check(total == 0 and neg,
              'n=%d: sum of c_n over the word equals c_n(c), negative for c = 4/7, 5/7, 1, 9/7, 2, 30/7' % n)

# (iii) degree one at zero phase
e1 = sp.Matrix([0, 1])
for name, word in WORDS.items():
    Lz = L.word_product(word, 1, z, 'legendre').subs(z, 1)
    Lz = Lz.applyfunc(sp.expand)
    ok = sp.expand((Lz * e1 - 6**5 * (1 - 2 * c) * e1).norm()) == 0
    lam_pub = sp.expand((Lz * e1)[1].subs(c, 1))
    lam_cor = sp.expand((Lz * e1)[1].subs(c, 0))
    log.check(ok and lam_pub == -7776 and lam_cor == 7776,
              'n=1, word %s, z = 1: L phi_1 = 6^5 (1 - 2c) phi_1; eigenvalue %s for c = 1 and %s for c = 0'
              % (name, lam_pub, lam_cor))

log.finish()
