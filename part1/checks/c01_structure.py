#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the rank-one structure of the first-order Bloch symbol, and of its independence of the basis.

Mathematics.  With S = B_{1/2} (central trace) and w = rho - z^{-1} ell, so that on |z| = 1
w^H = rho^T - z ell^T, the claim is
    (1) B_delta = S + (1/2 - delta) w w^H              for every delta,
    (2) S^H = -S                                       (S skew-Hermitian on |z| = 1),
    (3) B_{1-delta} = -B_delta^H,
and, in terms of the M-adjoint X^dag = M^{-1} X^H M of the cell inner product,
    (4) A_{1-delta} = -A_delta^dag, hence A_1 A_1 A_0 = A^dag A^dag A with A = A_0,
which is the form of the Airy operator for the traces (alpha, beta, gamma) = (1, 1, 0).  In a nodal
basis containing the end points, rho = e_n and ell = e_0, so w = e_n - z^{-1} e_0.  Finally the
dispersion relation does not depend on the basis of P_n:
    (5) A^lag_delta = T^{-1} A^leg_delta T, with T the change of basis (u_leg = T u_lag),
    (6) det(lambda I - A_a A_b A_g) is the same polynomial in both bases.

Method.  Exact matrices over QQ with symbolic delta and z; the conjugate transpose on the unit
circle is taken by the substitution z -> 1/z (all parameters real).  Identities (1)-(5) are checked
entrywise for n = 1..5 and symbolic delta, in the Legendre and Lagrange bases.  Identity (6) is
checked for n = 1..4 with symbolic a, b, g by comparing the coefficients of det(Lambda I - z^3 L)
over QQ[a, b, g, z].
"""

import sympy as sp
from sympy import Rational

import ldg_symbol as L

log = L.CheckLog()
delta = sp.Symbol('delta')
a, b, g = sp.symbols('a b g')
z = L.Z
half = Rational(1, 2)

for basis in L.BASES:
    for n in range(1, 6):
        M, D, rho, ell = L.cell_matrices(n, basis)
        B = L.bloch_B(n, delta, z, basis)
        S = L.central_part(n, z, basis)
        w = L.jump_vector(n, z, basis)
        wH = L.hconj(w, z)
        tag = 'n=%d %s:' % (n, basis)

        ok = L.is_zero_matrix(wH - (rho.T - z * ell.T)) and \
            L.is_zero_matrix(B - (S + (half - delta) * w * wH))
        log.check(ok, '%s B_delta = S + (1/2 - delta) w w^H, w = rho - z^-1 ell, w^H = rho^T - z ell^T'
                  % tag)

        log.check(L.is_zero_matrix(L.hconj(S, z) + S), '%s S^H = -S under conj(z) = 1/z' % tag)

        B_reflected = L.bloch_B(n, 1 - delta, z, basis)
        log.check(L.is_zero_matrix(B_reflected + L.hconj(B, z)), '%s B_{1-delta} = -(B_delta)^H' % tag)

        A = L.bloch_A(n, delta, z, basis)
        A_reflected = L.bloch_A(n, 1 - delta, z, basis)
        A0 = L.bloch_A(n, 0, z, basis)
        A1 = L.bloch_A(n, 1, z, basis)
        A0dag = L.m_adjoint(A0, n, z, basis)
        ok = L.is_zero_matrix(A_reflected + L.m_adjoint(A, n, z, basis)) and \
            L.is_zero_matrix(A1 * A1 * A0 - A0dag * A0dag * A0)
        log.check(ok, '%s A_{1-delta} = -(A_delta)^dag and A_1 A_1 A_0 = A^dag A^dag A, A = A_0' % tag)

        if basis == 'lagrange':
            e = sp.eye(n + 1)
            ok = rho == e[:, n] and ell == e[:, 0]
            log.check(ok, '%s nodal basis: rho = e_n, ell = e_0, so w = e_n - z^-1 e_0' % tag)

for n in range(1, 6):
    T = L.change_of_basis(n)
    A_leg = L.bloch_A(n, delta, z, 'legendre')
    A_lag = L.bloch_A(n, delta, z, 'lagrange')
    ok = L.is_zero_matrix(T * A_lag - A_leg * T)
    log.check(ok, 'n=%d: A^lag_delta = T^-1 A^leg_delta T (symbolic delta), det T = %s'
              % (n, L.sstr(T.det())))

for n in range(1, 5):
    cp_leg, ring_leg, _ = L.charpoly_scaled((a, b, g), n, 'legendre')
    cp_lag, ring_lag, _ = L.charpoly_scaled((a, b, g), n, 'lagrange')
    ok = ring_leg == ring_lag and cp_leg == cp_lag
    nterms = sum(len(c.terms()) for c in cp_leg)
    log.check(ok, 'n=%d: det(lambda I - A_a A_b A_g) identical in the Legendre and Lagrange bases '
              '(symbolic a, b, g; %d terms over QQ[a,b,g,z])' % (n, nterms))

log.finish()
