#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the energy identity of the Airy LDG scheme in Bloch form.

Mathematics.  Cell size h = 1, cell energy ||u||^2 = u^H M u.  With q = A_g u, p = A_b q,
u_t = -A_a p and z on the unit circle, the claim is
    2 Re(u^H M u_t) = (1 - 2b) |J(q)|^2 - 2 (1 - a - g) Re(conj(J(u)) J(p)),
where J(v) = rho^T v - z ell^T v = w^H v is the jump v(x^-) - v(x^+) at the right interface in Bloch
form.  It follows from M A_delta = B_delta = S + (1/2 - delta) w w^H with S skew-Hermitian (c01): the
skew parts cancel in pairs and only the rank-one parts survive.  Hence the energy-stable family
b ⩾ 1/2, a + g = 1, and conservation for b = 1/2, a + g = 1.

Method.  Two exact and independent formulations, symbolic a, b, g, n = 1..3.
  (i)  Hermitian forms.  Both sides are Hermitian forms u^H X u; with G = -B_a A_b A_g (so that
       u^H M u_t = u^H G u) and W = w w^H A_b A_g, the identity is the matrix identity
           G + G^H = (1 - 2b) A_g^H w w^H A_g - (1 - a - g) (W + W^H),
       checked entrywise as Laurent polynomials in z, conjugation on |z| = 1 being z -> 1/z.
       Legendre and Lagrange bases.
  (ii) Real coordinates.  u = x + i y with real symbol vectors x, y, and the rational parametrisation
       z = (1 - t^2 + 2 i t)/(1 + t^2), 1/z = conj(z) = (1 - t^2 - 2 i t)/(1 + t^2), t real.  With
       s = 1 + t^2, every quantity is made polynomial (s B_delta, s q, s^2 p, s^3 u_t, s J(.)), the
       identity is multiplied by s^4, Re X = (X + conj X)/2 with SymPy's conjugate on real symbols,
       and the difference of the two sides is expanded to the zero polynomial in (x, y, t, a, b, g).
       Legendre basis.
"""

import sympy as sp

import ldg_symbol as L

log = L.CheckLog()
a, b, g = sp.symbols('a b g')
z = L.Z

# (i) Hermitian matrix identity, conj(z) = 1/z
for basis in L.BASES:
    for n in range(1, 4):
        Aa, Ab, Ag = (L.bloch_A(n, d, z, basis) for d in (a, b, g))
        Ba = L.bloch_B(n, a, z, basis)
        w = L.jump_vector(n, z, basis)
        wwH = w * L.hconj(w, z)
        G = -(Ba * Ab * Ag)
        W = wwH * Ab * Ag
        lhs = G + L.hconj(G, z)
        rhs = (1 - 2 * b) * L.hconj(Ag, z) * wwH * Ag - (1 - a - g) * (W + L.hconj(W, z))
        log.check(L.is_zero_matrix(lhs - rhs),
                  'n=%d %s: G + G^H = (1-2b) A_g^H w w^H A_g - (1-a-g)(W + W^H) as Hermitian forms '
                  '(symbolic a, b, g, z)' % (n, basis))

# (ii) real and imaginary parts, rational parametrisation of the unit circle
t = sp.Symbol('t', real=True)
ar, br, gr = sp.symbols('a b g', real=True)
s = 1 + t**2
z_num = 1 - t**2 + 2 * sp.I * t          # z = z_num / s
z_inv_num = 1 - t**2 - 2 * sp.I * t      # 1/z = conj(z) = z_inv_num / s


def scaled_B(n, delta):
    """s B_delta(z) on the circle, a polynomial matrix in t: each entry of B_delta is
    c_{-1} z^{-1} + c_0 + c_1 z, hence s B = c_{-1} z_inv_num + c_0 s + c_1 z_num."""
    B = L.bloch_B(n, delta, z, 'legendre')

    def entry(e):
        poly = sp.Poly(sp.expand(e * z), z)          # c_{-1} + c_0 z + c_1 z^2
        if poly.degree() > 2:
            raise ValueError('entry of B_delta is not of degree -1..1 in z')
        c_m1, c_0, c_1 = (poly.coeff_monomial(z**k) for k in range(3))
        return sp.expand(c_m1 * z_inv_num + c_0 * s + c_1 * z_num)

    return B.applyfunc(entry)


def re(expr):
    expr = sp.expand(expr)
    return sp.expand((expr + sp.conjugate(expr)) / 2)


for n in range(1, 4):
    M, _, rho, ell = L.cell_matrices(n, 'legendre')
    Minv = L.mass_inverse(n, 'legendre')
    x = sp.Matrix(sp.symbols('x0:%d' % (n + 1), real=True))
    y = sp.Matrix(sp.symbols('y0:%d' % (n + 1), real=True))
    u = x + sp.I * y
    sBa, sBb, sBg = (scaled_B(n, d) for d in (ar, br, gr))
    sq = (Minv * sBg * u).applyfunc(sp.expand)                 # s q
    s2p = (Minv * sBb * sq).applyfunc(sp.expand)               # s^2 p
    s3ut = (-(Minv * sBa * s2p)).applyfunc(sp.expand)          # s^3 u_t
    sJ = lambda v: sp.expand((s * rho.T * v - z_num * ell.T * v)[0, 0])   # s J(v)
    uH = u.H
    lhs = 2 * re(s * (uH * M * s3ut)[0, 0])                    # s^4 * 2 Re(u^H M u_t)
    Jq = sJ(sq)                                                # s^2 J(q)
    Ju = sJ(u)                                                 # s J(u)
    Jp = sJ(s2p)                                               # s^3 J(p)
    rhs = (1 - 2 * br) * sp.expand(Jq * sp.conjugate(Jq)) - 2 * (1 - ar - gr) * re(sp.conjugate(Ju) * Jp)
    difference = sp.expand(lhs - rhs)
    nterms = len(sp.Add.make_args(sp.expand(lhs)))
    log.check(difference == 0,
              'n=%d legendre: 2 Re(u^H M u_t) = (1-2b)|J(q)|^2 - 2(1-a-g) Re(conj(J(u)) J(p)), '
              'u = x + i y, z = (1-t^2+2it)/(1+t^2) (polynomial identity, %d terms)' % (n, nterms))

log.finish()
