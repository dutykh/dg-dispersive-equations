#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the kernel vector, of the two proofs of the determinant formula, and of the alternative proof of
the first term of the one-factor law.

Mathematics.
  (a)  For delta != 0 and z* = -(-1)^n (1 - delta)/delta, the top Legendre polynomial phi_n spans the kernel
       of A_delta(z*); for n odd, delta = 1/2, z = 1, the kernel is spanned by 1 and phi_n.
  (b)  (first proof) In the monomial basis the differentiation D has adj D = (-1)^n n! E_{0n}; the point-value
       representers ell (at 0) and r (at 1) have leading coefficients (2n+1)(-1)^n (2n)!/(n!)^2 and
       (2n+1)(2n)!/(n!)^2, so that det A_0(z) = kappa_n (1 - 1/z), det A_1(z) = (-1)^n kappa_n (z - 1),
       kappa_n = (2n+1)!/n!, and det A_delta is affine in delta.
       (second proof) In the Legendre basis K_lk = <phi_k', phi_l> + phi_k(0) phi_l(0) equals 1 for l <= k and
       (-1)^(k+l) for l > k, det K = 2^n, and kappa_n = 2^n prod_l (2l+1).
  (c)  F_delta(mu, z) = det(mu - A_delta(z)) = P_delta(mu) + (1 - delta) B(mu)/z - delta C(mu) z with
       B(0) = (-1)^n kappa_n and C(0) = kappa_n; on the exact wave
       F_delta(mu, e^mu) = ((1 - delta) + (-1)^(n+1) delta) (n+1)!/(2n+2)! mu^(2n+2) + O(mu^(2n+3));
       and -[theta^(2n+2)] F_delta(i theta, e^(i theta)) / d_s G(0,0) = C_n c_n(delta), the first term of
       the physical eigenvalue mu_delta - i theta.

Method.  Exact rational arithmetic in SymPy with a symbolic trace delta; n = 1..6 for (a) and (b), n = 1..4
for (c) (series of the exponential to order 2n+3).
"""

import sympy as sp

import ldg_symbol as L

log = L.CheckLog()
xi, mu, d, th = sp.symbols('xi mu delta theta')
z = L.Z


def legendre01(l):
    return sp.expand(sp.legendre(l, 2 * xi - 1))


for n in range(1, 7):
    kappa = sp.factorial(2 * n + 1) / sp.factorial(n)
    A = lambda delta, zz=z: L.bloch_A(n, delta, zz)          # Legendre basis, phi_l = e_l
    # ---------------------------------------------------------------- (a): the kernel vector
    zs = -(-1) ** n * (1 - d) / d
    en = sp.zeros(n + 1, 1)
    en[n] = 1
    v = sp.simplify(A(d, zs) * en)
    log.check(all(sp.simplify(c) == 0 for c in v), 'kernel n=%d: A_delta(z*) phi_n = 0 for symbolic delta' % n)
    if n % 2 == 1:
        A1 = A(sp.Rational(1, 2), 1)
        e0 = sp.zeros(n + 1, 1)
        e0[0] = 1
        log.check(A1 * e0 == sp.zeros(n + 1, 1) and A1 * en == sp.zeros(n + 1, 1) and A1.rank() == n - 1,
                  'kernel n=%d: kernel of A_1/2(1) is spanned by 1 and phi_n' % n)
    # ---------------------------------------------------------------- (b): first proof
    D = sp.Matrix(n + 1, n + 1, lambda i, k: k if i == k - 1 else 0)
    E = sp.zeros(n + 1)
    E[0, n] = (-1) ** n * sp.factorial(n)
    log.check(D.adjugate() == E, 'determinant n=%d: adj D = (-1)^n n! E_0n in the monomial basis' % n)
    ell = sum((2 * l + 1) * (-1) ** l * legendre01(l) for l in range(n + 1))
    r = sum((2 * l + 1) * legendre01(l) for l in range(n + 1))
    lead = (2 * n + 1) * sp.factorial(2 * n) / sp.factorial(n) ** 2
    log.check(sp.Poly(ell, xi).coeff_monomial(xi ** n) == (-1) ** n * lead
              and sp.Poly(r, xi).coeff_monomial(xi ** n) == lead,
              'determinant n=%d: leading coefficients of the point-value representers' % n)
    det0, det1 = sp.factor(A(0).det()), sp.factor(A(1).det())
    detd = sp.factor(A(d).det())
    log.check(sp.simplify(det0 - kappa * (1 - 1 / z)) == 0 and sp.simplify(det1 - (-1) ** n * kappa * (z - 1)) == 0
              and sp.simplify(detd - ((1 - d) * det0 + d * det1)) == 0,
              'determinant n=%d: det A_0, det A_1 and affinity in delta, kappa_n = %s' % (n, kappa))
    # ---------------------------------------------------------------- (b): second proof
    phi = [legendre01(l) for l in range(n + 1)]
    K = sp.Matrix(n + 1, n + 1, lambda l, k: sp.integrate(sp.diff(phi[k], xi) * phi[l], (xi, 0, 1))
                  + phi[k].subs(xi, 0) * phi[l].subs(xi, 0))
    pattern = sp.Matrix(n + 1, n + 1, lambda l, k: 1 if l <= k else (-1) ** (k + l))
    log.check(K == pattern and K.det() == 2 ** n
              and 2 ** n * sp.prod([2 * l + 1 for l in range(n + 1)]) == kappa,
              'determinant n=%d: Legendre matrix of u -> u\' + u(0) ell, det K = 2^n, kappa_n = 2^n prod(2l+1)' % n)

for n in range(1, 5):
    kappa = sp.factorial(2 * n + 1) / sp.factorial(n)
    Cn = sp.Rational(1, 2) * (sp.factorial(n) / sp.factorial(2 * n + 1)) ** 2
    cn = ((1 - d) + (-1) ** (n + 1) * d) / ((1 - d) + (-1) ** n * d)
    F = sp.expand(sp.cancel((mu * sp.eye(n + 1) - L.bloch_A(n, d, z)).det() * z))   # z F, a polynomial in z
    Bm, Cm = F.coeff(z, 0), -F.coeff(z, 2)
    log.check(sp.simplify(Bm.subs(mu, 0) - (1 - d) * (-1) ** n * kappa) == 0
              and sp.simplify(Cm.subs(mu, 0) - d * kappa) == 0
              and all(F.coeff(z, j) == 0 for j in range(3, 2 * n + 6)),
              'first term n=%d: F_delta = P + (1-delta) B/z - delta C z with B(0) = (-1)^n kappa_n, C(0) = kappa_n' % n)
    Fexact = sp.expand(sp.series((F / z).subs(z, sp.exp(mu)), mu, 0, 2 * n + 3).removeO())
    lead = ((1 - d) + (-1) ** (n + 1) * d) * sp.factorial(n + 1) / sp.factorial(2 * n + 2)
    log.check(all(sp.simplify(Fexact.coeff(mu, k)) == 0 for k in range(2 * n + 2))
              and sp.simplify(Fexact.coeff(mu, 2 * n + 2) - lead) == 0,
              'first term n=%d: residual of the exact wave, leading coefficient ((1-delta)+(-1)^(n+1) delta)(n+1)!/(2n+2)!' % n)
    dsG = sp.simplify(Bm.subs(mu, 0) + Cm.subs(mu, 0))       # (1-delta) B(0) + delta C(0)
    first = sp.simplify(-lead * sp.I ** (2 * n + 2) / dsG)
    log.check(sp.simplify(first - Cn * cn) == 0, 'first term n=%d: mu_delta - i theta = C_n c_n(delta) theta^(2n+2) + ...' % n)

log.finish()
