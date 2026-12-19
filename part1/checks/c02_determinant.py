#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the determinant of the Bloch symbol of one DG derivative.

Mathematics.  The claim is the exact identity in (delta, z)
    det B_delta(z) = c_n (1 - z^{-1}) ((1 - delta) + (-1)^n delta z),    c_n != 0,
with c_n depending on the basis only.  Multiplying by z^{n+1}, it is equivalent to the polynomial
identity det(z B_delta(z)) = c_n z^n (z - 1) ((1 - delta) + (-1)^n delta z) in QQ[delta, z].
Two consequences of the structure of the cell matrices are checked as well.  In the Legendre basis D
is strictly upper triangular with D_{l-1,l} = 2, and the cofactor expansion of det(-D^T + w rho^T)
(B_0 = -D^T + (rho - z^{-1} ell) rho^T) gives c_n = prod_l D_{l-1,l} = 2^n.  Since B transforms as a
bilinear form, B_lag = T^T B_leg T with T the change of basis, so c_n(lagrange) = (det T)^2 c_n(legendre);
in the Lagrange basis at equally spaced nodes the values are c_1 = 1/2 and c_2 = 4/9.

Method.  The determinant of z B_delta(z) is computed exactly over QQ[delta, z] (DomainMatrix), divided
exactly by z^n (z - 1) ((1 - delta) + (-1)^n delta z); the check requires a zero remainder and a
nonzero constant quotient, which is c_n.  Legendre and Lagrange bases, n = 1..8.
"""

import sympy as sp
from sympy import Rational
from sympy.polys.domains import QQ
from sympy.polys.matrices import DomainMatrix

import ldg_symbol as L

log = L.CheckLog()
delta = sp.Symbol('delta')
z = L.Z
ring = QQ.poly_ring(delta, z)
found = {}

for basis in L.BASES:
    for n in range(1, 9):
        zB = (z * L.bloch_B(n, delta, z, basis)).applyfunc(sp.expand)
        X = DomainMatrix([[ring.from_sympy(zB[i, j]) for j in range(n + 1)] for i in range(n + 1)],
                         (n + 1, n + 1), ring)
        det = X.det()
        target = ring.from_sympy(sp.expand(z**n * (z - 1) * ((1 - delta) + (-1)**n * delta * z)))
        quotient, remainder = det.div(target)
        ok = remainder == ring.zero and quotient != ring.zero and quotient.is_ground
        c_n = ring.to_sympy(quotient) if ok else None
        found[(basis, n)] = c_n
        sign = '+' if n % 2 == 0 else '-'
        log.check(ok, 'n=%d %s: det B_delta(z) = c_n (1 - 1/z)((1 - delta) %s delta z) exactly in '
                  '(delta, z), c_n = %s' % (n, basis, sign, L.sstr(c_n)))

for n in range(1, 9):
    log.check(found[('legendre', n)] == 2**n, 'n=%d legendre: c_n = 2^n = %d' % (n, 2**n))
    T = L.change_of_basis(n)
    predicted = T.det()**2 * 2**n
    log.check(found[('lagrange', n)] == predicted,
              'n=%d lagrange: c_n = (det T)^2 2^n = %s' % (n, L.sstr(predicted)))

log.check(found[('lagrange', 1)] == Rational(1, 2), 'n=1 lagrange: c_1 = 1/2')
log.check(found[('lagrange', 2)] == Rational(4, 9), 'n=2 lagrange: c_2 = 4/9')

log.finish()
