#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the stationary Bloch modes at z = 1 and z = -1.

Mathematics.  A stationary Bloch mode of the DG derivative is a kernel vector of B_delta(z) (equivalently
of A_delta = M^{-1} B_delta).  By the determinant formula of c02, on the unit circle det B_delta vanishes
only at z = 1 and, for delta = 1/2, at z = (-1)^{n+1}.  The claim checked here is the exact kernel:
  * at z = 1 the kernel is the constants (dimension 1), unless delta = 1/2 and n is odd, where it is
    spanned by the constants and phi_n (dimension 2);
  * at z = -1 the kernel is trivial, unless delta = 1/2 and n is even, where it is spanned by phi_n.
The vector phi_n (the top Legendre polynomial) is in the kernel for the central trace because its
end values phi_n(1) = 1 and z phi_n(0) = z (-1)^n cancel in the average exactly when z = (-1)^{n+1},
and int phi_n v' = 0 for every v in P_n.  In the Lagrange basis the same functions are represented by
their nodal values, the coefficient vectors T^{-1} e_0 and T^{-1} e_n.

For the Airy product L = A_a A_b A_g, the single-factor result predicts
    dim ker L(z) = max(dim ker A_a(z), dim ker A_b(z), dim ker A_g(z))      for z = 1 and z = -1,
which is 1 + [n odd and a central trace] at z = 1, and [n even and a central trace] at z = -1.  (The
kernel of a product is not the sum of the kernels: the range of A_delta(1) consists of mean-zero
functions, and for the central trace A_{1/2} is M-skew-adjoint, so its kernel and range are
M-orthogonal; hence the extra vectors of different factors do not chain.)

Method.  Exact rational matrices at z = 1 and z = -1; ranks and null spaces over QQ (DomainMatrix);
span equalities by rank comparison.  delta in {0, 1/4, 1/2, 3/4, 1}, n = 1..6, both bases; the product
for a list of rational triples, n = 1..6, Legendre basis (the kernel dimension does not depend on the
basis, by the similarity checked in c01).
"""

import sympy as sp
from sympy import Rational
from sympy.polys.domains import QQ
from sympy.polys.matrices import DomainMatrix

import ldg_symbol as L

log = L.CheckLog()
half = Rational(1, 2)


def dm(X):
    """Exact rational DomainMatrix of a SymPy matrix."""
    return DomainMatrix([[QQ.from_sympy(e) for e in row] for row in X.tolist()], X.shape, QQ)


def kernel_dim(X):
    return X.shape[1] - dm(X).rank()


def kernel_basis(X):
    """Columns spanning the exact null space of X (as a SymPy matrix, possibly with zero columns)."""
    ns = dm(X).nullspace()          # rows of ns span the kernel
    if ns.shape[0] == 0:
        return sp.zeros(X.shape[1], 0)
    return ns.to_Matrix().T


def same_span(K, V):
    """K and V (column matrices) span the same space."""
    if K.shape[1] == 0 or V.shape[1] == 0:
        return K.shape[1] == V.shape[1] == 0
    rk = lambda X: dm(X).rank()
    return rk(K) == rk(V) == rk(K.row_join(V))


traces = [Rational(0), Rational(1, 4), half, Rational(3, 4), Rational(1)]
single = {}

for basis in L.BASES:
    for n in range(1, 7):
        e = sp.eye(n + 1)
        Tinv = L.change_of_basis(n).inv()
        to_basis = (lambda v: v) if basis == 'legendre' else (lambda v: Tinv * v)
        const_vec = to_basis(e[:, 0])
        top_vec = to_basis(e[:, n])
        for d in traces:
            B1, Bm = L.bloch_B(n, d, 1, basis), L.bloch_B(n, d, -1, basis)
            K1, Km = kernel_basis(B1), kernel_basis(Bm)
            annihilated = all(x == 0 for x in B1 * K1) and all(x == 0 for x in Bm * Km)
            # dimensions of ker B and ker A = ker M^{-1} B coincide; both are recorded
            dA1 = kernel_dim(L.bloch_A(n, d, 1, basis))
            dAm = kernel_dim(L.bloch_A(n, d, -1, basis))
            single[(basis, n, d, 1)] = dA1
            single[(basis, n, d, -1)] = dAm
            central = d == half
            if central and n % 2 == 1:
                ok1 = K1.shape[1] == 2 and dA1 == 2 and same_span(K1, const_vec.row_join(top_vec))
                ok2 = Km.shape[1] == 0 and dAm == 0
                text = 'dim ker B(1) = 2 = span{constants, phi_n}, dim ker B(-1) = 0'
            elif central:
                ok1 = K1.shape[1] == 1 and dA1 == 1 and same_span(K1, const_vec)
                ok2 = Km.shape[1] == 1 and dAm == 1 and same_span(Km, top_vec)
                text = 'dim ker B(1) = 1 = constants, dim ker B(-1) = 1 = span{phi_n}'
            else:
                ok1 = K1.shape[1] == 1 and dA1 == 1 and same_span(K1, const_vec)
                ok2 = Km.shape[1] == 0 and dAm == 0
                text = 'dim ker B(1) = 1 = constants, dim ker B(-1) = 0'
            log.check(ok1 and ok2 and annihilated, 'n=%d %s delta=%s: %s' % (n, basis, L.sstr(d), text))

triples = [
    (1, 1, 0), (0, 1, 1), (1, 0, 1), (0, 0, 0), (1, 1, Rational(1, 4)),
    (Rational(3, 4), Rational(3, 4), Rational(1, 4)), (1, 1, Rational(3, 4)), (Rational(1, 3), 2, Rational(-1, 5)),
    (half, 1, 0), (1, half, 0), (1, 1, half), (Rational(3, 4), Rational(1, 4), half),
    (half, half, 0), (half, 0, half), (0, half, half), (half, half, half),
]

for n in range(1, 7):
    e = sp.eye(n + 1)
    for word in triples:
        word = tuple(Rational(x) for x in word)
        results = []
        ok = True
        for zval in (1, -1):
            Lz = L.word_product(word, n, zval, 'legendre')
            dim = kernel_dim(Lz)
            factor_dims = []
            for d in word:
                key = ('legendre', n, d, zval)
                if key not in single:
                    single[key] = kernel_dim(L.bloch_A(n, d, zval, 'legendre'))
                factor_dims.append(single[key])
            predicted = max(factor_dims)
            has_central = half in word
            closed_form = (1 + (n % 2 == 1 and has_central)) if zval == 1 else int(n % 2 == 0 and has_central)
            ok = ok and dim == predicted == closed_form
            if zval == 1:
                ok = ok and all(x == 0 for x in Lz * e[:, 0])      # the constants are stationary
            results.append('dim ker L(%d) = %d (predicted %d)' % (zval, dim, predicted))
        log.check(ok, 'n=%d Airy (a,b,g)=(%s): %s' % (n, ', '.join(L.sstr(x) for x in word),
                                                       ', '.join(results)))

log.finish()
