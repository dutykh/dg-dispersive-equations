#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Exact Bloch symbols of LDG derivatives on the reference cell, shared by the checks c01-c08.

The definitions follow CONVENTIONS.md exactly.  Everything is exact: rational numbers, polynomials over QQ, and Gaussian
rationals QQ<I> for power series in theta.

Reference cell and bases.  On [0, 1] the space P_n carries one of two bases:
  'legendre'  the shifted Legendre polynomials phi_l(xi) = P_l(2 xi - 1), l = 0..n, so that
              phi_l(1) = 1 and phi_l(0) = (-1)^l;
  'lagrange'  the Lagrange polynomials on the n + 1 equispaced nodes xi_i = i/n, i = 0..n,
              end points included.
Cell matrices M_lr = int_0^1 phi_l phi_r dxi and D_lr = int_0^1 phi_l phi_r' dxi, boundary vectors
rho_l = phi_l(1) (right-end values) and ell_l = phi_l(0) (left-end values), all computed by exact
integration of polynomials with rational coefficients.

Bloch symbol.  For the trace chi* = (1 - delta) chi^- + delta chi^+ and the Bloch multiplier
z = exp(i theta),
    B_delta(z) = -D^T + rho ((1 - delta) rho^T + delta z ell^T) - ell ((1 - delta) z^{-1} rho^T + delta ell^T),
    A_delta(z) = M^{-1} B_delta(z)                                  (cell size h = 1).
A word of traces (d_1, ..., d_N) gives the product L(z) = A_{d_1}(z) A_{d_2}(z) ... A_{d_N}(z), with
d_1 leftmost (the factor A_{d_N} acts first); u_t = -L u is the Bloch form of u_t + d_x^N u = 0, and
its physical eigenvalue approximates (i theta)^N.  The Airy operator is the word (alpha, beta, gamma).

Unit-circle conjugation.  On |z| = 1 one has conj(z) = 1/z.  The function hconj forms the conjugate
transpose of a matrix whose entries are Laurent polynomials in z with real parameters, by the exact
substitution z -> 1/z, i -> -i.

Characteristic polynomials.  The matrix z B_delta(z) is a polynomial in z, so z^N L(z) has polynomial
entries; its characteristic polynomial det(Lambda I - z^N L) is computed exactly over QQ[params, z]
with SymPy's DomainMatrix.  Writing Lambda = z^N lambda,
    z^{N(n+1)} det(lambda I - L(z)) = sum_j cp_j(z) z^{N(n+1-j)} lambda^{n+1-j},
and removing the common power of z gives P(lambda, z) = z^k det(lambda I - L(z)), a polynomial in
lambda and z with rational coefficients (and polynomial in any symbolic trace).

Series in theta.  z^m = exp(i m theta) is expanded as a truncated power series with exact Gaussian
rational coefficients.  When lambda = 0 is a simple eigenvalue of L(1), the physical branch
lambda(theta), the root of det(lambda I - L(exp(i theta))) = 0 through lambda(0) = 0, is analytic in
theta (implicit function theorem); it is computed by Newton's iteration on truncated series, whose
fixed point is exact modulo theta^order.  The relative error eps(theta) is defined by
lambda(theta) = (i theta)^N (1 + eps(theta)).
"""

import functools
import sys
from fractions import Fraction

import sympy as sp
from sympy import ImmutableMatrix, Rational
from sympy.polys.domains import QQ, QQ_I
from sympy.polys.matrices import DomainMatrix

XI = sp.Symbol('xi')        # coordinate on the reference cell [0, 1]
Z = sp.Symbol('z')          # Bloch multiplier, z = exp(i theta)
LAM = sp.Symbol('lambda')   # spectral variable

BASES = ('legendre', 'lagrange')


def exact(x):
    """Return x as an exact SymPy number or expression; floating-point input is refused."""
    if isinstance(x, float):
        raise TypeError('floating-point input is not allowed in exact computations')
    if isinstance(x, Fraction):
        return Rational(x.numerator, x.denominator)
    x = sp.sympify(x)
    if x.atoms(sp.Float):
        raise TypeError('floating-point input is not allowed in exact computations')
    return x


# ===========================================================================
# Bases and cell matrices on the reference cell [0, 1]
# ===========================================================================

def basis_polys(n, basis='legendre'):
    """Basis of P_n on [0, 1] as SymPy Polys in XI over QQ."""
    if basis == 'legendre':
        return [sp.Poly(sp.legendre(l, 2 * XI - 1), XI, domain=QQ) for l in range(n + 1)]
    if basis == 'lagrange':
        if n < 1:
            raise ValueError('the equispaced Lagrange basis needs degree n at least 1')
        nodes = [Rational(i, n) for i in range(n + 1)]
        polys = []
        for i in range(n + 1):
            p = sp.Poly(1, XI, domain=QQ)
            for j in range(n + 1):
                if j != i:
                    p = p * sp.Poly((XI - nodes[j]) / (nodes[i] - nodes[j]), XI, domain=QQ)
            polys.append(p)
        return polys
    raise ValueError('unknown basis %r' % (basis,))


def _integral01(p):
    """Exact integral over [0, 1] of a Poly in XI."""
    q = p.integrate()
    return exact(q.eval(1) - q.eval(0))


@functools.lru_cache(maxsize=None)
def cell_matrices(n, basis='legendre'):
    """Return (M, D, rho, ell) on [0, 1]: M_lr = int phi_l phi_r, D_lr = int phi_l phi_r',
    rho_l = phi_l(1), ell_l = phi_l(0), as immutable exact matrices."""
    phi = basis_polys(n, basis)
    dphi = [p.diff(XI) for p in phi]
    size = n + 1
    M = ImmutableMatrix(size, size, lambda l, r: _integral01(phi[l] * phi[r]))
    D = ImmutableMatrix(size, size, lambda l, r: _integral01(phi[l] * dphi[r]))
    rho = ImmutableMatrix(size, 1, lambda l, _: exact(phi[l].eval(1)))
    ell = ImmutableMatrix(size, 1, lambda l, _: exact(phi[l].eval(0)))
    return M, D, rho, ell


@functools.lru_cache(maxsize=None)
def mass_inverse(n, basis='legendre'):
    """Exact inverse of the cell mass matrix M."""
    return ImmutableMatrix(cell_matrices(n, basis)[0].inv())


@functools.lru_cache(maxsize=None)
def change_of_basis(n):
    """Matrix T with phi^lag_j = sum_l T_lj phi^leg_l; coefficient vectors obey u_leg = T u_lag,
    hence A_lag = T^{-1} A_leg T for every DG derivative.  T_lj = (2l + 1) int phi^leg_l phi^lag_j."""
    leg = basis_polys(n, 'legendre')
    lag = basis_polys(n, 'lagrange')
    return ImmutableMatrix(n + 1, n + 1,
                           lambda l, j: (2 * l + 1) * _integral01(leg[l] * lag[j]))


# ===========================================================================
# Bloch symbols
# ===========================================================================

def _expand(X):
    return ImmutableMatrix(X.applyfunc(sp.expand))


def bloch_B(n, delta, z=Z, basis='legendre'):
    """B_delta(z) = -D^T + rho((1-delta) rho^T + delta z ell^T) - ell((1-delta) z^{-1} rho^T + delta ell^T)."""
    delta, z = exact(delta), exact(z)
    M, D, rho, ell = cell_matrices(n, basis)
    B = (-D.T + rho * ((1 - delta) * rho.T + delta * z * ell.T)
         - ell * ((1 - delta) * z**-1 * rho.T + delta * ell.T))
    return _expand(B)


def bloch_A(n, delta, z=Z, basis='legendre'):
    """A_delta(z) = M^{-1} B_delta(z), the Bloch symbol of the DG derivative (h = 1)."""
    return _expand(mass_inverse(n, basis) * bloch_B(n, delta, z, basis))


def word_product(deltas, n, z=Z, basis='legendre'):
    """L(z) = A_{d_1}(z) ... A_{d_N}(z), d_1 leftmost."""
    L = sp.eye(n + 1)
    for d in deltas:
        L = L * bloch_A(n, d, z, basis)
    return _expand(L)


def central_part(n, z=Z, basis='legendre'):
    """S = B_{1/2}(z), the symbol of the central trace."""
    return bloch_B(n, Rational(1, 2), z, basis)


def jump_vector(n, z=Z, basis='legendre'):
    """w = rho - z^{-1} ell; on |z| = 1, w^H v = rho^T v - z ell^T v is the Bloch jump at the right interface."""
    z = exact(z)
    _, _, rho, ell = cell_matrices(n, basis)
    return _expand(rho - z**-1 * ell)


def conj_unit_circle(expr, z=Z):
    """Complex conjugate of an expression in z, i and real parameters, on |z| = 1 (conj z = 1/z)."""
    return sp.expand(sp.sympify(expr).xreplace({z: 1 / z, sp.I: -sp.I}))


def hconj(X, z=Z):
    """Conjugate transpose on the unit circle (conj z = 1/z, real parameters)."""
    return ImmutableMatrix(X.T.applyfunc(lambda e: conj_unit_circle(e, z)))


def m_adjoint(X, n, z=Z, basis='legendre'):
    """Adjoint for the cell inner product <u, v> = v^H M u, namely M^{-1} X^H M."""
    M = cell_matrices(n, basis)[0]
    return _expand(mass_inverse(n, basis) * hconj(X, z) * M)


def is_zero_matrix(X):
    """True when every entry expands to zero."""
    return all(sp.expand(e) == 0 for e in X)


# ===========================================================================
# Characteristic polynomials over QQ[params, z]
# ===========================================================================

def word_ring(deltas):
    """Polynomial ring QQ[params, z], params being the trace symbols of the word, in name order."""
    params = set()
    for d in deltas:
        params |= exact(d).free_symbols
    params = tuple(sorted(params, key=lambda s: s.name))
    return QQ.poly_ring(*(params + (Z,))), params


@functools.lru_cache(maxsize=None)
def _scaled_factor(n, delta, basis, ring):
    """DomainMatrix of z A_delta(z) = M^{-1} (z B_delta(z)), with polynomial entries in ring."""
    zA = _expand(mass_inverse(n, basis) * _expand(Z * bloch_B(n, delta, Z, basis)))
    rows = [[ring.from_sympy(zA[i, j]) for j in range(n + 1)] for i in range(n + 1)]
    return DomainMatrix(rows, (n + 1, n + 1), ring)


def scaled_word_matrix(deltas, n, basis='legendre'):
    """Return (X, ring, params) with X the DomainMatrix of z^N L(z) = (z A_{d_1}) ... (z A_{d_N})."""
    deltas = tuple(exact(d) for d in deltas)
    ring, params = word_ring(deltas)
    X = _scaled_factor(n, deltas[0], basis, ring)
    for d in deltas[1:]:
        X = X.matmul(_scaled_factor(n, d, basis, ring))
    return X, ring, params


def charpoly_scaled(deltas, n, basis='legendre'):
    """Coefficients (highest degree first) of det(Lambda I - z^N L(z)) in Lambda, over QQ[params, z]."""
    X, ring, params = scaled_word_matrix(deltas, n, basis)
    return X.charpoly(), ring, params


def charpoly_cleared(deltas, n, basis='legendre', lam=LAM):
    """Return (P, k) with P = z^k det(lambda I - L(z)) a SymPy Poly in (lam, z, params) over QQ,
    k chosen minimal, so that P is a polynomial in z with a nonzero term free of z."""
    cp, _, params = charpoly_scaled(deltas, n, basis)
    N, size = len(deltas), n + 1
    terms = {}
    for j, c in enumerate(cp):
        k = size - j
        for mon, coeff in c.terms():
            ep, ez = mon[:-1], mon[-1]
            terms[(k, ez + N * k) + tuple(ep)] = coeff
    zmin = min(m[1] for m in terms)
    terms = {(m[0], m[1] - zmin) + m[2:]: c for m, c in terms.items()}
    P = sp.Poly.from_dict(terms, lam, Z, *params, domain=QQ)
    return P, N * size - zmin


def charpoly_laurent(deltas, n, basis='legendre'):
    """For numeric traces: dict k -> {m: c} with det(lambda I - L(z)) = sum_k lambda^k sum_m c z^m,
    the coefficients c being exact rationals (elements of QQ)."""
    cp, _, params = charpoly_scaled(deltas, n, basis)
    if params:
        raise ValueError('charpoly_laurent needs numeric traces')
    N, size = len(deltas), n + 1
    out = {}
    for j, c in enumerate(cp):
        k = size - j
        out[k] = {mon[0] + N * k - N * size: coeff for mon, coeff in c.terms()}
    return out


# ===========================================================================
# Truncated power series in theta with Gaussian rational coefficients
# ===========================================================================

I_GQ = QQ_I(0, 1)


def gq(x):
    """Convert an exact scalar (int, Fraction, QQ element, SymPy number, Gaussian rational) to QQ<I>."""
    if isinstance(x, QQ_I.dtype):
        return x
    if isinstance(x, int):
        return QQ_I(x, 0)
    if isinstance(x, QQ.dtype):
        return QQ_I(x, QQ.zero)
    return QQ_I.from_sympy(exact(x))


class Series:
    """Truncated power series sum_{j < order} c_j theta^j, c_j in QQ<I>; exact modulo theta^order."""

    __slots__ = ('c', 'order')

    def __init__(self, coeffs, order):
        c = [gq(x) for x in list(coeffs)[:order]]
        c.extend([QQ_I.zero] * (order - len(c)))
        self.c = c
        self.order = order

    @classmethod
    def constant(cls, x, order):
        return cls([x], order)

    @classmethod
    def zero(cls, order):
        return cls([], order)

    def __getitem__(self, j):
        return self.c[j] if j < self.order else None

    def _coerce(self, other):
        if isinstance(other, Series):
            if other.order != self.order:
                raise ValueError('series of different orders')
            return other
        return Series.constant(other, self.order)

    def __add__(self, other):
        other = self._coerce(other)
        return Series([a + b for a, b in zip(self.c, other.c)], self.order)

    __radd__ = __add__

    def __neg__(self):
        return Series([-a for a in self.c], self.order)

    def __sub__(self, other):
        return self + (-self._coerce(other))

    def __rsub__(self, other):
        return self._coerce(other) - self

    def __mul__(self, other):
        if not isinstance(other, Series):
            s = gq(other)
            return Series([a * s for a in self.c], self.order)
        other = self._coerce(other)
        T = self.order
        out = [QQ_I.zero] * T
        for i, a in enumerate(self.c):
            if a == QQ_I.zero:
                continue
            for j in range(T - i):
                b = other.c[j]
                if b != QQ_I.zero:
                    out[i + j] += a * b
        return Series(out, T)

    __rmul__ = __mul__

    def inverse(self):
        """Multiplicative inverse; the constant term must be nonzero."""
        a0 = self.c[0]
        if a0 == QQ_I.zero:
            raise ZeroDivisionError('series with zero constant term is not invertible')
        T = self.order
        inv0 = QQ_I.one / a0
        b = [inv0]
        for k in range(1, T):
            s = QQ_I.zero
            for j in range(1, k + 1):
                if self.c[j] != QQ_I.zero:
                    s += self.c[j] * b[k - j]
            b.append(-s * inv0)
        return Series(b, T)

    def __truediv__(self, other):
        if isinstance(other, Series):
            return self * self._coerce(other).inverse()
        return self * (QQ_I.one / gq(other))

    def __eq__(self, other):
        return isinstance(other, Series) and self.order == other.order and self.c == other.c

    def __hash__(self):
        return hash((self.order, tuple(self.c)))

    def valuation(self):
        """Index of the first nonzero coefficient (order if the series vanishes to its order)."""
        for j, a in enumerate(self.c):
            if a != QQ_I.zero:
                return j
        return self.order

    def coeff_sympy(self, j):
        return QQ_I.to_sympy(self.c[j])


@functools.lru_cache(maxsize=None)
def exp_i_series(m, order):
    """exp(i m theta) = sum_j (i m)^j theta^j / j!, truncated at theta^order."""
    coeffs = []
    term = QQ_I.one
    im = QQ_I(0, m)
    for j in range(order):
        coeffs.append(term)
        term = term * im / QQ_I(j + 1, 0)
    return Series(coeffs, order)


def laurent_series(laurent_coeffs, order):
    """sum_m c_m z^m at z = exp(i theta), as a truncated series; laurent_coeffs is a dict m -> c."""
    s = Series.zero(order)
    for m, c in laurent_coeffs.items():
        s = s + exp_i_series(m, order) * gq(c)
    return s


def physical_branch(laurent, order, max_iter=200):
    """Series of the root lambda(theta), lambda(0) = 0, of sum_k lambda^k p_k(theta) = 0, where
    p_k(theta) = sum_m laurent[k][m] exp(i m theta).  Requires p_0(0) = 0 and p_1(0) != 0, that is,
    lambda = 0 a simple eigenvalue at theta = 0.  Newton's iteration on truncated series."""
    p = {k: laurent_series(d, order) for k, d in laurent.items()}
    degree = max(p)
    coeffs = [p.get(k, Series.zero(order)) for k in range(degree + 1)]
    if coeffs[0][0] != QQ_I.zero:
        raise ValueError('lambda = 0 is not an eigenvalue at theta = 0')
    if coeffs[1][0] == QQ_I.zero:
        raise ValueError('lambda = 0 is not a simple eigenvalue at theta = 0')

    def value(lam):
        v = coeffs[degree]
        for k in range(degree - 1, -1, -1):
            v = v * lam + coeffs[k]
        return v

    def derivative(lam):
        v = coeffs[degree] * degree
        for k in range(degree - 1, 0, -1):
            v = v * lam + coeffs[k] * k
        return v

    lam = Series.zero(order)
    for _ in range(max_iter):
        new = lam - value(lam) / derivative(lam)
        if new == lam:
            if value(lam).valuation() < order:
                raise RuntimeError('Newton fixed point is not a root')
            return lam
        lam = new
    raise RuntimeError('Newton iteration on series did not settle')


def relative_error(lam, N):
    """eps(theta) defined by lambda(theta) = (i theta)^N (1 + eps(theta)), to order lam.order - N.
    The coefficients of theta^0 .. theta^{N-1} of lambda must vanish."""
    for j in range(N):
        if lam[j] != QQ_I.zero:
            raise ValueError('lambda(theta) is not O(theta^N)')
    iN = I_GQ**N
    eps = [lam[j] / iN for j in range(N, lam.order)]
    eps[0] = eps[0] - QQ_I.one
    return Series(eps, lam.order - N)


# ===========================================================================
# Constants of the claims
# ===========================================================================

def C_const(n):
    """C_n = (1/2) [n!/(2n+1)!]^2, Ainsworth's upwind advection constant."""
    return Rational(1, 2) * (sp.factorial(n) / sp.factorial(2 * n + 1))**2


def trace_constant(n, delta):
    """c_n(delta) = 1 - 2 delta for even n, 1/(1 - 2 delta) for odd n (Theorem A)."""
    delta = exact(delta)
    return 1 - 2 * delta if n % 2 == 0 else 1 / (1 - 2 * delta)


# ===========================================================================
# Reporting
# ===========================================================================

class CheckLog:
    """One line PASS/FAIL per test, INFO lines for reported values, one summary line at the end."""

    def __init__(self):
        self.passed = 0
        self.total = 0

    def check(self, ok, text):
        self.total += 1
        if ok:
            self.passed += 1
        print(('PASS ' if ok else 'FAIL ') + text, flush=True)
        return ok

    @staticmethod
    def info(text):
        print('INFO ' + text, flush=True)

    def finish(self):
        print('%d/%d checks passed' % (self.passed, self.total), flush=True)
        sys.exit(0 if self.passed == self.total and self.total > 0 else 1)


def sstr(x):
    """Compact exact string of a SymPy expression or a Gaussian rational."""
    if isinstance(x, QQ_I.dtype):
        x = QQ_I.to_sympy(x)
    return sp.sstr(x)
