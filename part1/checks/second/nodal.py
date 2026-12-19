#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Matrices of the LDG scheme of Le Roux (2022), in the conventions of that article.

The comparison with formula (69) of Le Roux (2022) builds the local matrices exactly as that article defines
them, so that the formula is tested as printed.

Conventions of the article (not ours):
  * reference cell [0, 1], n + 1 equispaced Lagrange nodes xi_r = r/n, basis phi_r;
  * D[l, r] = int phi_l phi_r' dxi (eq. 20), M1[l, r] = int phi_l phi_r dxi; on a cell of
    size H (the article's h~) the mass matrix is H*M1 and D is unchanged;
  * trace chi*(t) = (1 - t) chi^+ + t chi^- (eq. 16): t = 1 takes the LEFT value;
  * Theta_t = diag(t, 0, ..., 0, t - 1) (single cell, Section 4);
  * Bloch factor z = exp(i n k h) = exp(i K), K = k H the cell wavenumber, h = H/n the
    nodal spacing used by the article; Thetahh_t(z) has first column
    (t, 0, ..., 0, (1 - t) z)^T and last column (-t/z, 0, ..., 0, t - 1)^T (eq. 56);
  * normalised frequency omega~ = h^3 omega / c3, c~1 = c1 h^2 (Section 7), so that
    omega~ = -(i/n^3) eig[ n^2 (c~1/c3) A_alpha + A_beta A_gamma A_delta ],  A = M1^{-1} B,
    B_t = D + Thetahh_t(z); exact relation omega~_AN = (c~1/c3) kh - (kh)^3.
Map to our convention (weight of chi^+): delta_ours = 1 - t_article.

Run as a script, the module checks the identities D + D^T = e_n e_n^T - e_0 e_0^T, the reflection
symmetries quoted on p. 15 of the article, and the agreement of the Lagrange Bloch symbol with the
Legendre one of CONVENTIONS.md, for n = 1..6.
"""
import functools

import mpmath as mp
import numpy as np
import sympy as sp


# ----------------------------------------------------------------------------------------
# Exact local matrices (SymPy rationals)
# ----------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def lagrange_basis(n):
    """Lagrange basis polynomials on [0, 1] with nodes r/n (SymPy expressions in xi)."""
    xi = sp.Symbol('xi')
    nodes = [sp.Rational(r, n) for r in range(n + 1)]
    basis = []
    for r in range(n + 1):
        p = sp.Integer(1)
        for s in range(n + 1):
            if s != r:
                p *= (xi - nodes[s]) / (nodes[r] - nodes[s])
        basis.append(sp.expand(p))
    return xi, tuple(basis)


@functools.lru_cache(maxsize=None)
def exact_matrices(n):
    """Return (M1, D) as SymPy matrices: M1[l,r] = int phi_l phi_r, D[l,r] = int phi_l phi_r'."""
    xi, phi = lagrange_basis(n)
    N = n + 1
    M1 = sp.zeros(N, N)
    D = sp.zeros(N, N)
    for l in range(N):
        for r in range(N):
            M1[l, r] = sp.integrate(phi[l] * phi[r], (xi, 0, 1))
            D[l, r] = sp.integrate(phi[l] * sp.diff(phi[r], xi), (xi, 0, 1))
    return M1, D


def theta_single(t, n):
    """Theta_t = diag(t, 0, ..., 0, t - 1) of Section 4 (single cell, no neighbours)."""
    T = sp.zeros(n + 1, n + 1)
    T[0, 0] = t
    T[n, n] = T[n, n] + t - 1
    return T


def theta_hathat(t, z, n, zinv=None):
    """Thetahh_t(z) of eq. (56): first column (t,0,..,(1-t) z), last column (-t/z,0,..,t-1)."""
    if zinv is None:
        zinv = 1 / z
    T = sp.zeros(n + 1, n + 1)
    T[0, 0] += t
    T[n, 0] += (1 - t) * z
    T[0, n] += -t * zinv
    T[n, n] += t - 1
    return T


def bloch_B(t, z, n, zinv=None):
    """Bloch symbol B_t(z) = D + Thetahh_t(z) (exact, SymPy)."""
    _, D = exact_matrices(n)
    return D + theta_hathat(t, z, n, zinv)


# ----------------------------------------------------------------------------------------
# Numerical versions (mpmath, arbitrary precision; numpy, double)
# ----------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _rational_entries(n):
    M1, D = exact_matrices(n)
    m = [[(int(sp.fraction(M1[l, r])[0]), int(sp.fraction(M1[l, r])[1])) for r in range(n + 1)]
         for l in range(n + 1)]
    d = [[(int(sp.fraction(D[l, r])[0]), int(sp.fraction(D[l, r])[1])) for r in range(n + 1)]
         for l in range(n + 1)]
    return m, d


def mp_matrices(n):
    """(M1, D) as mpmath matrices at the current working precision."""
    m, d = _rational_entries(n)
    N = n + 1
    M1 = mp.matrix(N, N)
    D = mp.matrix(N, N)
    for l in range(N):
        for r in range(N):
            M1[l, r] = mp.mpf(m[l][r][0]) / m[l][r][1]
            D[l, r] = mp.mpf(d[l][r][0]) / d[l][r][1]
    return M1, D


def np_matrices(n):
    m, d = _rational_entries(n)
    M1 = np.array([[a / b for (a, b) in row] for row in m], dtype=float)
    D = np.array([[a / b for (a, b) in row] for row in d], dtype=float)
    return M1, D


def mp_B(t, K, n, M1D=None):
    """mpmath Bloch symbol B_t at cell wavenumber K (z = exp(iK))."""
    if M1D is None:
        M1D = mp_matrices(n)
    _, D = M1D
    z = mp.expj(K)
    B = mp.matrix(D) * mp.mpc(1)
    B[0, 0] += t
    B[n, 0] += (1 - t) * z
    B[0, n] += -t / z
    B[n, n] += t - 1
    return B


def np_B(t, K, n, M1D=None):
    if M1D is None:
        M1D = np_matrices(n)
    _, D = M1D
    z = np.exp(1j * K)
    B = D.astype(complex).copy()
    B[0, 0] += t
    B[n, 0] += (1 - t) * z
    B[0, n] += -t / z
    B[n, n] += t - 1
    return B


def np_symbol(params, K, n, ctil=0.0, M1D=None):
    """Matrix T = n^2 ctil A_alpha + A_beta A_gamma A_delta (numpy), params = (a, b, g, d).

    The normalised frequencies of the article are omega~ = -(i/n^3) eig(T).
    """
    if M1D is None:
        M1D = np_matrices(n)
    M1, _ = M1D
    Minv = np.linalg.inv(M1)
    a, b, g, d = params
    Aa = Minv @ np_B(a, K, n, M1D)
    Ab = Minv @ np_B(b, K, n, M1D)
    Ag = Minv @ np_B(g, K, n, M1D)
    Ad = Minv @ np_B(d, K, n, M1D)
    return n * n * ctil * Aa + Ab @ Ag @ Ad


def np_omega_tilde(params, kh, n, ctil=0.0, M1D=None):
    """Normalised frequencies omega~_j(kh) of (57), kh the article's nodal wavenumber."""
    T = np_symbol(params, n * kh, n, ctil, M1D)
    return -1j * np.linalg.eigvals(T) / n ** 3


def mp_symbol(params, K, n, ctil=0, M1D=None):
    if M1D is None:
        M1D = mp_matrices(n)
    M1, _ = M1D
    Minv = M1 ** -1
    a, b, g, d = params
    T = Minv * mp_B(b, K, n, M1D) * Minv * mp_B(g, K, n, M1D) * Minv * mp_B(d, K, n, M1D)
    if ctil != 0:
        T = T + (n * n * ctil) * (Minv * mp_B(a, K, n, M1D))
    return T


def mp_omega_tilde(params, kh, n, ctil=0, M1D=None):
    T = mp_symbol(params, n * kh, n, ctil, M1D)
    ev = mp.eig(T, left=False, right=False)
    return [-1j * e / n ** 3 for e in ev]


# ----------------------------------------------------------------------------------------
# Legendre basis of CONVENTIONS.md, for cross-checks
# ----------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def legendre_matrices(n):
    xi = sp.Symbol('xi')
    phi = [sp.expand(sp.legendre(l, 2 * xi - 1)) for l in range(n + 1)]
    N = n + 1
    M = sp.zeros(N, N)
    D = sp.zeros(N, N)
    for l in range(N):
        for r in range(N):
            M[l, r] = sp.integrate(phi[l] * phi[r], (xi, 0, 1))
            D[l, r] = sp.integrate(phi[l] * sp.diff(phi[r], xi), (xi, 0, 1))
    rho = sp.Matrix([phi[l].subs(xi, 1) for l in range(N)])
    ell = sp.Matrix([phi[l].subs(xi, 0) for l in range(N)])
    return M, D, rho, ell


def legendre_B_ours(delta, z, n):
    """Our B_delta(theta) of CONVENTIONS.md (delta = weight of chi^+)."""
    M, D, rho, ell = legendre_matrices(n)
    return (-D.T + rho * ((1 - delta) * rho.T + delta * z * ell.T)
            - ell * ((1 - delta) / z * rho.T + delta * ell.T))


def _selftest():
    z = sp.Symbol('z')
    t = sp.Symbol('t')
    for n in range(1, 7):
        M1, D = exact_matrices(n)
        N = n + 1
        E = sp.zeros(N, N)
        E[n, n] = 1
        E[0, 0] = -1
        assert sp.simplify(D + D.T - E) == sp.zeros(N, N), n
        J = sp.Matrix(N, N, lambda i, j: 1 if i + j == n else 0)
        assert sp.simplify(J * D * J + D) == sp.zeros(N, N), n          # D_{l,r} = -D_{n-l,n-r}
        assert sp.simplify(J * M1 * J - M1) == sp.zeros(N, N), n        # M_{l,r} = M_{n-l,n-r}
        assert D[0, 0] == sp.Rational(-1, 2) and D[n, n] == sp.Rational(1, 2)
        # Lagrange symbol vs Legendre symbol: same characteristic polynomial of M^{-1} B
        A_lag = M1.inv() * bloch_B(t, z, n)
        Ml, Dl, rho, ell = legendre_matrices(n)
        A_leg = Ml.inv() * legendre_B_ours(1 - t, z, n)
        lam = sp.Symbol('lam')
        p1 = sp.expand(sp.simplify((lam * sp.eye(N) - A_lag).det()))
        p2 = sp.expand(sp.simplify((lam * sp.eye(N) - A_leg).det()))
        assert sp.simplify(p1 - p2) == 0, n
    print('nodal self-test: PASS (n = 1..6)')


if __name__ == '__main__':
    _selftest()
