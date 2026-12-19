#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the second-order transport law, lemma by lemma, along its proof in the appendix of the article.

Mathematics.  L = A_{d_1} ... A_{d_N} (no central trace for odd n), A_delta = A_0 - delta P, P = j (x) J.  With
x, y the physical right and left eigenvectors of L (P_0 x = r_0, P_0^dag y = psi_0), the transport factor is
tau = <A_eta x, y>/<x, y>, and the claim is
    tau/(i theta) = 1 - i C_n c_T theta^{2n+1} + C_n T_2 theta^{2n+2} + O(theta^{2n+3}),
    T_2 = -(n+1)/(2n+3) + Delta_1[c]/2 + Delta_2[c]/(2(2n+1)),
    Delta_1[v] = v_N v_T + v_T v_1 - v_N v_1,
    Delta_2[v] = v_{N-1} v_T + v_N v_1 + v_T v_2 - v_{N-1} v_1 - v_N v_2      (indices mod N, v_T = c_T);
and, for Sigma = a A_eta + kappa L, sigma_h = kappa lambda_h + a tau + (a^2/kappa) X with
X = C_n Xi_N theta^{2n+2} + O(theta^{2n+3}), Xi_N = -2(-1)^n Lambda_N (d_1-eta)(d_N-eta)/((1-g d_1)(1-g d_N)),
Lambda_N = J_0(L(0)^{-1} j_0), g = gamma(0), and Xi_2 = (c_T - c_1)(c_T - c_2)/(2(2n+1)).

Tests, by lemma of the proof, each named by its label in the article (S = symbolic in exact rational arithmetic, E = exact power series in theta with
Gaussian rational coefficients, z = exp(i theta)):
  S1  lem:constantsfirst, first identity: J(A_0(z)^{-1} j) = 1 - (-1)^n z, for n = 1..6 and symbolic z;
  S2  the algebra of the statements: Delta_d = P_d(w') - P_d(w) (N = 2..7, symbolic letters); the chord
      identities of rem:transportchord; dm_T/dgamma = Delta_1[m]; m_T(0) = eta_eff and c_T = 1 - 2(-1)^n m_T(0);
      m(0) = (-1)^n (1-c)/2; (d_1-eta)(d_N-eta)/((1-g d_1)^2 (1-g d_N)^2) = (c_T-c_1)(c_T-c_N)/4; the final
      collection of the proof of prop:transporttwo (symbolic n);
  S3  lem:quadratic, two letters: Lambda_2 = gamma_2(0)/((1-g d_1)(1-g d_2)), symbolic traces, n = 1..4;
  E1  lem:adjointdata: J(P_0^dag j) = conj(pi_0), J((A_0^dag)^{-s} Q_0^dag j) = conj(gamma_s) (s = 1, 2), and the
      pairing <(A_0 - nu_0) A_0^{-a} Q_0 j, (A_0^dag)^{-b} Q_0^dag j> = gamma_{a+b-1} - nu_0 gamma_{a+b}, a, b = 1, 2;
  E2  lem:jumpcoords: identities (i), (ii), (iii), exactly, for the right cascade (base A_0) and the left one
      (base A_0^dag, word read backwards);
  E3  lem:jumpsolve: the scaled jumps and the two-term correction to O(theta^{n+3}), both cascades;
  E4  lem:taujumps: the exact formula for tau;
  E5  lem:twocascades: J(x), conj J(y), a_1, a_2, conj b_1, conj b_2 to O(theta^{n+3});
  E6  lem:tauclosed: tau = nu_0 - pi_0 (m_T + nu_0 gamma_2(0) Delta_2[m]) + O(theta^{2n+4});
  E7  lem:constantsfirst: gamma(theta) = 1 - (-1)^n e^{i theta} - pi_0/nu_0 as series; the two terms of pi_0;
      nu_1 = -conj(nu_0); Re nu_0 = C_n theta^{2n+2} + O(theta^{2n+4});
  E8  prop:transporttwo: c_T and T_2 from tau computed independently through the characteristic polynomial of
      L + a A_eta (implicit differentiation, no eigenvectors), and the form (eq:transportupwind) of
      (tau - nu_0)/(i theta); special cases of rem:transportcases;
  E9  lem:schur and lem:quadratic: the second derivative lambda''(0)/2 of the eigenvalue of L + eps A_eta (from
      the characteristic polynomial) equals X(0) of the reduced-resolvent formula, X(0) = O(theta^{2n+2}), and its
      leading coefficient is C_n Xi_N;
  E10 prop:transportfull: the eigenvalue of L + r theta^{N-1} A_eta (the scaled Sigma) minus lambda_h and
      r theta^{N-1} tau has valuation 2n+2N, with the leading coefficient r^2 C_n Xi_2 for N = 2;
  E11 rem:transportweights: tau = nu_0 - pi_0 m_T(0) + (-1)^n pi_0 nu_0 (Delta_1[m(0)] + Delta_2[m(0)]/(2n+1))
      + O(theta^{2n+4}), and the corresponding expansion of lambda_h to O(theta^{N+2n+3}).
Ranges: E1-E7 and E9-E11 for n = 1..4 and eight words of lengths 2..5 (traces inside and outside [0, 1], transport
traces inside and outside); E8 for n = 1..4, N = 2..6, three random rational words per length and two transport
traces each, plus the special cases (Airy words (1,1,0), (0,1,1); the heat word (1,0); constant words).
The independent check in Maple is m06_transport_second_order.mpl (determinants only, no eigenvectors).

Run time: about one minute (SymPy 1.14).
"""

import itertools
import random
import time

import sympy as sp
from sympy import Rational as R
from sympy.polys.domains import QQ, QQ_I
from sympy.polys.matrices import DomainMatrix

import ldg_symbol as L

log = L.CheckLog()
Z = L.Z
I_ = L.I_GQ
ONE = QQ_I.one
ZERO = QQ_I.zero


# ===========================================================================
# Series matrices
# ===========================================================================

def S(x, order):
    return L.Series.constant(x, order)


def laurent_of(expr):
    """Laurent polynomial in z -> dict power -> rational."""
    expr = sp.expand(expr)
    out = {}
    for term in sp.Add.make_args(expr):
        c, rest = term.as_coeff_Mul()
        if rest == 1:
            p = 0
        else:
            b, e = rest.as_base_exp()
            if b != Z:
                raise ValueError(term)
            p = int(e)
        out[p] = out.get(p, 0) + c
    return out


def ser(expr, order):
    return L.laurent_series(laurent_of(expr), order)


def smat(Msym, order):
    return [[ser(Msym[i, j], order) for j in range(Msym.shape[1])] for i in range(Msym.shape[0])]


def zeros(r, c, order):
    return [[L.Series.zero(order) for _ in range(c)] for _ in range(r)]


def eye(n, order):
    M = zeros(n, n, order)
    for i in range(n):
        M[i][i] = S(1, order)
    return M


def mm(A, B):
    order = A[0][0].order
    out = zeros(len(A), len(B[0]), order)
    for i in range(len(A)):
        for j in range(len(B[0])):
            s = L.Series.zero(order)
            for t in range(len(B)):
                s = s + A[i][t] * B[t][j]
            out[i][j] = s
    return out


def madd(A, B, b=1):
    return [[A[i][j] + B[i][j] * b for j in range(len(A[0]))] for i in range(len(A))]


def mscale(A, s):
    return [[x * s for x in row] for row in A]


def mT(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def matvec(A, v):
    return [dot(row, v) for row in A]


def dot(u, v):
    s = L.Series.zero(u[0].order)
    for a, b in zip(u, v):
        s = s + a * b
    return s


def vadd(u, v, b=1):
    return [x + y * b for x, y in zip(u, v)]


def vsc(v, s):
    return [x * s for x in v]


def conj(s):
    """Complex conjugate of a series in real theta: conjugate every coefficient."""
    return L.Series([QQ_I(c.x, -c.y) for c in s.c], s.order)


def solve(A, b):
    """Solve A x = b, A a square series matrix invertible at theta = 0, b a list of series."""
    n = len(A)
    order = A[0][0].order
    M = [A[i][:] + [b[i]] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c][0] != ZERO), None)
        if piv is None:
            raise ZeroDivisionError('singular at theta = 0')
        M[c], M[piv] = M[piv], M[c]
        inv = M[c][c].inverse()
        M[c] = [x * inv for x in M[c]]
        for r in range(n):
            if r != c and M[r][c].valuation() < order:
                f = M[r][c]
                M[r] = [M[r][j] - f * M[c][j] for j in range(n + 1)]
    return [M[i][n] for i in range(n)]


def eigvec(X, lam):
    """x with (lam - X) x = 0, x_0 = 1 (rows and components 1..n), for X whose value at theta = 0 has the kernel
    spanned by e_0 and its range in {u_0 = 0}."""
    n1 = len(X)
    order = lam.order
    D = [[(lam if i == j else L.Series.zero(order)) - X[i][j] for j in range(n1)] for i in range(n1)]
    rest = solve([[D[i][j] for j in range(1, n1)] for i in range(1, n1)], [-D[i][0] for i in range(1, n1)])
    x = [S(1, order)] + rest
    if not all(r.valuation() >= order for r in matvec(D, x)):
        raise RuntimeError('not an eigenvector')
    return x


def shift(s, k):
    """s / theta^k for a series of valuation >= k; the order drops by k and is refilled with zeros."""
    if s.valuation() < k:
        raise ValueError('valuation too small')
    return L.Series(s.c[k:] + [ZERO] * k, s.order)


def divv(s, t):
    """s / t for a divisor t of valuation v (and s of valuation at least v); exact to order s.order - v."""
    v = t.valuation()
    return shift(s, v) / shift(t, v)


def truncated_equal(a, b, upto):
    """a = b + O(theta^upto)."""
    return (a - b).valuation() >= upto


def coeff(s, k):
    return QQ_I.to_sympy(s.c[k])


# ===========================================================================
# The objects of the proof for one degree and one word
# ===========================================================================

class Setting:
    """Series data of the proof: A_0, its adjoint, the spectral data of both, the constants, x, y, tau."""

    def __init__(self, n, word, eta, order):
        self.n, self.N, self.order = n, len(word), order
        self.word = tuple(R(d) for d in word)
        self.eta = R(eta)
        n1 = n + 1
        o = order
        traces = set(self.word) | {self.eta, R(0), R(1)}
        self.A = {d: smat(L.bloch_A(n, d, Z), o) for d in traces}
        self.Mdiag = [R(1, 2 * l + 1) for l in range(n1)]           # Legendre mass matrix
        self.Jrow = [ser(1 - Z * (-1) ** l, o) for l in range(n1)]   # J(u) = u(1) - z u(0)
        self.j = [ser((2 * l + 1) * (1 - Z ** -1 * (-1) ** l), o) for l in range(n1)]
        self.Pm = [[self.j[i] * self.Jrow[k] for k in range(n1)] for i in range(n1)]   # P = j (x) J
        self.e0 = [S(1, o)] + [L.Series.zero(o) for _ in range(n)]
        Lm = eye(n1, o)
        for d in self.word:
            Lm = mm(Lm, self.A[d])
        self.L = Lm
        self.nu0 = L.physical_branch(L.charpoly_laurent((R(0),), n), o)
        self.lam = L.physical_branch(L.charpoly_laurent(self.word, n), o)
        self.A0 = self.A[R(0)]
        self.A0d = self.adj(self.A0)
        # spectral data of A_0 and of its adjoint
        self.r0, self.l0, self.P0 = self.spectral(self.A0, self.nu0)
        self.psi0 = matvec(self.adj(self.P0), self.e0)
        self.r0 = matvec(self.P0, self.e0)
        self.P0d = self.adj(self.P0)
        self.Q0j = vadd(self.j, matvec(self.P0, self.j), -1)
        self.Q0dj = vadd(self.j, matvec(self.P0d, self.j), -1)
        # gamma_s = J(A_0^{-s} Q_0 j), s = 1..4, and the adjoint ones
        self.gam = {}
        u = self.Q0j
        for s in range(1, 5):
            u = self.inv_W(self.A0, self.P0, u)
            self.gam[s] = self.J(u)
        self.gamd = {}
        u = self.Q0dj
        for s in range(1, 3):
            u = self.inv_W(self.A0d, self.P0d, u)
            self.gamd[s] = self.J(u)
        self.pi0 = self.J(matvec(self.P0, self.j))
        # physical eigenvectors of L and L^dag, normalised by P_0 x = r_0, P_0^dag y = psi_0
        self.Ld = self.adj(self.L)
        x = eigvec(self.L, self.lam)
        self.x = vsc(x, self.ip(self.r0, self.psi0) / self.ip(x, self.psi0))
        y = eigvec(self.Ld, conj(self.lam))
        self.y = vsc(y, self.ip(self.psi0, self.r0) / self.ip(y, self.r0))
        self.tau = self.ip(matvec(self.A[self.eta], self.x), self.y) / self.ip(self.x, self.y)

    # inner product <u, v> = sum_l conj(v_l) u_l / (2l+1), adjoint M^{-1} A^H M
    def ip(self, u, v):
        s = L.Series.zero(self.order)
        for l in range(self.n + 1):
            s = s + u[l] * conj(v[l]) * self.Mdiag[l]
        return s

    def adj(self, A):
        n1 = self.n + 1
        return [[conj(A[k][i]) * (self.Mdiag[k] / self.Mdiag[i]) for k in range(n1)] for i in range(n1)]

    def J(self, u):
        return dot(self.Jrow, u)

    def spectral(self, X, nu):
        r = eigvec(X, nu)
        lrow = eigvec(mT(X), nu)
        Pm = [[r[i] * lrow[k] / dot(lrow, r) for k in range(self.n + 1)] for i in range(self.n + 1)]
        return r, lrow, Pm

    def inv_W(self, X, Pi, v):
        """The solution u of X u = v with Pi u = 0 (v in the range of I - Pi), by a bordered system."""
        n1 = self.n + 1
        o = self.order
        r = matvec(Pi, self.e0)                    # spans the range of Pi
        # a row vector l with l u = 0 exactly for u in ker Pi: the first row of Pi up to normalisation
        lrow = [Pi[0][k] for k in range(n1)] if Pi[0][0].valuation() == 0 else None
        if lrow is None:
            raise RuntimeError('unexpected projection')
        B = [X[i][:] + [r[i]] for i in range(n1)] + [lrow + [L.Series.zero(o)]]
        sol = solve(B, v + [L.Series.zero(o)])
        if sol[-1].valuation() < o:
            raise RuntimeError('v is not in the range of I - Pi')
        return sol[:-1]

    def Bd(self, base, d):
        """B_d = B - d P."""
        return madd(base, self.Pm, -d)


def mweights(st, gamma):
    one = S(1, st.order)
    return [one * d / (one - gamma * d) for d in st.word]


# ===========================================================================
# S: symbolic checks
# ===========================================================================

def is_zero_rational(expr):
    """Exact test that a rational function vanishes identically."""
    return sp.cancel(sp.together(sp.expand(expr))) == 0


def check_symbolic():
    z = sp.Symbol('z')
    Kz = QQ.frac_field(z)
    for n in range(1, 7):
        A0 = sp.Matrix(L.bloch_A(n, 0, z))
        jv = sp.Matrix([(2 * l + 1) * (1 - z ** -1 * (-1) ** l) for l in range(n + 1)])
        Ad = DomainMatrix([[Kz.from_sympy(sp.together(A0[i, k])) for k in range(n + 1)] for i in range(n + 1)],
                          (n + 1, n + 1), Kz)
        bd = DomainMatrix([[Kz.from_sympy(sp.together(jv[i]))] for i in range(n + 1)], (n + 1, 1), Kz)
        u = Ad.lu_solve(bd).to_Matrix()
        J = sum(u[l] * (1 - z * (-1) ** l) for l in range(n + 1))
        log.check(is_zero_rational(J - (1 - (-1) ** n * z)),
                  'S1 n=%d: J(A_0(z)^{-1} j) = 1 - (-1)^n z (symbolic z)' % n)
    # Delta_d as changes of cyclic pair sums
    for N in range(2, 8):
        v = sp.symbols('v1:%d' % (N + 1))
        vT = sp.Symbol('vT')
        w, w2 = list(v), list(v) + [vT]
        Pd = lambda word, d: sum(word[k] * word[(k + d) % len(word)] for k in range(len(word)))
        c = lambda k: v[(k - 1) % N]
        D1 = c(N) * vT + vT * c(1) - c(N) * c(1)
        D2 = c(N - 1) * vT + c(N) * c(1) + vT * c(2) - c(N - 1) * c(1) - c(N) * c(2)
        log.check(sp.expand(Pd(w2, 1) - Pd(w, 1) - D1) == 0 and sp.expand(Pd(w2, 2) - Pd(w, 2) - D2) == 0,
                  'S2 N=%d: Delta_1, Delta_2 are the changes of the cyclic sums P_1, P_2 under insertion' % N)
    d1, dN, eta, g = sp.symbols('delta1 deltaN eta gamma')
    for parity in (0, 1):
        par = 'even' if parity == 0 else 'odd'
        gam0 = 1 - (-1) ** parity
        cn = (lambda d: 1 - 2 * d) if parity == 0 else (lambda d: 1 / (1 - 2 * d))
        cT = (1 - 2 * eta) if parity == 0 else (1 - 2 * d1 - 2 * dN + 2 * eta) / ((1 - 2 * d1) * (1 - 2 * dN))
        l1, lN = (dN - eta) / (dN - d1), (eta - d1) / (dN - d1)
        c1, cN = cn(d1), cn(dN)
        log.check(is_zero_rational(cT - (l1 * c1 + lN * cN)),
                  'S2 n %s: c_T is the chord of c_n through delta_1, delta_N at eta' % par)
        D1 = cN * cT + cT * c1 - cN * c1
        log.check(is_zero_rational(D1 - (l1 * c1 ** 2 + lN * cN ** 2)), 'S2 n %s: Delta_1[c] is the chord of c_n^2' % par)
        m = lambda d: d / (1 - gam0 * d)
        mT0 = (eta - gam0 * d1 * dN) / ((1 - gam0 * d1) * (1 - gam0 * dN))
        etaeff = (eta + gam0 * m(d1) * (eta - dN)) / (1 - gam0 * dN)
        log.check(is_zero_rational(mT0 - etaeff) and is_zero_rational(cT - (1 - 2 * (-1) ** parity * mT0))
                  and is_zero_rational(c1 - (1 - 2 * (-1) ** parity * m(d1))),
                  'S2 n %s: m_T(0) = eta_eff, c_T = 1 - 2(-1)^n m_T(0), c = 1 - 2(-1)^n m(0)' % par)
        lhs = (d1 - eta) * (dN - eta) / ((1 - gam0 * d1) ** 2 * (1 - gam0 * dN) ** 2)
        log.check(is_zero_rational(lhs - (cT - c1) * (cT - cN) / 4),
                  'S2 n %s: (d1-eta)(dN-eta)/((1-g d1)^2(1-g dN)^2) = (c_T-c_1)(c_T-c_N)/4' % par)
    mT = (eta - g * d1 * dN) / ((1 - g * d1) * (1 - g * dN))
    m1, mN = d1 / (1 - g * d1), dN / (1 - g * dN)
    log.check(is_zero_rational(sp.diff(mT, g) - (mN * mT + mT * m1 - mN * m1))
              and is_zero_rational(sp.diff(m1, g) - m1 ** 2),
              'S2: d m_T/d gamma = Delta_1[m] and d m_k/d gamma = m_k^2 (eq:mTprime)')
    c1s, c2s, cNm1s, cNs, cTs = sp.symbols('c1 c2 cNm1 cN cT')
    D1 = cNs * cTs + cTs * c1s - cNs * c1s
    D2 = cNm1s * cTs + cNs * c1s + cTs * c2s - cNm1s * c1s - cNs * c2s
    u = {c1s: 1 - c1s, c2s: 1 - c2s, cNm1s: 1 - cNm1s, cNs: 1 - cNs, cTs: 1 - cTs}
    log.check(sp.expand(D1.xreplace(u) - (1 - 2 * cTs + D1)) == 0 and sp.expand(D2.xreplace(u) - (1 - 2 * cTs + D2)) == 0
              and sp.expand(D2 - D1 - ((cTs - c1s) * (cNm1s - cNs) + (cTs - cNs) * (c2s - c1s))) == 0,
              'S2: Delta_d[1-c] = 1 - 2c_T + Delta_d[c]; Delta_2 - Delta_1 = (c_T-c_1)(c_{N-1}-c_N) + (c_T-c_N)(c_2-c_1)')
    ns = sp.Symbol('n')
    second = (-2 * (ns + 1) / (2 * ns + 1) * (1 - cTs) + (1 - 2 * cTs + D1) / 2 + (1 - 2 * cTs + D2) / (2 * (2 * ns + 1)))
    target = D1 / 2 + D2 / (2 * (2 * ns + 1)) - (ns + 1) / (2 * ns + 1)
    upwind2 = (ns + 1) * (1 / (2 * ns + 1) - 1 / (2 * ns + 3))
    T2 = -(ns + 1) / (2 * ns + 3) + D1 / 2 + D2 / (2 * (2 * ns + 1))
    log.check(is_zero_rational(second - target) and is_zero_rational(upwind2 + target - T2),
              'S2: the collection of the proof of prop:transporttwo (symbolic n): eq:transportupwind and T_2')
    # Lambda_2 at theta = 0, symbolic traces
    a, b = sp.symbols('a b')
    Kab = QQ.frac_field(a, b)
    for n in range(1, 5):
        gam0, gam20 = 1 - (-1) ** n, -sp.Rational((-1) ** n, 2 * n + 1)
        L0 = sp.Matrix(L.bloch_A(n, a, 1)) * sp.Matrix(L.bloch_A(n, b, 1))
        j0 = sp.Matrix([(2 * l + 1) * (1 - (-1) ** l) for l in range(n + 1)])
        Ad = DomainMatrix([[Kab.from_sympy(sp.expand(L0[i, k])) for k in range(1, n + 1)] for i in range(1, n + 1)],
                          (n, n), Kab)
        bd = DomainMatrix([[Kab.from_sympy(j0[i])] for i in range(1, n + 1)], (n, 1), Kab)
        uu = Ad.lu_solve(bd).to_Matrix()
        Lam = sum(uu[l - 1] * (1 - (-1) ** l) for l in range(1, n + 1))
        log.check(is_zero_rational(Lam - gam20 / ((1 - gam0 * a) * (1 - gam0 * b))),
                  'S3 n=%d: Lambda_2 = gamma_2(0)/((1-gamma(0) d_1)(1-gamma(0) d_2)), symbolic traces' % n)


# ===========================================================================
# E: series checks for one setting
# ===========================================================================

def cascade(st, base, letters, v):
    """v_{N+1} = v, v_k = (base - d_k P) v_{k+1}; returns the list v_1..v_{N+1} (index k -> v_k) and jumps s_k."""
    N = len(letters)
    vs = {N + 1: v}
    for k in range(N, 0, -1):
        vs[k] = matvec(st.Bd(base, letters[k - 1]), vs[k + 1])
    s = {k: st.J(vs[k + 1]) for k in range(1, N + 1)}
    return vs, s


def check_setting(n, word, eta, tag):
    t0 = time.time()
    N = len(word)
    order = 2 * n + 2 * N + 4
    st = Setting(n, word, eta, order)
    o = order
    one = S(1, o)
    sgn = (-1) ** n
    C = L.C_const(n)
    g20 = -R(sgn, 2 * n + 1)
    # ---------------------------------------------------------------- E1 adjoint data
    ok = truncated_equal(st.J(matvec(st.P0d, st.j)), conj(st.pi0), o)
    ok &= all(truncated_equal(st.gamd[s], conj(st.gam[s]), o) for s in (1, 2))
    pair_ok = True
    for a_, b_ in itertools.product((1, 2), (1, 2)):
        u = st.Q0j
        for _ in range(a_):
            u = st.inv_W(st.A0, st.P0, u)
        u = vadd(matvec(st.A0, u), vsc(u, st.nu0), -1)
        v = st.Q0dj
        for _ in range(b_):
            v = st.inv_W(st.A0d, st.P0d, v)
        lhs = st.ip(u, v)
        rhs = st.gam[a_ + b_ - 1] - st.nu0 * st.gam[a_ + b_]
        pair_ok &= truncated_equal(lhs, rhs, o - 1)
    log.check(ok and pair_ok, 'E1 %s: adjoint data, J(P_0^dag j) = conj pi_0, conj gamma_s, pairing (eq:gammapairing)'
              % tag)
    # ---------------------------------------------------------------- E2 jump coordinates, both cascades
    gam = st.gam[1]
    jc_ok = True
    data = {}
    for side in ('right', 'left'):
        if side == 'right':
            base, Pi, r, nu, v, Lam, letters, g = st.A0, st.P0, st.r0, st.nu0, st.x, st.lam, st.word, st.gam
            varpi = st.ip(st.j, st.psi0) / st.ip(st.r0, st.psi0)
        else:
            base, Pi, r, nu, v, Lam = st.A0d, st.P0d, st.psi0, conj(st.nu0), st.y, conj(st.lam)
            letters, g = tuple(reversed(st.word)), {s: conj(st.gam[s]) for s in st.gam}
            varpi = st.ip(st.j, st.r0) / st.ip(st.psi0, st.r0)
        q = vadd(st.j, matvec(Pi, st.j), -1)
        w = vadd(v, r, -1)
        jc_ok &= all(c.valuation() >= o for c in vadd(matvec(Pi, w), [L.Series.zero(o)] * (n + 1), -1))
        vs, s = cascade(st, base, letters, v)
        # (i): (B^N - Lam) w = sum_i d_i s_i B^{i-1} q
        BNw = w
        for _ in range(N):
            BNw = matvec(base, BNw)
        lhs = vadd(BNw, vsc(w, Lam), -1)
        rhs = [L.Series.zero(o)] * (n + 1)
        Bq = q
        for i in range(1, N + 1):
            rhs = vadd(rhs, vsc(Bq, s[i] * letters[i - 1]))
            Bq = matvec(base, Bq)
        jc_ok &= all(truncated_equal(x1, x2, o) for x1, x2 in zip(lhs, rhs))
        # (ii): Lam = nu^N - varpi sum d_i nu^{i-1} s_i
        nup = [one]
        for _ in range(N + 1):
            nup.append(nup[-1] * nu)
        ii = nup[N]
        for i in range(1, N + 1):
            ii = ii - varpi * nup[i - 1] * s[i] * letters[i - 1]
        jc_ok &= truncated_equal(ii, Lam, o)
        # (iii): s_k = alpha_{k+1} J(r) + sum_{i<=k} d_i g_{N-1-k+i} s_i + Lam sum_{i>k} d_i g_{i-k-1} s_i
        BN = eye(n + 1, o)
        for _ in range(N):
            BN = mm(BN, base)
        MBL = [[BN[i][k] - (Lam if i == k else L.Series.zero(o)) for k in range(n + 1)] for i in range(n + 1)]
        RBq = st.inv_W(MBL, Pi, q)          # (B^N - Lam)^{-1} q on the complement of the eigenline

        def gp(p):
            u = RBq
            for _ in range(p):
                u = matvec(base, u)
            return st.J(u)
        gcache = {}
        for k in range(1, N + 1):
            alpha = nup[N - k]
            for i in range(k + 1, N + 1):
                alpha = alpha - varpi * letters[i - 1] * nup[i - k - 1] * s[i]
            val = alpha * st.J(r)
            for i in range(1, k + 1):
                p = N - 1 - k + i
                gcache.setdefault(p, gp(p))
                val = val + gcache[p] * s[i] * letters[i - 1]
            for i in range(k + 1, N + 1):
                p = i - k - 1
                gcache.setdefault(p, gp(p))
                val = val + Lam * gcache[p] * s[i] * letters[i - 1]
            jc_ok &= truncated_equal(val, s[k], o)
        data[side] = dict(base=base, Pi=Pi, r=r, nu=nu, letters=letters, g=g, q=q, w=w, s=s, nup=nup)
    log.check(jc_ok, 'E2 %s: jump coordinates (i), (ii), (iii) hold exactly for both cascades' % tag)
    # ---------------------------------------------------------------- E3 jumps to first order
    js_ok = True
    for side in ('right', 'left'):
        dd = data[side]
        letters, nu, g, s = dd['letters'], dd['nu'], dd['g'], dd['s']
        mu = [one * d / (one - g[1] * d) for d in letters]
        Jr = st.J(dd['r'])
        st_ = {}
        for k in range(1, N + 1):
            st_[k] = divv(s[k], dd['nup'][N - k]) if N - k > 0 else s[k]
            pred = Jr * (one + nu * g20 * mu[(k - 2) % N]) / (one - g[1] * letters[k - 1])
            js_ok &= truncated_equal(st_[k], pred, n + 3)
        Binv = lambda u: st.inv_W(dd['base'], dd['Pi'], u)
        w2 = vadd(vsc(Binv(dd['q']), st_[N] * letters[N - 1]),
                  vsc(Binv(Binv(dd['q'])), nu * st_[N - 1] * letters[N - 2]))
        js_ok &= all(truncated_equal(a1, a2, n + 3) for a1, a2 in zip(dd['w'], w2))
        dd['st'] = st_
    log.check(js_ok, 'E3 %s: scaled jumps (eq:jumpsolve) and the two-term correction to O(theta^(n+3)), both sides' % tag)
    # ---------------------------------------------------------------- E4 tau in jump coordinates
    wx, wy = data['right']['w'], data['left']['w']
    num = st.ip(vadd(matvec(st.A0, wx), vsc(wx, st.nu0), -1), wy) - st.J(st.x) * conj(st.J(st.y)) * st.eta
    xy = st.ip(st.x, st.y)
    ok4 = truncated_equal(st.tau, st.nu0 + num / xy, o - 1)
    ok4 &= truncated_equal(xy, st.ip(st.r0, st.psi0) + st.ip(wx, wy), o)
    log.check(ok4, 'E4 %s: tau = nu_0 + (<(A_0 - nu_0) w_x, w_y> - eta J(x) conj J(y))/<x, y> (eq:taujumps)' % tag)
    # ---------------------------------------------------------------- E5 the two eigenvectors
    m = mweights(st, gam)
    mm_ = lambda k: m[(k - 1) % N]
    Jr0, Jpsi0 = st.J(st.r0), st.J(st.psi0)
    ok5 = truncated_equal(st.J(st.x), Jr0 * (one + st.nu0 * g20 * mm_(N - 1)) / (one - gam * st.word[-1]), n + 3)
    ok5 &= truncated_equal(conj(st.J(st.y)), conj(Jpsi0) * (one + st.nu0 * g20 * mm_(2)) / (one - gam * st.word[0]), n + 3)
    a1 = data['right']['st'][N] * st.word[-1]
    a2 = st.nu0 * data['right']['st'][N - 1] * st.word[-2]
    b1 = data['left']['st'][N] * st.word[0]
    b2 = conj(st.nu0) * data['left']['st'][N - 1] * st.word[1 % N]
    ok5 &= truncated_equal(a1, Jr0 * mm_(N) * (one + st.nu0 * g20 * mm_(N - 1)), n + 3)
    ok5 &= truncated_equal(a2, st.nu0 * Jr0 * mm_(N - 1), n + 3)
    ok5 &= truncated_equal(conj(b1), conj(Jpsi0) * mm_(1) * (one + st.nu0 * g20 * mm_(2)), n + 3)
    ok5 &= truncated_equal(conj(b2), st.nu0 * conj(Jpsi0) * mm_(2), n + 3)
    log.check(ok5, 'E5 %s: J(x), conj J(y), a_1, a_2, conj b_1, conj b_2 of lem:twocascades to O(theta^(n+3))' % tag)
    # ---------------------------------------------------------------- E6 closed form
    d1, dN = st.word[0], st.word[-1]
    mT = (one * st.eta - gam * (d1 * dN)) / ((one - gam * d1) * (one - gam * dN))
    D2 = mm_(N - 1) * mT + mm_(N) * mm_(1) + mT * mm_(2) - mm_(N - 1) * mm_(1) - mm_(N) * mm_(2)
    closed = st.nu0 - st.pi0 * (mT + st.nu0 * g20 * D2)
    v6 = (st.tau - closed).valuation()
    log.check(v6 >= 2 * n + 4, 'E6 %s: tau = nu_0 - pi_0 (m_T + nu_0 gamma_2(0) Delta_2[m]) + O(theta^%d) '
              '(difference of valuation %d)' % (tag, 2 * n + 4, v6))
    # ---------------------------------------------------------------- E7 constants one order further
    ratio = shift(st.pi0, 1) / shift(st.nu0, 1)
    ok7 = truncated_equal(gam, ser(1 - sgn * Z, o) - ratio, o - 2)
    pi2 = [ZERO] * o
    pi2[2 * n + 2] = L.gq(2 * sgn * C)
    pi2[2 * n + 3] = L.gq(2 * sgn * C) * I_ * L.gq(R(2 * (n + 1), 2 * n + 1))
    ok7 &= truncated_equal(st.pi0, L.Series(pi2, o), 2 * n + 4)
    nu1 = L.physical_branch(L.charpoly_laurent((R(1),), n), o)
    ok7 &= truncated_equal(nu1, -conj(st.nu0), o)
    re = (st.nu0 + conj(st.nu0)) * QQ_I(R(1, 2), 0)
    re_pred = [ZERO] * o
    re_pred[2 * n + 2] = L.gq(C)
    ok7 &= truncated_equal(re, L.Series(re_pred, o), 2 * n + 4)
    log.check(ok7, 'E7 %s: gamma = 1 - (-1)^n e^(i theta) - pi_0/nu_0; pi_0 to two terms (eq:piphase); '
              'nu_1 = -conj nu_0; Re nu_0 = C_n theta^(2n+2) + O(theta^(2n+4))' % tag)
    # ---------------------------------------------------------------- E11 the two quadratic forms (rem:transportweights)
    g0 = 1 - sgn
    m0 = [d / (1 - g0 * d) for d in st.word]
    m0c = lambda k: m0[(k - 1) % N]
    mT0 = (st.eta - g0 * d1 * dN) / ((1 - g0 * d1) * (1 - g0 * dN))
    D1m = m0c(N) * mT0 + mT0 * m0c(1) - m0c(N) * m0c(1)
    D2m = m0c(N - 1) * mT0 + m0c(N) * m0c(1) + mT0 * m0c(2) - m0c(N - 1) * m0c(1) - m0c(N) * m0c(2)
    tau_m = st.nu0 - st.pi0 * L.gq(mT0) + st.pi0 * st.nu0 * L.gq(sgn * (D1m + D2m / (2 * n + 1)))
    nuN1 = one
    for _ in range(N - 1):
        nuN1 = nuN1 * st.nu0
    sq = sum(x ** 2 for x in m0)
    nb = sum(m0c(k) * m0c(k - 1) for k in range(1, N + 1))
    lam_m = nuN1 * st.nu0 - st.pi0 * nuN1 * L.gq(sum(m0)) + st.pi0 * nuN1 * st.nu0 * L.gq(sgn * (sq + nb / (2 * n + 1)))
    ok11 = truncated_equal(st.tau, tau_m, 2 * n + 4) and truncated_equal(st.lam, lam_m, N + 2 * n + 3)
    log.check(ok11, 'E11 %s: the expansions of rem:transportweights for tau (to O(theta^%d)) and lambda_h '
              '(to O(theta^%d))' % (tag, 2 * n + 4, N + 2 * n + 3))
    # ---------------------------------------------------------------- E9 quadratic part and E10 full eigenvalue
    X0 = schur_X0(st)
    lam2 = second_derivative(st)
    ok9 = truncated_equal(lam2, X0, o - 2) and X0.valuation() >= 2 * n + 2
    Lam = Lambda_N(n, st.word)
    gam0 = 1 - sgn
    Xi = -2 * sgn * Lam * (d1 - st.eta) * (dN - st.eta) / ((1 - gam0 * d1) * (1 - gam0 * dN))
    ok9 &= sp.simplify(coeff(X0, 2 * n + 2) - C * Xi) == 0
    if N == 2:
        cs = [L.trace_constant(n, d) for d in st.word]
        cT = c_T(n, st.word, st.eta)
        ok9 &= sp.simplify(Xi - (cT - cs[0]) * (cT - cs[1]) / (2 * (2 * n + 1))) == 0
    log.check(ok9, 'E9 %s: lambda\'\'(0)/2 = X(0) of eq:schur, X(0) = O(theta^(2n+2)), leading coefficient C_n Xi_N, '
              'Xi_N = %s' % (tag, L.sstr(Xi)))
    rr = R(3, 5)
    eps = L.Series([ZERO] * (N - 1) + [L.gq(rr)], o)
    lam_e = eigpair_value(madd(st.L, mscale(st.A[st.eta], eps)), st.lam)
    E = lam_e - st.lam - eps * st.tau
    ok10 = E.valuation() >= 2 * n + 2 * N
    if N == 2:
        ok10 &= sp.simplify(coeff(E, 2 * n + 4) - rr ** 2 * C * Xi) == 0
    log.check(ok10, 'E10 %s: eigenvalue of L + r theta^(N-1) A_eta minus lambda_h and r theta^(N-1) tau is '
              'O(theta^(2n+2N))%s' % (tag, ', leading coefficient r^2 C_n Xi_2' if N == 2 else ''))
    L.CheckLog.info('%s: lemma checks done in %.1f s' % (tag, time.time() - t0))
    return st


def eigpair_value(Mm, start):
    """Physical eigenvalue of a series matrix by the fixed point lam = (M x)_0, x_0 = 1."""
    n1 = len(Mm)
    o = start.order
    lam = start
    for _ in range(4 * o):
        A = [[(lam if i == k else L.Series.zero(o)) - Mm[i][k] for k in range(1, n1)] for i in range(1, n1)]
        xr = solve(A, [Mm[i][0] for i in range(1, n1)])
        new = dot(Mm[0], [S(1, o)] + xr)
        if new == lam:
            return lam
        lam = new
    raise RuntimeError('no convergence')


def schur_X0(st):
    """X(0) = <R_0 Q_L (A_eta - nu_0) x, Q_L^dag (A_eta^dag - conj nu_0) y>/<x, y>, R_0 the reduced resolvent."""
    n1 = st.n + 1
    o = st.order
    xy = st.ip(st.x, st.y)
    PiL = [[st.x[i] * conj(st.y[k]) * st.Mdiag[k] / xy for k in range(n1)] for i in range(n1)]   # x <., y>/<x, y>
    QL = madd(eye(n1, o), PiL, -1)
    QLd = st.adj(QL)
    u = matvec(QL, vadd(matvec(st.A[st.eta], st.x), vsc(st.x, st.nu0), -1))
    Aetad = st.adj(st.A[st.eta])
    v = matvec(QLd, vadd(matvec(Aetad, st.y), vsc(st.y, conj(st.nu0)), -1))
    # R_0 u: solve (lam - L) w = u with Pi_L w = 0
    M = [[(st.lam if i == k else L.Series.zero(o)) - st.L[i][k] for k in range(n1)] for i in range(n1)]
    w = st.inv_W(M, PiL, u)
    return st.ip(w, v) / xy


def second_derivative(st):
    """lambda''(0)/2 for the eigenvalue of L + eps A_eta, from the characteristic polynomial (no eigenvectors)."""
    n, N, o = st.n, st.N, st.order
    lam_s, eps_s = sp.symbols('lam eps')
    zA = lambda d: L._expand(L.mass_inverse(n) * L._expand(Z * L.bloch_B(n, d, Z)))
    Mz = sp.eye(n + 1)
    for d in st.word:
        Mz = L._expand(Mz * zA(d))
    Mt = L._expand(Mz + eps_s * Z ** (N - 1) * zA(st.eta))
    cp = sp.expand(sp.Matrix(Mt).charpoly(lam_s).as_expr().subs(lam_s, Z ** N * lam_s))
    Pp = sp.Poly(cp, lam_s, eps_s, Z, domain=QQ)
    shift_z = N * (n + 1)
    coeffs = {}
    for (kl, ke, kz), c in Pp.terms():
        coeffs.setdefault((kl, ke), {})
        coeffs[(kl, ke)][kz - shift_z] = coeffs[(kl, ke)].get(kz - shift_z, 0) + c
    serc = {k: L.laurent_series(v, o) for k, v in coeffs.items()}
    lam = st.lam

    def D(a, b):
        """d^a/dlam^a d^b/deps^b of the polynomial at (lam, 0), divided by nothing (falling factorials)."""
        s = L.Series.zero(o)
        for (kl, ke), sv in serc.items():
            if ke != b or kl < a:
                continue
            f = 1
            for t in range(a):
                f *= (kl - t)
            term = sv * f
            for _ in range(kl - a):
                term = term * lam
            s = s + term
        fb = 1
        for t in range(b):
            fb *= (b - t)
        return s * fb
    Fl, Fe, Fll, Fle, Fee = D(1, 0), D(0, 1), D(2, 0), D(1, 1), D(0, 2)
    l1 = -Fe / Fl
    if not truncated_equal(l1, st.tau, o - 1):
        raise RuntimeError('tau from the characteristic polynomial disagrees with the eigenvector formula')
    l2 = -(Fee + Fle * l1 * 2 + Fll * l1 * l1) / Fl
    return l2 * QQ_I(R(1, 2), 0)


def Lambda_N(n, word):
    L0 = sp.eye(n + 1)
    for d in word:
        L0 = L0 * sp.Matrix(L.bloch_A(n, d, 1))
    j0 = sp.Matrix([(2 * l + 1) * (1 - (-1) ** l) for l in range(n + 1)])
    u = L0[1:, 1:].LUsolve(j0[1:, :])
    return sp.nsimplify(sum(u[l - 1] * (1 - (-1) ** l) for l in range(1, n + 1)))


def c_T(n, word, eta):
    d1, dN = R(word[0]), R(word[-1])
    if n % 2 == 0:
        return 1 - 2 * R(eta)
    return (1 - 2 * d1 - 2 * dN + 2 * R(eta)) / ((1 - 2 * d1) * (1 - 2 * dN))


def T2_law(n, word, eta):
    N = len(word)
    c = [L.trace_constant(n, d) for d in word]
    cc = lambda k: c[(k - 1) % N]
    cT = c_T(n, word, eta)
    D1 = cc(N) * cT + cT * cc(1) - cc(N) * cc(1)
    D2 = cc(N - 1) * cT + cc(N) * cc(1) + cT * cc(2) - cc(N - 1) * cc(1) - cc(N) * cc(2)
    return cT, D1, D2, -R(n + 1, 2 * n + 3) + D1 / 2 + D2 / (2 * (2 * n + 1))


def tau_charpoly(n, word, eta, order):
    """tau from the characteristic polynomial of L + a A_eta: tau = -P_a/P_lambda at the physical root."""
    st = type('obj', (), {})()
    st.n, st.N, st.order, st.word, st.eta = n, len(word), order, tuple(R(d) for d in word), R(eta)
    st.lam = L.physical_branch(L.charpoly_laurent(st.word, n), order)
    lam_s, eps_s = sp.symbols('lam eps')
    zA = lambda d: L._expand(L.mass_inverse(n) * L._expand(Z * L.bloch_B(n, d, Z)))
    Mz = sp.eye(n + 1)
    for d in st.word:
        Mz = L._expand(Mz * zA(d))
    N = len(word)
    Mt = L._expand(Mz + eps_s * Z ** (N - 1) * zA(st.eta))
    cp = sp.expand(sp.Matrix(Mt).charpoly(lam_s).as_expr().subs(lam_s, Z ** N * lam_s))
    Pp = sp.Poly(cp, lam_s, eps_s, Z, domain=QQ)
    shift_z = N * (n + 1)
    c0, c1 = {}, {}
    for (kl, ke, kz), c in Pp.terms():
        tgt = c0 if ke == 0 else c1 if ke == 1 else None
        if tgt is None:
            continue
        tgt.setdefault(kl, {})
        tgt[kl][kz - shift_z] = tgt[kl].get(kz - shift_z, 0) + c
    Fl = L.Series.zero(order)
    for kl, d in c0.items():
        if kl >= 1:
            term = L.laurent_series(d, order) * kl
            for _ in range(kl - 1):
                term = term * st.lam
            Fl = Fl + term
    Fe = L.Series.zero(order)
    for kl, d in c1.items():
        term = L.laurent_series(d, order)
        for _ in range(kl):
            term = term * st.lam
        Fe = Fe + term
    return -Fe / Fl


def check_law(n, word, eta, tag, nu0_cache):
    """E8: c_T and T_2 from tau computed through the characteristic polynomial, and eq:transportupwind."""
    order = 2 * n + 5
    tau = tau_charpoly(n, word, eta, order)
    if n not in nu0_cache:
        nu0_cache[n] = L.physical_branch(L.charpoly_laurent((R(0),), n), order)
    nu0 = nu0_cache[n]
    C = L.C_const(n)
    rel = shift(tau, 1) / I_
    low = all(rel.c[k] == ZERO for k in range(1, 2 * n + 1)) and rel.c[0] == ONE
    e1 = sp.nsimplify(coeff(rel, 2 * n + 1) / (-sp.I * C))
    e2 = sp.nsimplify(coeff(rel, 2 * n + 2) / C)
    cT, D1, D2, T2 = T2_law(n, word, eta)
    up = shift(tau - nu0, 1) / I_
    u1 = sp.nsimplify(coeff(up, 2 * n + 1) / (sp.I * C))
    u2 = sp.nsimplify(coeff(up, 2 * n + 2) / C)
    ok = low and sp.simplify(e1 - cT) == 0 and sp.simplify(e2 - T2) == 0
    ok_up = (all(up.c[k] == ZERO for k in range(2 * n + 1)) and sp.simplify(u1 - (1 - cT)) == 0
             and sp.simplify(u2 - (D1 / 2 + D2 / (2 * (2 * n + 1)) - R(n + 1, 2 * n + 1))) == 0)
    log.check(ok and ok_up, 'E8 %s: c_T = %s, T_2 = %s (found %s, %s), and eq:transportupwind'
              % (tag, L.sstr(cT), L.sstr(T2), L.sstr(e1), L.sstr(e2)))
    return e1, e2


def rand_trace(rng, n):
    while True:
        d = R(rng.randint(-6, 14), rng.choice([3, 4, 5, 6, 7, 8, 9]))
        if not (n % 2 == 1 and d == R(1, 2)):
            return d


def main():
    t0 = time.time()
    check_symbolic()
    L.CheckLog.info('symbolic checks done in %.1f s' % (time.time() - t0))
    lemma_words = [((1, 1, 0), 0), ((1, 0, 1), R(1, 4)), ((R(1, 3), R(3, 4)), R(1, 4)), ((1, 0), R(2, 3)),
                   ((R(-1, 2), R(7, 5)), 2), ((R(3, 4), R(1, 4), 1), R(2, 7)), ((1, R(1, 5), 0, R(3, 4)), 1),
                   ((R(-1, 4), R(5, 4), R(1, 3), 2, R(2, 3)), R(-1, 3))]
    for n in (1, 2, 3, 4):
        for word, eta in lemma_words:
            if n % 2 == 1 and any(R(d) == R(1, 2) for d in word):
                continue
            tag = 'n=%d word=(%s) eta=%s' % (n, ','.join(L.sstr(R(d)) for d in word), L.sstr(R(eta)))
            check_setting(n, word, eta, tag)
    L.CheckLog.info('lemma checks done in %.1f s' % (time.time() - t0))
    rng = random.Random(20261010)
    nu0_cache = {}
    for n in (1, 2, 3, 4):
        for N in (2, 3, 4, 5, 6):
            for _ in range(3):
                word = tuple(rand_trace(rng, n) for _ in range(N))
                for eta in (rand_trace(rng, 2), R(0)):
                    tag = 'n=%d N=%d word=(%s) eta=%s' % (n, N, ','.join(L.sstr(d) for d in word), L.sstr(eta))
                    check_law(n, word, eta, tag, nu0_cache)
    # special cases of rem:transportcases
    for n in (1, 2, 3, 4):
        for word in ((1, 1, 0), (0, 1, 1)):
            for eta in (0, R(1, 2), R(-2, 3)):
                cT, _, _, T2 = T2_law(n, word, eta)
                e1, e2 = check_law(n, word, eta, 'n=%d Airy word %s eta=%s' % (n, word, L.sstr(R(eta))), nu0_cache)
                log.check(sp.simplify(e2 + (1 + (2 * n + 3) * cT) / ((2 * n + 1) * (2 * n + 3))) == 0,
                          'E8 n=%d %s eta=%s: T_2 = -(1+(2n+3)c_T)/((2n+1)(2n+3))' % (n, word, L.sstr(R(eta))))
        vals = set()
        for eta in (0, R(1, 3), 2):
            vals.add(check_law(n, (1, 0), eta, 'n=%d heat word (1,0) eta=%s' % (n, L.sstr(R(eta))), nu0_cache)[1])
        log.check(len(vals) == 1 and vals.pop() == -R(2 * (n + 2), (2 * n + 1) * (2 * n + 3)),
                  'E8 n=%d heat word (1,0): T_2 = -2(n+2)/((2n+1)(2n+3)) for every eta' % n)
        for eta in (R(1, 4), R(-1, 2)) if n % 2 == 1 else (R(1, 2), R(-1, 2)):
            word = (eta, eta, eta)
            order = 2 * n + 5
            tau = tau_charpoly(n, word, eta, order)
            mu = L.physical_branch(L.charpoly_laurent((R(eta),), n), order)
            log.check(truncated_equal(tau, mu, order),
                      'E8 n=%d constant word (eta,eta,eta), eta=%s: tau is the eigenvalue of A_eta' % (n, L.sstr(R(eta))))
    L.CheckLog.info('total time %.1f s' % (time.time() - t0))
    log.finish()


if __name__ == '__main__':
    main()
