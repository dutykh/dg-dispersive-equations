#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the second proof of the second-order transport law: the lemmas with an arbitrary base.

Mathematics.  For a real trace beta (the base, beta != 1/2 when n is odd) let nu_beta be the physical eigenvalue
of A_beta, E_beta its spectral projection, Q_beta = I - E_beta, tau_{s,beta} = J(A_beta^{-s} Q_beta j) and
pi_beta = J(E_beta j).  Since A_delta = A_beta - (delta - beta) P, every lemma of the first proof holds with A_0
replaced by A_beta and the letters delta replaced by delta - beta; the first proof takes beta = 0 and the second
one beta = eta, the transport trace, for which the jump term of the transport factor disappears.  The second proof
gives, with u_k = c_k - c_n(eta),
    (tau - nu_eta)/(i theta) = -i C_n (c_T - c_n(eta)) theta^{2n+1} + C_n I_eta theta^{2n+2} + O(theta^{2n+3}),
    I_eta = -n/(2n+1) u_1 u_N - (u_1 u_{N-1} + u_N u_2)/(2(2n+1))
            + (c_T - c_n(eta)) (2(n+1) c_n(eta)/(2n+1) + (u_1 + u_N)/2 + (u_{N-1} + u_2)/(2(2n+1))),
    c_T - c_n(eta) = omega_eta u_1 u_N,   omega_eta = (-1)^n tau_1(0) (1 - tau_1(0) eta)/2,
and T_2 = q_2(c_n(eta)) + I_eta, q_2(c) = (n+1)(c^2/(2n+1) - 1/(2n+3)), which is the law of the first proof.

Tests (S = symbolic, exact rational arithmetic; E = exact power series in theta with Gaussian rational
coefficients, z = exp(i theta)):
  S1  the exact transmission J(A_beta(z)^{-1} j) = (1 - (-1)^n z)/((1 - beta) + (-1)^n beta z), symbolic z and beta,
      n = 1..4;
  S2  the constants of the base at zero phase, tau_{1,beta}(0) = tau_1(0)/(1 - tau_1(0) beta) and
      tau_{2,beta}(0) = tau_2(0)/(1 - tau_1(0) beta)^2, symbolic beta, n = 1..5, and
      1 - tau_{1,beta}(0)(delta - beta) = (1 - tau_1(0) delta)/(1 - tau_1(0) beta);
  S3  the algebra: the weights at zero phase m_beta(delta) = (-1)^{n+1} (1 - tau_1(0) beta)^2 (c_n(delta) - c_n(beta))/2;
      c_T - c_n(eta) = omega_eta u_1 u_N; the expansion of the closed form with beta = eta into the interaction
      form (both parities, symbolic n); T_2 = q_2(c_n(eta)) + I_eta;
  E1  the adjoint data with base beta: J(E_beta^dag j) = conj pi_beta, the conjugate constants, and the pairing
      <(A_beta - nu_beta) A_beta^{-p} Q_beta j, (A_beta^dag)^{-q} Q_beta^dag j> = tau_{p+q-1,beta} - nu_beta tau_{p+q,beta};
  E2  the jump coordinates (i), (ii), (iii) for both cascades with base A_beta and A_beta^dag;
  E3  the jumps to first order and the two-term correction, both cascades;
  E4  tau = nu_beta + (<(A_beta - nu_beta) w_x, w_y> - (eta - beta) J(x) conj J(y))/<x, y>;
  E5  the two eigenvectors to first order with base beta;
  E6  the closed form tau = nu_beta - pi_beta (m_T + nu_beta tau_{2,beta}(0) Delta_2[m]) + O(theta^{2n+4});
  E7  the constants of the base one order further: the series of tau_{1,beta}(theta), its first coefficient
      -i (-1)^n/(1 - tau_1(0) beta)^2, the two terms of pi_beta, nu_{1-beta} = -conj nu_beta,
      Re nu_beta = C_n c_n(beta) theta^{2n+2} + O(theta^{2n+4}), and the one-letter relation
      nu_{1-beta} = nu_beta - pi_beta mt (1 + nu_beta tau_{2,beta}(0) mt) + O(theta^{2n+4}),
      mt = (1 - 2 beta)/(1 - tau_{1,beta}(theta)(1 - 2 beta));
  E8  the interaction form against tau computed from the characteristic polynomial of L + a A_eta (no
      eigenvectors) and nu_eta from that of A_eta, n = 1..4, N = 2..6, random words and transport traces, and
      the corollary tau = nu_eta + O(theta^{2n+4}) when delta_1 = delta_N = eta.
Ranges: E1-E7 for n = 1..4 and eight (word, eta, beta) settings, with beta = 0, beta = eta and other bases.

Run time: about two minutes (SymPy 1.14).
"""

import random
import time

import sympy as sp
from sympy import Rational as R
from sympy.polys.domains import QQ_I

import ldg_symbol as L
import c10_transport_second_order as T2
from c10_transport_second_order import (S, ser, smat, eye, mm, matvec, vadd, vsc, conj, eigvec, shift, divv,
                                        truncated_equal, coeff, cascade)

log = L.CheckLog()
Z = L.Z
I_ = L.I_GQ
ONE = QQ_I.one
ZERO = QQ_I.zero


def tau1_0(n):
    return 1 - (-1) ** n


def tau2_0(n):
    return -R((-1) ** n, 2 * n + 1)


def c_n(n, d):
    return L.trace_constant(n, d)


# ===========================================================================
# Series data with an arbitrary base trace
# ===========================================================================

class SettingB(T2.Setting):
    """The objects of the proof with the base A_beta in place of A_0."""

    def __init__(self, n, word, eta, beta, order):
        self.n, self.N, self.order = n, len(word), order
        self.word = tuple(R(d) for d in word)
        self.eta, self.beta = R(eta), R(beta)
        n1 = n + 1
        o = order
        traces = set(self.word) | {self.eta, self.beta, 1 - self.beta, R(0)}
        self.A = {d: smat(L.bloch_A(n, d, Z), o) for d in traces}
        self.Mdiag = [R(1, 2 * l + 1) for l in range(n1)]
        self.Jrow = [ser(1 - Z * (-1) ** l, o) for l in range(n1)]
        self.j = [ser((2 * l + 1) * (1 - Z ** -1 * (-1) ** l), o) for l in range(n1)]
        self.Pm = [[self.j[i] * self.Jrow[k] for k in range(n1)] for i in range(n1)]
        self.e0 = [S(1, o)] + [L.Series.zero(o) for _ in range(n)]
        Lm = eye(n1, o)
        for d in self.word:
            Lm = mm(Lm, self.A[d])
        self.L = Lm
        self.nuB = L.physical_branch(L.charpoly_laurent((self.beta,), n), o)
        self.nuR = L.physical_branch(L.charpoly_laurent((1 - self.beta,), n), o)
        self.lam = L.physical_branch(L.charpoly_laurent(self.word, n), o)
        self.AB = self.A[self.beta]
        self.ABd = self.adj(self.AB)
        _, _, self.PB = self.spectral(self.AB, self.nuB)
        self.PBd = self.adj(self.PB)
        self.rB = matvec(self.PB, self.e0)
        self.psiB = matvec(self.PBd, self.e0)
        self.QBj = vadd(self.j, matvec(self.PB, self.j), -1)
        self.QBdj = vadd(self.j, matvec(self.PBd, self.j), -1)
        self.gam = {}
        u = self.QBj
        for s in range(1, 5):
            u = self.inv_W(self.AB, self.PB, u)
            self.gam[s] = self.J(u)
        self.gamd = {}
        u = self.QBdj
        for s in range(1, 3):
            u = self.inv_W(self.ABd, self.PBd, u)
            self.gamd[s] = self.J(u)
        self.piB = self.J(matvec(self.PB, self.j))
        self.Ld = self.adj(self.L)
        x = eigvec(self.L, self.lam)
        self.x = vsc(x, self.ip(self.rB, self.psiB) / self.ip(x, self.psiB))
        y = eigvec(self.Ld, conj(self.lam))
        self.y = vsc(y, self.ip(self.psiB, self.rB) / self.ip(y, self.rB))
        self.tau = self.ip(matvec(self.A[self.eta], self.x), self.y) / self.ip(self.x, self.y)


# ===========================================================================
# S: symbolic checks
# ===========================================================================

def zero_rational(expr):
    return sp.cancel(sp.together(sp.expand(expr))) == 0


def check_symbolic():
    z, b, d, eta = sp.symbols('z beta delta eta')
    for n in range(1, 5):
        Ab = sp.Matrix(L.bloch_A(n, b, z))
        jv = sp.Matrix([(2 * l + 1) * (1 - z ** -1 * (-1) ** l) for l in range(n + 1)])
        Jr = sp.Matrix([[1 - z * (-1) ** l for l in range(n + 1)]])
        sol = Ab.LUsolve(jv)
        val = sp.cancel(sp.together((Jr * sol)[0, 0]))
        target = (1 - (-1) ** n * z) / ((1 - b) + (-1) ** n * b * z)
        log.check(zero_rational(val - target),
                  'S1 n=%d: J(A_beta(z)^{-1} j) = (1 - (-1)^n z)/((1 - beta) + (-1)^n beta z), symbolic z, beta' % n)
    for n in range(1, 6):
        A0b = sp.Matrix(L.bloch_A(n, b, 1))
        W = A0b[1:, 1:]
        j0 = sp.Matrix([(2 * l + 1) * (1 - (-1) ** l) for l in range(1, n + 1)])
        J0 = sp.Matrix([[1 - (-1) ** l for l in range(1, n + 1)]])
        u1 = W.LUsolve(j0)
        u2 = W.LUsolve(u1)
        t1 = sp.cancel((J0 * u1)[0, 0])
        t2 = sp.cancel((J0 * u2)[0, 0])
        e = 1 - tau1_0(n) * b
        ok = zero_rational(t1 - tau1_0(n) / e) and zero_rational(t2 - tau2_0(n) / e ** 2)
        ok &= zero_rational((1 - (tau1_0(n) / e) * (d - b)) - (1 - tau1_0(n) * d) / e)
        log.check(ok, 'S2 n=%d: tau_{1,beta}(0) = tau_1(0)/(1 - tau_1(0) beta), tau_{2,beta}(0) = tau_2(0)/(1 - '
                      'tau_1(0) beta)^2, and 1 - tau_{1,beta}(0)(delta - beta) = (1 - tau_1(0) delta)/(1 - tau_1(0) beta)'
                  % n)
    # S3: algebra, for each parity, with symbolic letters
    d1, d2, dm, dN = sp.symbols('d1 d2 dm dN')
    nn = sp.Symbol('n', positive=True)
    for par in (0, 1):
        sgn = 1 if par == 0 else -1
        t1 = 1 - sgn
        cfun = (lambda x: 1 - 2 * x) if par == 0 else (lambda x: 1 / (1 - 2 * x))
        e = 1 - t1 * eta
        ce = cfun(eta)
        ok = True
        for dd in (d1, dN):
            mw = (dd - eta) / (1 - (t1 / e) * (dd - eta))
            ok &= zero_rational(mw - (-sgn) * e ** 2 * (cfun(dd) - ce) / 2)
        cT = (1 - 2 * eta) if par == 0 else (1 - 2 * d1 - 2 * dN + 2 * eta) / ((1 - 2 * d1) * (1 - 2 * dN))
        omega = sgn * t1 * e / 2
        ok &= zero_rational(cT - ce - omega * (cfun(d1) - ce) * (cfun(dN) - ce))
        log.check(ok, 'S3 parity %d: weights at zero phase in the base eta, and c_T - c_n(eta) = omega_eta u_1 u_N' % par)
        # expansion of the closed form with beta = eta, coefficient by coefficient (symbolic n)
        u1, u2, um, uN, cet = sp.symbols('u1 u2 um uN c_eta')
        if par == 0:
            ee, cet_val = sp.Integer(1), cet
        else:
            ee, cet_val = 1 / cet, cet
        C = sp.Symbol('C')
        P = 2 * sgn * C / ee ** 2                 # pi_eta = P theta^{2n+2} (1 + i phi theta)
        phi = 2 * (nn + 1) * cet_val / (2 * nn + 1)
        tau0 = t1 / ee                           # tau_{1,eta}(0)
        taup = -sp.I * sgn / ee ** 2             # first-order coefficient of tau_{1,eta}
        tau2 = -sgn / ((2 * nn + 1) * ee ** 2)   # tau_{2,eta}(0)
        m0 = lambda u: (-sgn) * ee ** 2 * u / 2
        th = sp.Symbol('theta')
        tau1 = tau0 + taup * th
        m = lambda u: m0(u) + taup * th * m0(u) ** 2
        mT = -tau1 * m(u1) * m(uN)
        D2 = m(um) * mT + m(uN) * m(u1) + mT * m(u2) - m(um) * m(u1) - m(uN) * m(u2)
        nu = sp.I * th
        expr = -(P * (1 + sp.I * phi * th)) * (mT + nu * tau2 * D2)     # (tau - nu_eta)/theta^{2n+2}, to O(theta^2)
        ser_ = sp.expand(sp.series(expr, th, 0, 2).removeO())
        c0 = ser_.coeff(th, 0)
        c1 = ser_.coeff(th, 1)
        # (tau - nu)/(i theta) = (c0 theta^{2n+2} + c1 theta^{2n+3})/(i theta)
        first = sp.simplify(c0 / sp.I)
        second = sp.simplify(c1 / sp.I)
        omega_s = sgn * t1 * ee / 2
        dc = omega_s * u1 * uN
        first_pred = -sp.I * C * dc
        I_eta = (-nn / (2 * nn + 1) * u1 * uN - (u1 * um + uN * u2) / (2 * (2 * nn + 1))
                 + dc * (2 * (nn + 1) * cet_val / (2 * nn + 1) + (u1 + uN) / 2 + (um + u2) / (2 * (2 * nn + 1))))
        ok = sp.simplify(first - first_pred) == 0 and sp.simplify(second - C * I_eta) == 0
        log.check(ok, 'S3 parity %d: the closed form with beta = eta expands into the interaction form (symbolic n)' % par)
        # T_2 = q_2(c_eta) + I_eta, given c_T = c_eta + omega u_1 u_N
        cc = {1: cet + u1, 2: cet + u2, 'm': cet + um, 'N': cet + uN}
        cTs = cet + sp.Symbol('w') * u1 * uN
        D1c = cc['N'] * cTs + cTs * cc[1] - cc['N'] * cc[1]
        D2c = cc['m'] * cTs + cc['N'] * cc[1] + cTs * cc[2] - cc['m'] * cc[1] - cc['N'] * cc[2]
        T2s = -(nn + 1) / (2 * nn + 3) + D1c / 2 + D2c / (2 * (2 * nn + 1))
        q2 = (nn + 1) * (cet ** 2 / (2 * nn + 1) - 1 / (2 * nn + 3))
        dcs = sp.Symbol('w') * u1 * uN
        Is = (-nn / (2 * nn + 1) * u1 * uN - (u1 * um + uN * u2) / (2 * (2 * nn + 1))
              + dcs * (2 * (nn + 1) * cet / (2 * nn + 1) + (u1 + uN) / 2 + (um + u2) / (2 * (2 * nn + 1))))
        log.check(sp.simplify(T2s - q2 - Is) == 0, 'S3 parity %d: T_2 = q_2(c_n(eta)) + I_eta for every value of omega' % par)


# ===========================================================================
# E: series checks with a base beta
# ===========================================================================

def check_setting(n, word, eta, beta, tag):
    N = len(word)
    order = 2 * n + 2 * N + 4
    st = SettingB(n, word, eta, beta, order)
    o = order
    one = S(1, o)
    sgn = (-1) ** n
    C = L.C_const(n)
    e = 1 - tau1_0(n) * st.beta
    g20 = tau2_0(n) / e ** 2
    # E1 adjoint data
    ok = truncated_equal(st.J(matvec(st.PBd, st.j)), conj(st.piB), o)
    ok &= all(truncated_equal(st.gamd[s], conj(st.gam[s]), o) for s in (1, 2))
    for p_, q_ in ((1, 1), (1, 2), (2, 1), (2, 2)):
        u = st.QBj
        for _ in range(p_):
            u = st.inv_W(st.AB, st.PB, u)
        u = vadd(matvec(st.AB, u), vsc(u, st.nuB), -1)
        v = st.QBdj
        for _ in range(q_):
            v = st.inv_W(st.ABd, st.PBd, v)
        ok &= truncated_equal(st.ip(u, v), st.gam[p_ + q_ - 1] - st.nuB * st.gam[p_ + q_], o - 1)
    log.check(ok, 'E1 %s: adjoint data with base beta, conj pi_beta, conj tau_{s,beta}, pairing' % tag)
    # E2 jump coordinates, both cascades
    ok = True
    data = {}
    for side in ('right', 'left'):
        if side == 'right':
            base, Pi, r, nu, v, Lam = st.AB, st.PB, st.rB, st.nuB, st.x, st.lam
            letters, g = tuple(d - st.beta for d in st.word), st.gam
            jh = st.ip(st.j, st.psiB) / st.ip(st.rB, st.psiB)
        else:
            base, Pi, r, nu, v, Lam = st.ABd, st.PBd, st.psiB, conj(st.nuB), st.y, conj(st.lam)
            letters, g = tuple(d - st.beta for d in reversed(st.word)), {s: conj(st.gam[s]) for s in st.gam}
            jh = st.ip(st.j, st.rB) / st.ip(st.psiB, st.rB)
        q = vadd(st.j, matvec(Pi, st.j), -1)
        w = vadd(v, r, -1)
        ok &= all(c.valuation() >= o for c in matvec(Pi, w))
        vs, s = cascade(st, base, letters, v)
        BNw = w
        for _ in range(N):
            BNw = matvec(base, BNw)
        lhs = vadd(BNw, vsc(w, Lam), -1)
        rhs = [L.Series.zero(o)] * (n + 1)
        Bq = q
        for i in range(1, N + 1):
            rhs = vadd(rhs, vsc(Bq, s[i] * letters[i - 1]))
            Bq = matvec(base, Bq)
        ok &= all(truncated_equal(x1, x2, o) for x1, x2 in zip(lhs, rhs))
        nup = [one]
        for _ in range(N + 1):
            nup.append(nup[-1] * nu)
        ii = nup[N]
        for i in range(1, N + 1):
            ii = ii - jh * nup[i - 1] * s[i] * letters[i - 1]
        ok &= truncated_equal(ii, Lam, o)
        data[side] = dict(base=base, Pi=Pi, r=r, nu=nu, letters=letters, g=g, q=q, w=w, s=s, nup=nup)
    log.check(ok, 'E2 %s: jump coordinates (i), (ii) with base beta, both cascades' % tag)
    # E3 jumps to first order
    ok = True
    for side in ('right', 'left'):
        dd = data[side]
        letters, nu, g, s = dd['letters'], dd['nu'], dd['g'], dd['s']
        mu = [one * d / (one - g[1] * d) for d in letters]
        Jr = st.J(dd['r'])
        stl = {}
        for k in range(1, N + 1):
            stl[k] = divv(s[k], dd['nup'][N - k]) if N - k > 0 else s[k]
            pred = Jr * (one + nu * g20 * mu[(k - 2) % N]) / (one - g[1] * letters[k - 1])
            ok &= truncated_equal(stl[k], pred, n + 3)
        Binv = lambda u: st.inv_W(dd['base'], dd['Pi'], u)
        w2 = vadd(vsc(Binv(dd['q']), stl[N] * letters[N - 1]),
                  vsc(Binv(Binv(dd['q'])), nu * stl[N - 1] * letters[N - 2]))
        ok &= all(truncated_equal(a1, a2, n + 3) for a1, a2 in zip(dd['w'], w2))
        dd['st'] = stl
    log.check(ok, 'E3 %s: jumps to first order and the two-term correction with base beta, both sides' % tag)
    # E4 tau in jump coordinates
    wx, wy = data['right']['w'], data['left']['w']
    num = (st.ip(vadd(matvec(st.AB, wx), vsc(wx, st.nuB), -1), wy)
           - st.J(st.x) * conj(st.J(st.y)) * (st.eta - st.beta))
    xy = st.ip(st.x, st.y)
    ok = truncated_equal(st.tau, st.nuB + num / xy, o - 1)
    ok &= truncated_equal(xy, st.ip(st.rB, st.psiB) + st.ip(wx, wy), o)
    log.check(ok, 'E4 %s: tau = nu_beta + (<(A_beta - nu_beta) w_x, w_y> - (eta - beta) J(x) conj J(y))/<x, y>' % tag)
    # E5 the two eigenvectors
    gam = st.gam[1]
    dl = [d - st.beta for d in st.word]
    m = [one * d / (one - gam * d) for d in dl]
    mm_ = lambda k: m[(k - 1) % N]
    JrB, JpsiB = st.J(st.rB), st.J(st.psiB)
    ok = truncated_equal(st.J(st.x), JrB * (one + st.nuB * g20 * mm_(N - 1)) / (one - gam * dl[-1]), n + 3)
    ok &= truncated_equal(conj(st.J(st.y)), conj(JpsiB) * (one + st.nuB * g20 * mm_(2)) / (one - gam * dl[0]), n + 3)
    x1 = data['right']['st'][N] * dl[-1]
    x2 = st.nuB * data['right']['st'][N - 1] * dl[-2]
    y1 = data['left']['st'][N] * dl[0]
    y2 = conj(st.nuB) * data['left']['st'][N - 1] * dl[1 % N]
    ok &= truncated_equal(x1, JrB * mm_(N) * (one + st.nuB * g20 * mm_(N - 1)), n + 3)
    ok &= truncated_equal(x2, st.nuB * JrB * mm_(N - 1), n + 3)
    ok &= truncated_equal(conj(y1), conj(JpsiB) * mm_(1) * (one + st.nuB * g20 * mm_(2)), n + 3)
    ok &= truncated_equal(conj(y2), st.nuB * conj(JpsiB) * mm_(2), n + 3)
    log.check(ok, 'E5 %s: the two eigenvectors to first order with base beta' % tag)
    # E6 closed form
    dd1, ddN = dl[0], dl[-1]
    mT = (one * (st.eta - st.beta) - gam * (dd1 * ddN)) / ((one - gam * dd1) * (one - gam * ddN))
    D2 = mm_(N - 1) * mT + mm_(N) * mm_(1) + mT * mm_(2) - mm_(N - 1) * mm_(1) - mm_(N) * mm_(2)
    closed = st.nuB - st.piB * (mT + st.nuB * g20 * D2)
    v6 = (st.tau - closed).valuation()
    log.check(v6 >= 2 * n + 4, 'E6 %s: tau = nu_beta - pi_beta (m_T + nu_beta tau_{2,beta}(0) Delta_2[m]) + '
              'O(theta^%d) (valuation %d)' % (tag, 2 * n + 4, v6))
    # E7 constants of the base one order further
    ratio = shift(st.piB, 1) / shift(st.nuB, 1)
    trans = ser((1 - sgn * Z), o) / ser(((1 - st.beta) + sgn * st.beta * Z), o)
    ok = truncated_equal(gam, trans - ratio, o - 2)
    ok &= gam[0] == L.gq(R(tau1_0(n)) / e) and sp.simplify(coeff(gam, 1) - (-sp.I * sgn / e ** 2)) == 0
    ok &= sp.simplify(coeff(st.gam[2], 0) - g20) == 0
    lead = sp.Rational(2) * sgn * C / e ** 2
    ok &= all(st.piB.c[k] == ZERO for k in range(2 * n + 2))
    ok &= sp.simplify(coeff(st.piB, 2 * n + 2) - lead) == 0
    ok &= sp.simplify(coeff(st.piB, 2 * n + 3) - lead * sp.I * 2 * (n + 1) * c_n(n, st.beta) / (2 * n + 1)) == 0
    ok &= truncated_equal(st.nuR, -conj(st.nuB), o)
    re_nu = (st.nuB + conj(st.nuB)) * R(1, 2)
    ok &= all(re_nu.c[k] == ZERO for k in range(2 * n + 2)) and re_nu.c[2 * n + 3] == ZERO
    ok &= sp.simplify(coeff(re_nu, 2 * n + 2) - C * c_n(n, st.beta)) == 0
    dlt = 1 - 2 * st.beta
    mt = one * dlt / (one - gam * dlt)
    rel = st.nuB - st.piB * mt * (one + st.nuB * g20 * mt)
    ok &= (st.nuR - rel).valuation() >= 2 * n + 4
    log.check(ok, 'E7 %s: the constants of the base one order further (transmission, residue, symmetry, one letter)'
              % tag)


# ===========================================================================
# E8: the second proof's conclusion against the characteristic polynomial
# ===========================================================================

def interaction(n, word, eta):
    N = len(word)
    c = [c_n(n, d) for d in word]
    cc = lambda k: c[(k - 1) % N]
    ce = c_n(n, eta)
    u = lambda k: cc(k) - ce
    cT = T2.c_T(n, word, eta)
    dc = cT - ce
    I_eta = (-R(n, 2 * n + 1) * u(1) * u(N) - (u(1) * u(N - 1) + u(N) * u(2)) / (2 * (2 * n + 1))
             + dc * (R(2 * (n + 1), 2 * n + 1) * ce + (u(1) + u(N)) / 2 + (u(N - 1) + u(2)) / (2 * (2 * n + 1))))
    e = 1 - tau1_0(n) * R(eta)
    omega = (-1) ** n * tau1_0(n) * e / 2
    return dc, I_eta, omega * u(1) * u(N)


def check_interaction(n, word, eta, tag):
    order = 2 * n + 5
    tau = T2.tau_charpoly(n, word, eta, order)
    nu = L.physical_branch(L.charpoly_laurent((R(eta),), n), order)
    C = L.C_const(n)
    rel = shift(tau - nu, 1) / I_
    low = all(rel.c[k] == ZERO for k in range(2 * n + 1))
    f1 = sp.expand(coeff(rel, 2 * n + 1) / (-sp.I * C))     # exact Gaussian rationals, compared exactly
    f2 = sp.expand(coeff(rel, 2 * n + 2) / C)
    dc, I_eta, dc2 = interaction(n, word, eta)
    ok = low and sp.simplify(f1 - dc) == 0 and sp.simplify(f2 - I_eta) == 0 and sp.simplify(dc - dc2) == 0
    log.check(ok, 'E8 %s: (tau - nu_eta)/(i theta) = -i C_n (c_T - c_n(eta)) theta^(2n+1) + C_n I_eta theta^(2n+2), '
                  'c_T - c_n(eta) = %s = omega u_1 u_N, I_eta = %s' % (tag, L.sstr(dc), L.sstr(I_eta)))
    return tau, nu


def main():
    t0 = time.time()
    check_symbolic()
    L.CheckLog.info('symbolic checks done in %.1f s' % (time.time() - t0))
    settings = [((1, 1, 0), 0, 0), ((1, 1, 0), 0, R(1, 3)), ((1, 0, 1), R(1, 4), R(1, 4)),
                ((R(1, 3), R(3, 4)), R(1, 4), R(1, 4)), ((1, 0), R(2, 3), R(-1, 3)),
                ((R(3, 4), R(1, 4), 1), R(2, 7), R(2, 7)), ((1, R(1, 5), 0, R(3, 4)), 1, 1),
                ((R(-1, 4), R(5, 4), R(1, 3), 2), R(-1, 3), R(3, 5))]
    for n in (1, 2, 3, 4):
        for word, eta, beta in settings:
            if n % 2 == 1 and (any(R(d) == R(1, 2) for d in word) or R(beta) == R(1, 2)):
                continue
            tag = 'n=%d word=(%s) eta=%s beta=%s' % (n, ','.join(L.sstr(R(d)) for d in word), L.sstr(R(eta)),
                                                    L.sstr(R(beta)))
            check_setting(n, word, eta, beta, tag)
    L.CheckLog.info('lemma checks done in %.1f s' % (time.time() - t0))
    rng = random.Random(20261011)
    for n in (1, 2, 3, 4):
        for N in (2, 3, 4, 5, 6):
            for _ in range(2):
                word = tuple(T2.rand_trace(rng, n) for _ in range(N))
                eta = T2.rand_trace(rng, n)
                tag = 'n=%d N=%d word=(%s) eta=%s' % (n, N, ','.join(L.sstr(d) for d in word), L.sstr(eta))
                check_interaction(n, word, eta, tag)
        # the end letters equal to the transport trace: tau = nu_eta + O(theta^{2n+4})
        for word, eta in (((R(1, 4), 1, 0, R(1, 4)), R(1, 4)), ((0, R(3, 5), 0), 0), ((R(-1, 3), 2, R(-1, 3)), R(-1, 3))):
            order = 2 * n + 5
            tau = T2.tau_charpoly(n, word, eta, order)
            nu = L.physical_branch(L.charpoly_laurent((R(eta),), n), order)
            v = (tau - nu).valuation()
            log.check(v >= 2 * n + 4, 'E8 n=%d word=(%s) eta=%s: delta_1 = delta_N = eta gives tau = nu_eta + '
                      'O(theta^%d) (valuation %d)' % (n, ','.join(L.sstr(R(d)) for d in word), L.sstr(R(eta)),
                                                      2 * n + 4, v))
    L.CheckLog.info('total time %.1f s' % (time.time() - t0))
    log.finish()


if __name__ == '__main__':
    main()
