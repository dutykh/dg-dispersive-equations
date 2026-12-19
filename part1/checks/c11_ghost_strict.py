#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Check of the ghost Airy wave of the central scheme, and of the strict dissipation of the
traces (alpha, alpha, 1 - alpha), alpha > 1/2.

Mathematics.
  (a)  Let theta0 = pi for even n and theta0 = 0 for odd n, and A = A_{1/2}(theta).  The kernel of A(theta0) is
       the line of phi_n (even n) or the plane of 1 and phi_n (odd n); the compression of A'(theta0) to that
       kernel has the eigenvalue -i(2n+1) on phi_n (and i on the constant for odd n); consequently the branch
       of L = A^3 through phi_n has Omega_s(theta0 + s) = (2n+1)^3 s^3 + O(s^5), Omega_s = -i lambda_s.
  (b)  For L = A_alpha A_alpha A_{1-alpha}, alpha > 1/2, every eigenvalue has a positive real part except the
       simple eigenvalue 0 at theta = 0; and on a Bloch eigenmode Re(lambda) = (beta - 1/2)|J(A_gamma u)|^2
       (u of unit norm) for every word with alpha + gamma = 1.

Method.  (a): exact SymPy computation of the kernel and of the compression for n = 1..6, then the branch
evaluated in 60-digit arithmetic (mpmath) at s = +-10^-2, +-10^-3, which must give Omega_s/s^3 -> (2n+1)^3 with
an error O(s^2) and an odd branch.  (b): 50-digit eigenvalues for n = 1..4, alpha in {0.55, 0.75, 1, 2}, on 61
phases in [0.05, pi] and at theta = 0 (a numerical illustration of a proved statement), and the damping identity
on every eigenmode for three words of the energy family.
"""
import mpmath as mp
import sympy as sp

import ldg_symbol as L

log = L.CheckLog()
mp.mp.dps = 60
TH = sp.symbols('theta', real=True)


def symbol_theta(n, delta):
    """A_delta(theta) in the Legendre basis, as a SymPy matrix in theta."""
    return sp.Matrix(L.bloch_A(n, delta, sp.exp(sp.I * TH)))


def to_mp(M, theta):
    f = sp.lambdify(TH, M, modules='mpmath')
    return mp.matrix(f(mp.mpf(theta)))


# ---------------------------------------------------------------------------------------------- (a): ghost wave
for n in range(1, 7):
    A = symbol_theta(n, sp.Rational(1, 2))
    th0 = sp.pi if n % 2 == 0 else 0
    A0 = sp.simplify(A.subs(TH, th0))
    dA = sp.simplify(sp.diff(A, TH).subs(TH, th0))
    Mass = sp.diag(*[sp.Rational(1, 2 * l + 1) for l in range(n + 1)])
    en = sp.zeros(n + 1, 1)
    en[n] = 1
    e0 = sp.zeros(n + 1, 1)
    e0[0] = 1
    ker = A0.nullspace()
    ok_ker = (A0 * en == sp.zeros(n + 1, 1)) and len(ker) == (1 if n % 2 == 0 else 2)
    if n % 2 == 1:
        ok_ker = ok_ker and A0 * e0 == sp.zeros(n + 1, 1)
    log.check(ok_ker, 'ghost n=%d: kernel of A_1/2(theta0) is spanned by phi_n%s' % (n, '' if n % 2 == 0 else ' and 1'))
    ip = lambda u, v: (v.H * Mass * u)[0]
    slope_s = sp.simplify(ip(dA * en, en) / ip(en, en))
    ok = sp.simplify(slope_s + sp.I * (2 * n + 1)) == 0
    if n % 2 == 1:
        ok = ok and sp.simplify(ip(dA * e0, e0) - sp.I) == 0 and sp.simplify(ip(dA * e0, en)) == 0 \
            and sp.simplify(ip(dA * en, e0)) == 0
    log.check(ok, 'ghost n=%d: compression of A\'(theta0): slope -i(2n+1)%s' % (n, '' if n % 2 == 0 else ', i on the constant, no cross term'))
    Lsym = A ** 3
    vals = {}
    for s in (mp.mpf('1e-2'), mp.mpf('-1e-2'), mp.mpf('1e-3'), mp.mpf('-1e-3')):
        th = (mp.pi if n % 2 == 0 else 0) + s
        ev = mp.eig(to_mp(Lsym, th))[0]
        target = mp.mpc(0, 1) * (2 * n + 1) ** 3 * s ** 3
        lam = min(ev, key=lambda x: abs(x - target))
        vals[s] = -mp.mpc(0, 1) * lam                     # Omega_s
    rel2 = [abs(vals[s] / s ** 3 - (2 * n + 1) ** 3) / s ** 2 for s in vals]
    odd = abs(vals[mp.mpf('1e-3')] + vals[mp.mpf('-1e-3')]) / abs(vals[mp.mpf('1e-3')])
    log.check(odd < mp.mpf('1e-20') and abs(rel2[0] / rel2[2] - 1) < 5e-2,
              'ghost n=%d: Omega_s(theta0+s) = (2n+1)^3 s^3 + O(s^5), odd in s (coefficient of s^5 %.4g)'
              % (n, float(rel2[2])))

# ------------------------------------------------------------------------------------- (b): strict dissipation
for n in range(1, 5):
    for alpha in (mp.mpf('0.55'), mp.mpf('0.75'), mp.mpf(1), mp.mpf(2)):
        a = sp.Rational(str(alpha)) if alpha != 1 and alpha != 2 else sp.Integer(int(alpha))
        Aa, Ab = symbol_theta(n, a), symbol_theta(n, 1 - a)
        Lsym = Aa * Aa * Ab
        worst = mp.inf
        for k in range(61):
            th = mp.mpf('0.05') + (mp.pi - mp.mpf('0.05')) * k / 60
            ev = mp.eig(to_mp(Lsym, th))[0]
            worst = min(worst, min(mp.re(x) / abs(x) for x in ev))
        ev0 = mp.eig(to_mp(Lsym, 0))[0]
        ev0 = sorted(ev0, key=lambda x: abs(x))
        ok0 = abs(ev0[0]) < mp.mpf('1e-40') and all(mp.re(x) > 0 for x in ev0[1:])
        log.check(worst > 0 and ok0, 'strict n=%d alpha=%s: min Re(lambda)/|lambda| over 61 phases = %.3g > 0, '
                  'theta=0: simple zero, others damped' % (n, mp.nstr(alpha, 3), float(worst)))

for word in ((1, 1, 0), (sp.Rational(3, 4), sp.Rational(3, 4), sp.Rational(1, 4)), (0, sp.Rational(1, 2), 1)):
    n = 2
    al, be, ga = [sp.nsimplify(w) for w in word]
    Aa, Ab, Ag = symbol_theta(n, al), symbol_theta(n, be), symbol_theta(n, ga)
    th = mp.mpf('0.7')
    Lm = to_mp(Aa * Ab * Ag, th)
    Agm = to_mp(Ag, th)
    ev, V = mp.eig(Lm)
    Mass = mp.diag([mp.mpf(1) / (2 * l + 1) for l in range(n + 1)])
    z = mp.exp(mp.mpc(0, 1) * th)
    worst = 0
    for i in range(n + 1):
        u = V[:, i]
        nrm2 = mp.re((u.H * Mass * u)[0])
        q = Agm * u
        jq = sum(q[l] for l in range(n + 1)) - z * sum((-1) ** l * q[l] for l in range(n + 1))
        worst = max(worst, abs(mp.re(ev[i]) * nrm2 - (mp.mpf(be) - mp.mpf(1) / 2) * abs(jq) ** 2))
    log.check(worst < mp.mpf('1e-40'), 'strict: damping identity Re(lambda)||u||^2 = (beta-1/2)|J(q)|^2 for %s, n=2' % (word,))

log.finish()
