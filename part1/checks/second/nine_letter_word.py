#!/usr/bin/env python3
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
"""Exact facts about corner words: the unstable word of length nine with one net trace, and the count that
follows it in the article.

Question.
  (1) For n = 1 and the word 110100010, L(pi) = A_{d1} ... A_{d9} at z = -1, A_d = M^{-1} B_d: is it the integer
      matrix [[58880, 29696], [-371712, -99840]] stated in the article, with trace -40960, determinant
      5159780352 and discriminant -18961399808?
  (2) Among the 126 words of length nine with four letters 1 and five letters 0, how many have an
      anti-palindromic rotation (letters at positions i and 10 - i differ for i != 5)?  Which rotation classes
      remain, and is 110100010 among them?
  (3) For N = 5 and N = 7, which unbalanced corner words pass both necessary conditions for stability of the article,
      (-1)^m S_1 >= 0 with S_1 = #0 - #1 and prod(1 - 2 d_k) = (-1)^{#1} >= 0?
The symbol is built here from scratch in exact rational arithmetic (SymPy): shifted Legendre basis on [0, 1],
M_lr = int phi_l phi_r, D_lr = int phi_l phi_r', rho = phi(1), ell = phi(0),
B_d(z) = -D^T + rho((1-d) rho^T + d z ell^T) - ell((1-d) z^{-1} rho^T + d ell^T).
Outcome: (1) L(pi) = [[58880, 29696], [-371712, -99840]], trace -40960, det 5159780352, discriminant
-18961399808, eigenvalues -20480 +- 6656 sqrt(107) i, as stated. (2) 99 words have an anti-palindromic rotation
(16 anti-palindromic words, 11 rotation classes); the other 27 form the classes 000011011, 000101101 (which
contains 110100010) and 001010011, each closed under reversal. (3) Only 00000 (N = 5) and the rotations of
0111111 (N = 7) pass both necessary conditions among the unbalanced words.
"""
import itertools

import sympy as sp

xi = sp.Symbol('xi')


def cell(n):
    phi = [sp.expand(sp.legendre(l, 2 * xi - 1)) for l in range(n + 1)]
    M = sp.Matrix(n + 1, n + 1, lambda l, r: sp.integrate(phi[l] * phi[r], (xi, 0, 1)))
    D = sp.Matrix(n + 1, n + 1, lambda l, r: sp.integrate(phi[l] * sp.diff(phi[r], xi), (xi, 0, 1)))
    rho = sp.Matrix([phi[l].subs(xi, 1) for l in range(n + 1)])
    ell = sp.Matrix([phi[l].subs(xi, 0) for l in range(n + 1)])
    return M, D, rho, ell


def A(n, d, z, cache={}):
    key = (n, d, z)
    if key not in cache:
        M, D, rho, ell = cell(n)
        d = sp.Rational(d)
        B = -D.T + rho * ((1 - d) * rho.T + d * z * ell.T) - ell * ((1 - d) / z * rho.T + d * ell.T)
        cache[key] = M.inv() * B
    return cache[key]


def L(n, word, z):
    P = sp.eye(n + 1)
    for d in word:
        P = P * A(n, d, z)
    return P


def main():
    print('(1) n = 1, word 110100010, theta = pi')
    w = [int(c) for c in '110100010']
    P = L(1, w, -1)
    print('    L(pi) =', P.tolist())
    tr, det = P.trace(), P.det()
    print('    trace', tr, ' det', det, ' discriminant', tr**2 - 4 * det)
    lam = sp.Matrix(P).eigenvals()
    print('    eigenvalues', [sp.nsimplify(e) for e in lam], ' real parts', [sp.re(e) for e in lam])
    assert P == sp.Matrix([[58880, 29696], [-371712, -99840]])
    # the other degrees, for reference
    for n in (2, 3):
        Pn = L(n, w, -1)
        ev = [complex(sp.N(e, 30)) for e in Pn.eigenvals()]
        print(f'    n = {n}: eigenvalues of L(pi) (numerical):', ['%.6g%+.6gi' % (e.real, e.imag) for e in ev])

    print('(2) words of length nine with four 1 and five 0')
    words = [tuple(int(c) for c in s) for s in
             (''.join('1' if i in S else '0' for i in range(9)) for S in itertools.combinations(range(9), 4))]
    assert len(words) == 126

    def antipal(u):
        return all(u[i] != u[8 - i] for i in range(9) if i != 4)

    def rotations(u):
        return [u[k:] + u[:k] for k in range(len(u))]

    good = [u for u in words if any(antipal(v) for v in rotations(u))]
    print('    words with an anti-palindromic rotation:', len(good), '; anti-palindromic words:',
          sum(antipal(u) for u in words))
    rest = [u for u in words if u not in good]
    classes = []
    for u in rest:
        c = min(rotations(u))
        if c not in classes:
            classes.append(c)
    print('    remaining words:', len(rest), ' rotation classes (minimal representative):',
          [''.join(map(str, c)) for c in classes])
    rev = {c: min(rotations(tuple(reversed(c)))) for c in classes}
    print('    reversal acts on these classes as', {''.join(map(str, a)): ''.join(map(str, b)) for a, b in rev.items()})
    target = tuple(int(c) for c in '110100010')
    print('    110100010 has an anti-palindromic rotation:', any(antipal(v) for v in rotations(target)),
          '; its class:', ''.join(map(str, min(rotations(target)))))

    print('(3) unbalanced corner words that pass both necessary conditions')
    for N in (5, 7):
        m = (N - 1) // 2
        passing = []
        for u in itertools.product((0, 1), repeat=N):
            n0, n1 = u.count(0), u.count(1)
            balanced = (n0 == m + 1) if m % 2 == 0 else (n1 == m + 1)
            if balanced:
                continue
            S1 = n0 - n1
            if (-1) ** m * S1 >= 0 and (-1) ** n1 >= 0:
                passing.append(''.join(map(str, u)))
        print(f'    N = {N}: {len(passing)} words:', passing)


if __name__ == '__main__':
    main()
