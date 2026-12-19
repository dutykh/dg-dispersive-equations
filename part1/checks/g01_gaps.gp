\\ Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
\\
\\ The gap in the damping rates of the Yan-Shu scheme (1,1,0) for the Airy equation, for n = 4, 5, 6.
\\ Exact check in PARI/GP; the same assertion is decided a second time, in SymPy, by checks/second/resultants.py.
\\
\\ Setting (cell size h = 1, Legendre basis phi_l(t) = P_l(2t-1) on [0,1]): the Bloch symbol of one DG
\\ derivative with trace parameter d is A_d(z) = M^{-1} B_d(z), with
\\   B_d(z) = -D~ + rho ((1-d) rho~ + d z ell~) - ell ((1-d) z^{-1} rho~ + d ell~),
\\ M the mass matrix, D_{lr} = int phi_l phi_r', rho_l = phi_l(1), ell_l = phi_l(0). The Airy symbol of the
\\ word (1,1,0) is L(z) = A_1 A_1 A_0, and the damping rate of an eigenvalue y of L(z) is Re y.
\\
\\ Claim checked: for (n, h) = (4, 8000), (5, 20000), (6, 50000), no eigenvalue of L(z) has real part h for any z
\\ on the unit circle, while L((-1)^n) has real eigenvalues on both sides of h; by continuity of the eigenvalues,
\\ the number of eigenvalues with real part below h is then the same at every phase.
\\
\\ Method: if y is an eigenvalue of L(z), |z| = 1 and Re y = h, then conj(y) = 2h - y is an eigenvalue of
\\ conj(L(z)) = L(1/z), since L has real coefficients. So y is a common root of P(y, z) and P(2h - y, 1/z),
\\ where P(y, z) is the numerator of det(y - L(z)), and the resultant R(z) in y vanishes at z. With
\\ z = (1 + iX)/(1 - iX), the unit circle without z = -1 is the real X line; R has no root on the circle when
\\ the transformed polynomial (real coefficients up to a constant) has no real root and R(-1) != 0.
\\ Run: gp -q g01_gaps.gp

cellint(p) = my(q = intformal(p, t)); subst(q, t, 1) - subst(q, t, 0);
phi(l) = subst(pollegendre(l, s), s, 2*t - 1);

symbol(n, d) = {
  my(M, D, rho, ell, B);
  M = matrix(n+1, n+1, i, j, cellint(phi(i-1) * phi(j-1)));
  D = matrix(n+1, n+1, i, j, cellint(phi(i-1) * deriv(phi(j-1), t)));
  rho = vector(n+1, l, 1)~;
  ell = vector(n+1, l, (-1)^(l-1))~;
  B = -D~ + rho * ((1-d) * rho~ + d * z * ell~) - ell * ((1-d) / z * rho~ + d * ell~);
  M^(-1) * B;
}

check(n, h) = {
  my(L, P, Q, R, k, dg, T, Tr, ok, ev, below, above);
  L = symbol(n, 1) * symbol(n, 1) * symbol(n, 0);
  P = numerator(matdet(y * matid(n+1) - L));
  Q = numerator(subst(subst(P, y, 2*h - y), z, 1/z));
  R = polresultant(P, Q, y);
  if (R == 0, error("resultant vanishes identically"));
  R = R / z^valuation(R, z);
  dg = poldegree(R, z);
  T = sum(j = 0, dg, polcoef(R, j, z) * (1 + I*X)^j * (1 - I*X)^(dg - j));
  Tr = T / pollead(T, X);
  if (Tr != real(Tr), error("transformed polynomial not real"));
  ok = (polsturm(real(Tr)) == 0) && (subst(R, z, -1) != 0);
  ev = polrootsreal(charpoly(subst(L, z, (-1)^n)));
  below = #select(e -> e < h, ev); above = #select(e -> e > h, ev);
  printf("n = %d, rate %d: resultant of degree %d in z, %d real roots on the circle, R(-1) %s 0; ", \
         n, h, dg, polsturm(real(Tr)), if (subst(R, z, -1) != 0, "!=", "="));
  printf("eigenvalues of L((-1)^n) below and above: %d and %d (%.6g, %.6g)\n", below, above, \
         vecmax(select(e -> e < h, ev)), vecmin(select(e -> e > h, ev)));
  ok && below > 0 && above > 0;
}

res = [check(4, 8000), check(5, 20000), check(6, 50000)];
printf("%d/3 checks passed\n", vecsum(res));
quit;
