# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# The second-order transport law (independent check in Maple, through determinants only).
#
# Statement.  For L = A_(d_1) ... A_(d_N) (no central trace for odd n) and a transport trace eta, the transport factor
# tau = d/da of the physical eigenvalue of L + a A_eta at a = 0 satisfies
#   tau = nu_0 - pi_0 (m_T + nu_0 gamma_2(0) Delta_2[m]) + O(theta^(2n+4)),                          (closed form)
#   tau/(I theta) = 1 - I C_n c_T theta^(2n+1) + C_n T_2 theta^(2n+2) + O(theta^(2n+3)),                  (law)
#   T_2 = -(n+1)/(2n+3) + Delta_1[c]/2 + Delta_2[c]/(2(2n+1)),
# with m_k = d_k/(1 - gamma d_k), m_T = (eta - gamma d_1 d_N)/((1 - gamma d_1)(1 - gamma d_N)), gamma = gamma(theta),
# gamma_2(0) = -(-1)^n/(2n+1); and the second derivative of that eigenvalue satisfies, for N = 2,
#   lambda''(0)/2 = C_n (c_T - c_1)(c_T - c_2)/(2(2n+1)) theta^(2n+2) + O(theta^(2n+3)).
# The constants come from determinants: J(A_0^(-1) j) = 1 - (-1)^n z (checked symbolically), hence
# gamma(theta) = 1 - (-1)^n z - pi_0/nu_0; and pi_0 is the residue at nu_0 of J((lambda - A_0)^(-1) j) = F_1/F_0 - 1,
# F_delta(lambda) = det(lambda - A_delta(z)), that is pi_0 = F_1(nu_0)/F_0'(nu_0); it must equal
# 2(-1)^n C_n theta^(2n+2) (1 + 2 I (n+1) theta/(2n+1) + O(theta^2)).
#
# Method.  Shifted Legendre basis, A_delta = M^(-1) B_delta(z); characteristic polynomials with z symbolic; z = exp(I th)
# as a truncated Taylor polynomial; roots by Newton's iteration on truncated polynomials in th (every product is
# truncated at a fixed absolute order); derivatives of the eigenvalue by implicit differentiation of
# det(lambda - L - a A_eta).  No eigenvector is used.  Cases: n = 1..3, words of lengths 2..4 with traces inside and
# outside [0, 1].

interface(prettyprint = 0):
with(LinearAlgebra):

npass := 0:
ntot := 0:
Report := proc(ok, msg::string)
  global npass, ntot;
  ntot := ntot + 1;
  if ok = true then npass := npass + 1; printf("PASS %s\n", msg);
  else printf("FAIL %s\n", msg); end if;
  NULL;
end proc:

CellData := proc(n::nonnegint)
  local phi, M, Dm, rv, lv, l;
  phi := [seq(expand(orthopoly[P](l, 2*xi - 1)), l = 0 .. n)];
  M := Matrix(n + 1, n + 1, (i, j) -> int(phi[i]*phi[j], xi = 0 .. 1));
  Dm := Matrix(n + 1, n + 1, (i, j) -> int(phi[i]*diff(phi[j], xi), xi = 0 .. 1));
  rv := Vector(n + 1, i -> eval(phi[i], xi = 1));
  lv := Vector(n + 1, i -> eval(phi[i], xi = 0));
  return [M, Dm, rv, lv];
end proc:

Asym := proc(d, z, cd)
  local M, Dm, rv, lv, B;
  M, Dm, rv, lv := op(cd);
  B := -Transpose(Dm) + rv . ((1 - d)*Transpose(rv) + d*z*Transpose(lv))
       - lv . ((1 - d)/z*Transpose(rv) + d*Transpose(lv));
  map(simplify, MatrixInverse(M) . B);
end proc:

# truncated polynomial arithmetic in th, absolute order K (terms th^0 .. th^(K-1))
Tr := (p, K) -> add(coeff(expand(p), th, k)*th^k, k = 0 .. K - 1):
Ez := (m, K) -> add((I*m*th)^k/k!, k = 0 .. K - 1):                       # exp(I m th)
OfZ := proc(e, K)   # a Laurent polynomial in z, at z = exp(I th)
  local f, k, lo, hi, res;
  f := expand(e);
  if f = 0 then return 0 end if;
  lo := ldegree(f, z); hi := degree(f, z);
  res := add(coeff(f, z, k)*Ez(k, K), k = lo .. hi);
  Tr(res, K);
end proc:
Inv := proc(q, K)   # 1/q for q(0) <> 0, by Newton's iteration
  local x, k;
  x := 1/coeff(q, th, 0);
  for k from 1 to ceil(log[2](K)) + 1 do x := Tr(x*(2 - Tr(q*x, K)), K) end do;
  x;
end proc:
Div := (p, q, K) -> Tr(p*Inv(q, K), K):
DivTh := proc(p, q, K, v)   # p/q when q has valuation v and p is divisible by th^v; exact to order K - v
  Div(expand(Tr(p, K)/th^v), expand(Tr(q, K)/th^v), K);
end proc:
PolyAt := proc(cl, x, K)    # sum_k cl[k] x^k with truncated arithmetic; cl a list of series, cl[1] the constant
  local s, k;
  s := 0;
  for k from nops(cl) to 1 by -1 do s := Tr(s*x + cl[k], K) end do;
  s;
end proc:
Root0 := proc(cl, K)        # the root x(th) with x(0) = 0 of sum cl[k] x^(k-1), by Newton
  local x, k, f, df, dcl;
  dcl := [seq((k - 1)*cl[k], k = 2 .. nops(cl))];
  x := 0;
  for k from 1 to K + 2 do
    f := PolyAt(cl, x, K); df := PolyAt(dcl, x, K);
    x := Tr(x - Div(f, df, K), K);
  end do;
  x;
end proc:
SerCoeffs := proc(P, var, K)   # coefficients in var of a polynomial in var with Laurent coefficients in z
  local d, k;
  d := degree(P, var);
  [seq(OfZ(coeff(P, var, k), K), k = 0 .. d)];
end proc:

cfun := (d, n) -> `if`(type(n, even), 1 - 2*d, 1/(1 - 2*d)):
cTf := (w, eta, n) -> `if`(type(n, even), 1 - 2*eta,
        (1 - 2*w[1] - 2*w[-1] + 2*eta)/((1 - 2*w[1])*(1 - 2*w[-1]))):

# ---------------------------------------------------------------- the transmission identity, symbolic z
for n from 1 to 5 do
  cd := CellData(n):
  A0 := Asym(0, z, cd):
  jv := Vector(n + 1, i -> (2*(i - 1) + 1)*(1 - (-1)^(i - 1)/z)):
  u := LinearSolve(A0, jv):
  Jv := simplify(add(u[i]*(1 - z*(-1)^(i - 1)), i = 1 .. n + 1)):
  Report(evalb(simplify(Jv - (1 - (-1)^n*z)) = 0), sprintf("n=%d: J(A_0(z)^(-1) j) = 1 - (-1)^n z", n)):
end do:

# ---------------------------------------------------------------- the constants and the closed form
cases := [[1, [1, 1, 0], 0], [1, [1, 0, 1], 1/4], [1, [1/3, 3/4], 1/4], [1, [3/4, 1/4, 1], 2/7],
          [1, [1, 1/5, 0, 3/4], 1], [2, [1, 1, 0], 0], [2, [1/3, 3/4], 1/4], [2, [-1/2, 7/5], 2],
          [2, [3/4, 1/4, 1], 2/7], [2, [1, 1/5, 0, 3/4], 1], [3, [1, 1, 0], 0], [3, [1/3, 3/4], 1/4],
          [3, [3/4, 1/4, 1], 2/7]]:
for cs in cases do
  n, w, eta := op(cs):
  N := nops(w):
  K := 2*n + 6:
  cd := CellData(n):
  Cn := (1/2)*(n!/(2*n + 1)!)^2:
  # nu_0 and pi_0 from F_0 and F_1
  F0 := expand(Determinant(lam*IdentityMatrix(n + 1) - Asym(0, z, cd))):
  F1 := expand(Determinant(lam*IdentityMatrix(n + 1) - Asym(1, z, cd))):
  c0 := SerCoeffs(F0, lam, K): c1 := SerCoeffs(F1, lam, K):
  nu0 := Root0(c0, K):
  dc0 := [seq((k - 1)*c0[k], k = 2 .. nops(c0))]:
  pi0 := Div(PolyAt(c1, nu0, K), PolyAt(dc0, nu0, K), K):
  pipred := 2*(-1)^n*Cn*th^(2*n + 2)*(1 + 2*I*(n + 1)*th/(2*n + 1)):
  Report(evalb(Tr(expand(pi0 - pipred), 2*n + 4) = 0),
         sprintf("n=%d word %a eta=%a: pi_0 = F_1(nu_0)/F_0'(nu_0) = 2(-1)^n C_n th^(2n+2) (1 + 2I(n+1) th/(2n+1) + ...)",
                 n, w, eta)):
  gam := Tr(1 - (-1)^n*Ez(1, K) - DivTh(pi0, nu0, K, 1), K - 1):
  # tau from det(lambda - L - a A_eta)
  Lz := IdentityMatrix(n + 1):
  for k from 1 to N do Lz := Lz . Asym(w[k], z, cd) end do:
  Pz := expand(Determinant(lam*IdentityMatrix(n + 1) - Lz - a*Asym(eta, z, cd))):
  P0 := SerCoeffs(eval(Pz, a = 0), lam, K + N):
  lam0 := Root0(P0, K + N):
  Pl := PolyAt(SerCoeffs(eval(diff(Pz, lam), a = 0), lam, K + N), lam0, K + N):
  Pa := PolyAt(SerCoeffs(eval(diff(Pz, a), a = 0), lam, K + N), lam0, K + N):
  tau := Tr(-Div(Pa, Pl, K + N), K):
  # the closed form
  g20 := -(-1)^n/(2*n + 1):
  m := [seq(Div(w[k], 1 - gam*w[k], K - 1), k = 1 .. N)]:
  mm := k -> m[((k - 1) mod N) + 1]:
  mT := Div(eta - gam*w[1]*w[N], Tr((1 - gam*w[1])*(1 - gam*w[N]), K - 1), K - 1):
  D2 := Tr(mm(N - 1)*mT + mm(N)*mm(1) + mT*mm(2) - mm(N - 1)*mm(1) - mm(N)*mm(2), K - 1):
  closed := Tr(nu0 - pi0*(mT + nu0*g20*D2), K - 1):
  Report(evalb(Tr(expand(tau - closed), 2*n + 4) = 0),
         sprintf("n=%d word %a eta=%a: tau = nu_0 - pi_0 (m_T + nu_0 gamma_2(0) Delta_2[m]) + O(th^(2n+4))", n, w, eta)):
  # the law
  rel := expand(Tr(tau, K)/(I*th)):
  c := [seq(cfun(w[k], n), k = 1 .. N)]:
  cc := k -> c[((k - 1) mod N) + 1]:
  cT := cTf(w, eta, n):
  D1c := cc(N)*cT + cT*cc(1) - cc(N)*cc(1):
  D2c := cc(N - 1)*cT + cc(N)*cc(1) + cT*cc(2) - cc(N - 1)*cc(1) - cc(N)*cc(2):
  T2 := -(n + 1)/(2*n + 3) + D1c/2 + D2c/(2*(2*n + 1)):
  e1 := simplify(coeff(rel, th, 2*n + 1)/(-I*Cn)): e2 := simplify(coeff(rel, th, 2*n + 2)/Cn):
  low := evalb({seq(coeff(rel, th, k), k = 1 .. 2*n)} = {0}) and evalb(coeff(rel, th, 0) = 1):
  Report(low and evalb(simplify(e1 - cT) = 0) and evalb(simplify(e2 - T2) = 0),
         sprintf("n=%d word %a eta=%a: c_T = %a, T_2 = %a (found %a, %a)", n, w, eta, cT, T2, e1, e2)):
  # the second derivative of the eigenvalue, for N = 2
  if N = 2 then
    Pll := PolyAt(SerCoeffs(eval(diff(Pz, lam, lam), a = 0), lam, K + N), lam0, K + N):
    Pla := PolyAt(SerCoeffs(eval(diff(Pz, lam, a), a = 0), lam, K + N), lam0, K + N):
    Paa := PolyAt(SerCoeffs(eval(diff(Pz, a, a), a = 0), lam, K + N), lam0, K + N):
    t1 := Tr(-Div(Pa, Pl, K + N), K + N):
    l2 := Tr(-Div(Tr(Paa + 2*Pla*t1 + Pll*t1^2, K + N), Pl, K + N)/2, K + N):
    pred := Cn*(cT - c[1])*(cT - c[2])/(2*(2*n + 1)):
    Report(evalb({seq(coeff(l2, th, k), k = 0 .. 2*n + 1)} = {0}) and evalb(simplify(coeff(l2, th, 2*n + 2) - pred) = 0),
           sprintf("n=%d word %a eta=%a: lambda''(0)/2 = C_n (c_T - c_1)(c_T - c_2)/(2(2n+1)) th^(2n+2) + ..., coefficient %a",
                   n, w, eta, pred)):
  end if:
end do:

printf("%d/%d checks passed\n", npass, ntot):
