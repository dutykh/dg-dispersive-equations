# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# The asymptotics of the physical branch of the Airy LDG scheme with traces
# (alpha, beta, gamma) = (1, 1, 0) (independent check in Maple).
#
# Statement. With A_delta = M^(-1) B_delta(z) on the shifted Legendre basis and z = exp(I theta), the
# eigenvalue lambda(theta) of L = A_1 A_1 A_0 that vanishes at theta = 0 satisfies lambda = (I theta)^3 (1 + eps),
#   eps = I C_n theta^(2n+1) + (2n/((2n+1)(2n+3))) C_n theta^(2n+2)
#         - I ((n-1)/(2 (2n+1)^2)) C_n theta^(2n+3) + O(theta^(2n+4)),     C_n = (1/2) (n!/(2n+1)!)^2,
# for n = 1..8.
#
# Method. G(theta, lambda) = det(lambda I - L(z)) is computed exactly with z symbolic; each coefficient in
# lambda, a Laurent polynomial in z, is expanded in powers of theta after z = exp(I theta), with
# Gaussian-rational coefficients. G(0, 0) = 0 and G_lambda(0, 0) is a nonzero rational number, so lambda = 0
# is a simple root at theta = 0 and, by the implicit function theorem for formal power series, there is a
# unique power series lambda(theta) with lambda(0) = 0 and G(theta, lambda(theta)) = 0. It is computed twice:
# (i) by Newton's iteration in the power series truncated at theta^(2n+7), started at 0 (every step doubles
# the number of exact coefficients) and run until it is stationary; (ii) by undetermined coefficients,
# lambda = a_1 theta + a_2 theta^2 + ..., the coefficient of theta^k in G being a linear equation for a_k with
# leading coefficient G_lambda(0, 0). The two results must agree, the residual G(theta, lambda(theta)) must
# vanish to the working order, a_1 = a_2 = 0, a_3 = I^3, and eps = lambda/(I theta)^3 - 1 must have
# vanishing coefficients up to theta^(2n) and the three claimed coefficients at theta^(2n+1), theta^(2n+2),
# theta^(2n+3). The coefficients found are printed exactly, also as multiples of C_n.

interface(prettyprint = 0):
with(LinearAlgebra):

npass := 0:
ntot := 0:
Report := proc(ok, msg::string)
  global npass, ntot;
  ntot := ntot + 1;
  if ok = true then
    npass := npass + 1;
    printf("PASS %s\n", msg);
  else
    printf("FAIL %s\n", msg);
  end if;
  NULL;
end proc:

# Cell data on [0, 1]; Maple index i stands for l = i - 1.
CellData := proc(n::nonnegint)
  local phi, M, Dm, rv, lv, l;
  phi := [seq(expand(orthopoly[P](l, 2*xi - 1)), l = 0 .. n)];
  M := Matrix(n + 1, n + 1, (i, j) -> int(phi[i]*phi[j], xi = 0 .. 1));
  Dm := Matrix(n + 1, n + 1, (i, j) -> int(phi[i]*diff(phi[j], xi), xi = 0 .. 1));
  rv := Vector(n + 1, i -> eval(phi[i], xi = 1));
  lv := Vector(n + 1, i -> eval(phi[i], xi = 0));
  return phi, M, Dm, rv, lv;
end proc:

IsZeroM := proc(E)
  evalb(convert(map(normal, E), set) minus {0} = {});
end proc:

BasisOK := proc(nmax::posint)
  local n, phi, M, Dm, rv, lv, l, ok;
  ok := true;
  for n from 1 to nmax do
    phi, M, Dm, rv, lv := CellData(n);
    for l from 0 to n do
      ok := ok and evalb(degree(phi[l + 1], xi) = l) and evalb(rv[l + 1] = 1)
               and evalb(lv[l + 1] = (-1)^l);
    end do;
    ok := ok and IsZeroM(M - DiagonalMatrix([seq(1/(2*l + 1), l = 0 .. n)]));
  end do;
  ok;
end proc:

Bsym := proc(dl, z, Dm, rv, lv)
  -Transpose(Dm) + rv . ((1 - dl)*Transpose(rv) + dl*z*Transpose(lv))
                 - lv . ((1 - dl)/z*Transpose(rv) + dl*Transpose(lv));
end proc:

# Truncation of a polynomial in th after the power th^(T-1).
TruncTh := proc(p, T::posint)
  local e, k;
  e := expand(p);
  add(coeff(e, th, k)*th^k, k = 0 .. T - 1);
end proc:

# Expansion of a Laurent polynomial a(z) = sum_k a_k z^k after z = exp(I th), truncated at th^T:
# sum_k a_k sum_(r < T) (I k th)^r / r!. K must be at least the order of the pole of a at z = 0; the
# Laurent polynomial is rebuilt from the extracted coefficients as a check.
LaurentToTheta := proc(a, K::nonnegint, T::posint)
  local e, m, k, r, res, rec, ck;
  e := expand(z^K*a);
  if not type(e, polynom(anything, z)) then return FAIL end if;
  res := 0;
  rec := 0;
  for m from 0 to degree(e, z) do
    ck := coeff(e, z, m);
    k := m - K;
    rec := rec + ck*z^k;
    res := res + ck*add((I*k*th)^r/r!, r = 0 .. T - 1);
  end do;
  if normal(rec - a) <> 0 then return FAIL end if;
  TruncTh(res, T);
end proc:

# Coefficients g_0, ..., g_(n+1) of G(theta, lambda) = det(lambda I - L) = sum g_j lambda^j, each truncated
# at theta^T, for L = A_(word[1]) ... A_(word[N]); the entries of L have poles of order at most N at z = 0,
# so the coefficients of G have poles of order at most (n+1) N.
ThetaCoeffs := proc(word::list, n::posint, T::posint)
  local phi, M, Dm, rv, lv, Mi, L, j, P, dg, cf;
  phi, M, Dm, rv, lv := CellData(n);
  Mi := MatrixInverse(M);
  L := IdentityMatrix(n + 1);
  for j from 1 to nops(word) do
    L := L . (Mi . Bsym(word[j], z, Dm, rv, lv));
  end do;
  P := expand(CharacteristicPolynomial(L, lam));
  dg := degree(P, lam);
  cf := [seq(LaurentToTheta(coeff(P, lam, j), (n + 1)*nops(word), T), j = 0 .. dg)];
  if member(FAIL, cf) then return FAIL end if;
  cf;
end proc:

# Reciprocal of a power series g with g(0) different from 0, truncated at th^T (triangular recursion
# b_0 = 1/g_0, b_k = -(g_1 b_(k-1) + ... + g_k b_0)/g_0).
InvTh := proc(g, T::posint)
  local e, gc, b, k, j;
  e := expand(g);
  gc := [seq(coeff(e, th, k), k = 0 .. T - 1)];
  b := Array(0 .. T - 1);
  b[0] := 1/gc[1];
  for k from 1 to T - 1 do
    b[k] := -add(gc[j + 1]*b[k - j], j = 1 .. k)/gc[1];
  end do;
  add(b[k]*th^k, k = 0 .. T - 1);
end proc:

# Horner evaluation of sum cf[j+1] lambda^j at lambda = l, truncated at theta^T at every step.
HornerTh := proc(cf::list, l, T::posint)
  local acc, j;
  acc := cf[-1];
  for j from nops(cf) - 1 by -1 to 1 do
    acc := TruncTh(acc*l + cf[j], T);
  end do;
  acc;
end proc:

# (i) Newton's iteration in the truncated power series, started at lambda = 0.
NewtonRoot := proc(cf::list, T::posint)
  local cfl, l, old, g, gl, ginv, k, j;
  cfl := [seq(j*cf[j + 1], j = 1 .. nops(cf) - 1)];
  l := 0;
  for k from 1 to 60 do
    g := HornerTh(cf, l, T);
    gl := HornerTh(cfl, l, T);
    ginv := InvTh(gl, T);
    old := l;
    l := TruncTh(l - g*ginv, T);
    if expand(l - old) = 0 then return l end if;
  end do;
  FAIL;
end proc:

# (ii) Undetermined coefficients, one linear equation per order.
OrderByOrder := proc(cf::list, T::posint)
  local l, k, a, eqn, c1, c0;
  l := 0;
  for k from 1 to T - 1 do
    eqn := expand(coeff(HornerTh(cf, l + a*th^k, k + 1), th, k));
    if degree(eqn, a) > 1 then return FAIL end if;
    c1 := coeff(eqn, a, 1);
    c0 := coeff(eqn, a, 0);
    if c1 = 0 then return FAIL end if;
    l := l - (c0/c1)*th^k;
  end do;
  l;
end proc:

Report(BasisOK(8), "basis n=1..8: deg phi_l = l, M = diag(1/(2l+1)), rho_l = 1, ell_l = (-1)^l"):

for n from 1 to 8 do
  T := 2*n + 7:
  cf := ThetaCoeffs([1, 1, 0], n, T):
  if cf = FAIL then
    Report(false, sprintf("n=%d: the expansion in theta failed", n)):
    next:
  end if:
  g00 := eval(cf[1], th = 0):
  g10 := eval(cf[2], th = 0):
  lamN := NewtonRoot(cf, T):
  lamU := OrderByOrder(cf, T):
  if lamN = FAIL or lamU = FAIL then
    Report(false, sprintf("n=%d: the series root could not be computed", n)):
    next:
  end if:
  res := HornerTh(cf, lamN, T):
  a := [seq(coeff(lamN, th, k), k = 0 .. T - 1)]:
  eps := [seq(a[k + 4]/I^3 - `if`(k = 0, 1, 0), k = 0 .. 2*n + 3)]:
  Cn := (1/2)*(n!/(2*n + 1)!)^2:
  pred := [seq(0, k = 0 .. 2*n), I*Cn, 2*n/((2*n + 1)*(2*n + 3))*Cn, -I*(n - 1)/(2*(2*n + 1)^2)*Cn]:
  ok := evalb(g00 = 0) and type(g10, rational) and evalb(g10 <> 0) and evalb(res = 0)
        and evalb(expand(lamN - lamU) = 0)
        and evalb(convert(a[1 .. 3], set) = {0})
        and evalb(convert(map(expand, eps - pred), set) = {0}):
  Report(ok, sprintf("n=%d: lambda = (I*theta)^3*(1 + eps), eps = (%a)*theta^%d + (%a)*theta^%d + (%a)*theta^%d + O(theta^%d), i.e. C_n*(%a, %a, %a), C_n = %a; claimed C_n*(%a, %a, %a); eps_0..eps_%d = 0: %a; G_lambda(0,0) = %a; residual 0 to order theta^%d: %a; Newton and undetermined coefficients agree: %a",
      n, eps[2*n + 2], 2*n + 1, eps[2*n + 3], 2*n + 2, eps[2*n + 4], 2*n + 3, 2*n + 4,
      eps[2*n + 2]/Cn, eps[2*n + 3]/Cn, eps[2*n + 4]/Cn, Cn,
      I, 2*n/((2*n + 1)*(2*n + 3)), -I*(n - 1)/(2*(2*n + 1)^2),
      2*n, evalb(convert(eps[1 .. 2*n + 1], set) = {0}), g10, T - 1, evalb(res = 0),
      evalb(expand(lamN - lamU) = 0))):
end do:

printf("%d/%d checks passed\n", npass, ntot):
