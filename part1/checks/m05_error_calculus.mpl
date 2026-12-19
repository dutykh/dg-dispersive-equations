# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# The error calculus for products of DG derivatives (Theorem A of the article), first two terms
# (independent check in Maple).
#
# Statement. For rational traces delta_1, ..., delta_N different from 1/2, A_delta = M^(-1) B_delta(z) on the
# shifted Legendre basis and z = exp(I theta), the eigenvalue lambda(theta) of L = A_(delta_1) ... A_(delta_N)
# that vanishes at theta = 0 satisfies lambda/(I theta)^N = 1 + eps with
#   eps = -I C_n S1 theta^(2n+1) + C_n S2 theta^(2n+2) + O(theta^(2n+3)),   C_n = (1/2) (n!/(2n+1)!)^2,
#   c_j = c_n(delta_j),  c_n(delta) = 1 - 2 delta (n even),  1/(1 - 2 delta) (n odd),
#   S1 = sum_j c_j,  S2 = -N (n+1)/(2n+3) + (1/2) sum_j c_j^2 + (1/(2(2n+1))) sum_j c_j c_(j+1),
# the last sum running over j = 1..N with c_(N+1) = c_1 (the single pair (c_1, c_1) for N = 1, both pairs
# (c_1, c_2) and (c_2, c_1) for N = 2).
#
# Method. As in the check of the asymptotics of the physical branch (m04): exact characteristic polynomial G(theta, lambda) with z symbolic,
# expansion of its coefficients in theta after z = exp(I theta), verification that G(0, 0) = 0 and that
# G_lambda(0, 0) is a nonzero rational number (lambda = 0 is a simple root, so the power-series root is
# unique), and computation of the root to order theta^(N+2n+2) twice, by Newton's iteration in truncated power
# series and by undetermined coefficients; the residual must vanish to that order and the two results must
# agree. Then eps_1, ..., eps_(2n) must vanish and eps_(2n+1), eps_(2n+2) must equal the predicted values.
# Fourteen words with N = 1..4 (traces inside and outside [0, 1]), each for n = 1..4; the coefficients found,
# the corresponding S1 and S2, and the predicted values are printed exactly for every word.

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

HornerTh := proc(cf::list, l, T::posint)
  local acc, j;
  acc := cf[-1];
  for j from nops(cf) - 1 by -1 to 1 do
    acc := TruncTh(acc*l + cf[j], T);
  end do;
  acc;
end proc:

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

cfun := (dl, n) -> `if`(type(n, even), 1 - 2*dl, 1/(1 - 2*dl)):

words := [[0], [1], [1/3],
          [1/8, 5/8], [0, 1], [-1/3, 2],
          [1, 1, 0], [3/4, 1/4, 1], [1, 1, 1/4], [1/5, 2/3, 3/7],
          [0, 1, 0, 1], [2/3, 1, 0, 0], [1/4, 3/4, 1/3, 5/6], [5/4, -1, 0, 1/3]]:

Report(BasisOK(4), "basis n=1..4: deg phi_l = l, M = diag(1/(2l+1)), rho_l = 1, ell_l = (-1)^l"):

for w in words do
  N := nops(w):
  for n from 1 to 4 do
    K := 2*n + 2:
    T := N + K + 1:
    cf := ThetaCoeffs(w, n, T):
    if cf = FAIL then
      Report(false, sprintf("n=%d word %a: the expansion in theta failed", n, w)):
      next:
    end if:
    g00 := eval(cf[1], th = 0):
    g10 := eval(cf[2], th = 0):
    lamN := NewtonRoot(cf, T):
    lamU := OrderByOrder(cf, T):
    if lamN = FAIL or lamU = FAIL then
      Report(false, sprintf("n=%d word %a: the series root could not be computed", n, w)):
      next:
    end if:
    res := HornerTh(cf, lamN, T):
    a := [seq(coeff(lamN, th, k), k = 0 .. T - 1)]:
    eps := [seq(a[k + N + 1]/I^N - `if`(k = 0, 1, 0), k = 0 .. K)]:
    Cn := (1/2)*(n!/(2*n + 1)!)^2:
    c := [seq(cfun(w[j], n), j = 1 .. N)]:
    S1 := add(c[j], j = 1 .. N):
    S2 := -N*(n + 1)/(2*n + 3) + (1/2)*add(c[j]^2, j = 1 .. N)
          + (1/(2*(2*n + 1)))*add(c[j]*c[(j mod N) + 1], j = 1 .. N):
    pred := [seq(0, k = 0 .. 2*n), -I*Cn*S1, Cn*S2]:
    lowok := evalb(convert(a[1 .. N], set) = {0}) and evalb(convert(eps[1 .. 2*n + 1], set) = {0}):
    ok := evalb(g00 = 0) and type(g10, rational) and evalb(g10 <> 0) and evalb(res = 0)
          and evalb(expand(lamN - lamU) = 0) and lowok
          and evalb(convert(map(expand, eps - pred), set) = {0}):
    Report(ok, sprintf("n=%d word %a (N=%d): c = %a; eps_%d = %a, eps_%d = %a; found S1 = %a, S2 = %a; predicted S1 = %a, S2 = %a; lower coefficients vanish: %a; G_lambda(0,0) = %a; residual 0 to order theta^%d and the two methods agree: %a",
        n, w, N, c, 2*n + 1, eps[2*n + 2], 2*n + 2, eps[2*n + 3],
        eps[2*n + 2]/(-I*Cn), eps[2*n + 3]/Cn, S1, S2, lowok, g10, T - 1,
        evalb(res = 0) and evalb(expand(lamN - lamU) = 0))):
  end do:
end do:

printf("%d/%d checks passed\n", npass, ntot):
