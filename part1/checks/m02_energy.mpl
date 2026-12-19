# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# The energy identity of the LDG scheme for u_t + u_xxx = 0 (independent check in Maple), together with
# the rank-one structure of the first-order symbol on which it rests.
#
# Statement. With the shifted Legendre cell data (M, D, rho, ell) on [0, 1], A_delta = M^(-1) B_delta(z),
# z = exp(I t), q = A_gamma u, p = A_beta q, u_t = -A_alpha p and the jump J(v) = rho^T v - z ell^T v,
#   2 Re(u^H M u_t) = (1 - 2 beta) |J(q)|^2 - 2 (1 - alpha - gamma) Re(conj(J(u)) J(p))
# for all real alpha, beta, gamma, t and every u in C^(n+1), n = 1..3.
#
# Method 1 (evalc). u = x + I y with real symbols x_l, y_l and z = exp(I t). Real and imaginary parts are
# taken by evalc, multiple angles are expanded, cos t and sin t are replaced by symbols C and S, and the
# difference of the two sides, a polynomial in C, S, alpha, beta, gamma, x, y, is divided by C^2 + S^2 - 1
# with respect to S. The remainder r0 + r1 S must be the zero polynomial; this is equivalent to the identity
# on the whole circle, since for |C| < 1 both points (C, S) and (C, -S) lie on it.
# Method 2 (involution). z stays a symbol; on |z| = 1 complex conjugation acts on the rational functions of
# z, alpha, beta, gamma, x, y with Gaussian-rational coefficients by conjugating the coefficients and sending
# z to 1/z. Then 2 Re X = X + conj(X) and the claim becomes an identity of rational functions, tested by
# normal().
# Rank-one structure, n = 1..3, symbolic delta, |z| = 1: S = B_(1/2) is skew-Hermitian,
# B_delta = S + (1/2 - delta) w w^H with w = rho - z^(-1) ell, and B_(1 - delta) = -B_delta^H.
# Control: with the sign of the second term flipped, the remainder of Method 1 must be nonzero.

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

Desc := proc(r)
  if r = 0 then "0" else sprintf("nonzero (%d terms)", nops(expand(r))) end if;
end proc:

# Rank-one structure; returns [skew-Hermitian, rank-one form, reflection rule].
StructureOK := proc(n)
  local phi, M, Dm, rv, lv, Hc, S, Bd, w, wH;
  phi, M, Dm, rv, lv := CellData(n);
  # Hermitian transpose on |z| = 1 for a matrix with real coefficients and real delta.
  Hc := X -> Transpose(map(e -> eval(e, z = 1/z), X));
  S := Bsym(1/2, z, Dm, rv, lv);
  Bd := Bsym(dl, z, Dm, rv, lv);
  w := rv - lv/z;
  wH := Transpose(rv - z*lv);
  [IsZeroM(S + Hc(S)), IsZeroM(Bd - S - (1/2 - dl)*(w . wH)),
   IsZeroM(Bsym(1 - dl, z, Dm, rv, lv) + Hc(Bd))];
end proc:

# Method 1: remainder of 2 Re(u^H M u_t) - c1 |J(q)|^2 + c2 Re(conj(J(u)) J(p)) modulo C^2 + S^2 - 1.
EnergyEvalc := proc(n, c1, c2)
  local phi, M, Dm, rv, lv, Mi, zz, Aa, Ab, Ag, u, q, p, ut, Mut, Jf, Jq, Ju, Jp, Lh, Rh, dif, i, Cs, Sn;
  phi, M, Dm, rv, lv := CellData(n);
  Mi := MatrixInverse(M);
  zz := exp(I*t);
  Aa := Mi . Bsym(al, zz, Dm, rv, lv);
  Ab := Mi . Bsym(be, zz, Dm, rv, lv);
  Ag := Mi . Bsym(ga, zz, Dm, rv, lv);
  u := Vector(n + 1, i -> x[i - 1] + I*y[i - 1]);
  q := Ag . u;
  p := Ab . q;
  ut := -(Aa . p);
  Mut := M . ut;
  Jf := v -> add(rv[i]*v[i], i = 1 .. n + 1) - zz*add(lv[i]*v[i], i = 1 .. n + 1);
  Jq := Jf(q);
  Ju := Jf(u);
  Jp := Jf(p);
  Lh := 2*add(x[i - 1]*evalc(Re(Mut[i])) + y[i - 1]*evalc(Im(Mut[i])), i = 1 .. n + 1);
  Rh := c1*(evalc(Re(Jq))^2 + evalc(Im(Jq))^2)
        - c2*(evalc(Re(Ju))*evalc(Re(Jp)) + evalc(Im(Ju))*evalc(Im(Jp)));
  dif := expand(Lh - Rh);
  dif := expand(subs({cos(t) = Cs, sin(t) = Sn}, dif));
  if has(dif, t) then return dif end if;
  expand(rem(dif, Sn^2 + Cs^2 - 1, Sn));
end proc:

# Method 2: difference of the two sides as a rational function, conjugation z -> 1/z.
EnergyInvolution := proc(n)
  local phi, M, Dm, rv, lv, Mi, Aa, Ab, Ag, u, q, p, ut, Mut, sig, Jf, Jq, Ju, Jp, X, Y, Lh, Rh, i;
  phi, M, Dm, rv, lv := CellData(n);
  Mi := MatrixInverse(M);
  Aa := Mi . Bsym(al, z, Dm, rv, lv);
  Ab := Mi . Bsym(be, z, Dm, rv, lv);
  Ag := Mi . Bsym(ga, z, Dm, rv, lv);
  u := Vector(n + 1, i -> x[i - 1] + I*y[i - 1]);
  q := Ag . u;
  p := Ab . q;
  ut := -(Aa . p);
  Mut := M . ut;
  sig := e -> eval(evalc(conjugate(e)), z = 1/z);
  Jf := v -> add(rv[i]*v[i], i = 1 .. n + 1) - z*add(lv[i]*v[i], i = 1 .. n + 1);
  Jq := Jf(q);
  Ju := Jf(u);
  Jp := Jf(p);
  X := add(sig(u[i])*Mut[i], i = 1 .. n + 1);
  Y := sig(Ju)*Jp;
  Lh := X + sig(X);
  Rh := (1 - 2*be)*Jq*sig(Jq) - (1 - al - ga)*(Y + sig(Y));
  normal(Lh - Rh);
end proc:

Report(BasisOK(3), "basis n=1..3: deg phi_l = l, M = diag(1/(2l+1)), rho_l = 1, ell_l = (-1)^l"):

for n from 1 to 3 do
  st := StructureOK(n):
  Report(evalb(st = [true, true, true]), sprintf("n=%d rank-one structure, symbolic delta, |z| = 1: B_(1/2) skew-Hermitian %a; B_delta = B_(1/2) + (1/2 - delta)*w*w^H, w = rho - ell/z, %a; B_(1-delta) = -B_delta^H %a", n, st[1], st[2], st[3])):
end do:

for n from 1 to 3 do
  res := EnergyEvalc(n, 1 - 2*be, 2*(1 - al - ga)):
  Report(evalb(res = 0), sprintf("n=%d energy identity, z = exp(I*t), u = x + I*y, evalc, symbolic alpha, beta, gamma: remainder modulo cos(t)^2 + sin(t)^2 - 1 is %s", n, Desc(res))):
end do:

for n from 1 to 3 do
  res := EnergyInvolution(n):
  Report(evalb(res = 0), sprintf("n=%d energy identity, symbolic z with conj(z) = 1/z, symbolic alpha, beta, gamma: difference of the two sides is %s", n, Desc(res))):
end do:

res := EnergyEvalc(2, 1 - 2*be, -2*(1 - al - ga)):
Report(evalb(res <> 0), sprintf("control n=2: with the sign of the second term flipped the remainder is %s", Desc(res))):

printf("%d/%d checks passed\n", npass, ntot):
