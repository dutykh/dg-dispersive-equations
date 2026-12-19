# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# The determinant of the first-order Bloch symbol (independent check in Maple).
#
# Statement. Let phi_l(xi) = P_l(2 xi - 1), l = 0..n, be the shifted Legendre basis of P_n on [0, 1],
# M[l,r] = int_0^1 phi_l phi_r, D[l,r] = int_0^1 phi_l phi_r', rho_l = phi_l(1), ell_l = phi_l(0), and
#   B_delta(z) = -D^T + rho ((1 - delta) rho^T + delta z ell^T) - ell ((1 - delta) z^(-1) rho^T + delta ell^T).
# Then, identically in the two symbols delta and z,
#   det B_delta(z) = c_n (1 - 1/z) ((1 - delta) + (-1)^n delta z)
# with a nonzero rational constant c_n, for n = 1..8.
#
# Method. The basis is built from its definition and the cell data are computed in exact rational
# arithmetic. The entries of z B_delta(z) are polynomials in delta and z; their determinant is computed
# exactly, divided by z^(n+1) and by the claimed factor, and the quotient must be a nonzero rational
# number, printed as c_n. The same is done for A_delta = M^(-1) B_delta, whose determinant does not
# depend on the basis, and the quotient is compared with (2n+1)!/n! = c_n / det M for c_n = 2^n.
# Control: with (-1)^(n+1) in place of (-1)^n the quotient must fail to be constant for every n.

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

# Entrywise test that a Matrix (or Vector) vanishes identically.
IsZeroM := proc(E)
  evalb(convert(map(normal, E), set) minus {0} = {});
end proc:

# deg phi_l = l, orthogonality with M = diag(1/(2l+1)), phi_l(1) = 1, phi_l(0) = (-1)^l.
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

# B_delta(z) of the conventions.
Bsym := proc(dl, z, Dm, rv, lv)
  -Transpose(Dm) + rv . ((1 - dl)*Transpose(rv) + dl*z*Transpose(lv))
                 - lv . ((1 - dl)/z*Transpose(rv) + dl*Transpose(lv));
end proc:

Report(BasisOK(8), "basis n=1..8: deg phi_l = l, M = diag(1/(2l+1)), rho_l = 1, ell_l = (-1)^l"):

ctrl := true:
okA := true:
cnlist := []:
for n from 1 to 8 do
  phi, M, Dm, rv, lv := CellData(n):
  Bz := map(normal, z*Bsym(dl, z, Dm, rv, lv)):
  detB := normal(Determinant(Bz)/z^(n + 1)):
  target := (1 - 1/z)*((1 - dl) + (-1)^n*dl*z):
  cn := normal(detB/target):
  ok := type(cn, rational) and evalb(cn <> 0) and evalb(normal(detB - cn*target) = 0):
  Report(ok, sprintf("n=%d: det B_delta(z) = c_n*(1 - 1/z)*((1 - delta) + (-1)^n*delta*z) identically in delta and z, c_n = %a (2^n = %a)", n, cn, 2^n)):
  cnlist := [op(cnlist), cn]:
  # Basis-free form: det A_delta(z) = det B_delta(z) / det M.
  Az := map(normal, z*(MatrixInverse(M) . Bsym(dl, z, Dm, rv, lv))):
  dn := normal(Determinant(Az)/z^(n + 1)/target):
  okA := okA and type(dn, rational) and evalb(dn = (2*n + 1)!/n!):
  # Control with the wrong parity.
  wrong := normal(detB/((1 - 1/z)*((1 - dl) + (-1)^(n + 1)*dl*z))):
  ctrl := ctrl and not type(wrong, rational):
end do:
Report(okA, "n=1..8: det A_delta(z) = ((2n+1)!/n!)*(1 - 1/z)*((1 - delta) + (-1)^n*delta*z), A_delta = M^(-1) B_delta, basis-free form of the identity"):
Report(ctrl, "control n=1..8: with (-1)^(n+1) in place of (-1)^n the quotient det B_delta(z)/((1 - 1/z)*((1 - delta) + (-1)^(n+1)*delta*z)) is not constant"):
Report(evalb(cnlist = [seq(2^n, n = 1 .. 8)]), sprintf("closed form: c_n = 2^n for n=1..8, c_1..c_8 = %a", cnlist)):

printf("%d/%d checks passed\n", npass, ntot):
