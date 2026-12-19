# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# The cyclic symmetry of the dispersion relation of the Airy LDG scheme (independent check
# in Maple), together with its reversal counterpart.
#
# Statement. With A_delta = M^(-1) B_delta(z) built on the shifted Legendre basis,
#   charpoly(A_alpha A_beta A_gamma) = charpoly(A_beta A_gamma A_alpha) = charpoly(A_gamma A_alpha A_beta)
# identically in the symbols alpha, beta, gamma, z and lambda, for n = 1..3, while the three products are
# different matrices, so that the symmetry is a property of the spectrum only.
#
# Method. Exact characteristic polynomials det(lambda I - L) of the products with symbolic traces and
# symbolic z, compared by normal(); the products are compared entrywise.
# Reversal. The reversed product A_gamma A_beta A_alpha has the same characteristic polynomial. The reason
# is the identity B_delta(z)^T = Par B_delta(z) Par, Par = diag((-1)^l), which gives
# A_delta^T = Q A_delta Q^(-1) with Q = Par M independent of delta and z; hence
# (A_d1 ... A_dN)^T = Q A_dN ... A_d1 Q^(-1) for every word. The identity is checked symbolically in delta
# and z for n = 1..8, and the reversal of the Airy product for n = 1..3. With the three rotations this gives
# all six orders of (alpha, beta, gamma).
# Control. For four symbolic factors the reversed word keeps the characteristic polynomial, while the word
# with its two middle factors exchanged changes it (n = 1..3): the comparison detects a difference, and
# beyond three factors only rotations and reversal survive.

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

# det(lambda I - L) as a polynomial in lambda with coefficients rational in the symbols.
CharP := L -> normal(CharacteristicPolynomial(L, lam)):
SameP := (P1, P2) -> evalb(normal(P1 - P2) = 0):

Report(BasisOK(8), "basis n=1..8: deg phi_l = l, M = diag(1/(2l+1)), rho_l = 1, ell_l = (-1)^l"):

for n from 1 to 3 do
  phi, M, Dm, rv, lv := CellData(n):
  Mi := MatrixInverse(M):
  Aa := Mi . Bsym(al, z, Dm, rv, lv):
  Ab := Mi . Bsym(be, z, Dm, rv, lv):
  Ag := Mi . Bsym(ga, z, Dm, rv, lv):
  L1 := Aa . Ab . Ag:
  L2 := Ab . Ag . Aa:
  L3 := Ag . Aa . Ab:
  L4 := Ag . Ab . Aa:
  P1 := CharP(L1): P2 := CharP(L2): P3 := CharP(L3): P4 := CharP(L4):
  dg := degree(numer(P1), lam):
  Report(SameP(P1, P2) and SameP(P1, P3), sprintf("n=%d cyclic: charpoly(A_alpha A_beta A_gamma) = charpoly(A_beta A_gamma A_alpha) = charpoly(A_gamma A_alpha A_beta) identically in alpha, beta, gamma, z (degree %d in lambda)", n, dg)):
  Report(not IsZeroM(L1 - L2) and not IsZeroM(L1 - L3) and not IsZeroM(L2 - L3), sprintf("n=%d: the three rotated products are pairwise different matrices (the symmetry is spectral only)", n)):
  Report(SameP(P1, P4), sprintf("n=%d reversal: charpoly(A_gamma A_beta A_alpha) = charpoly(A_alpha A_beta A_gamma), hence all six orders of (alpha, beta, gamma) give the same characteristic polynomial", n)):
end do:

okT := true:
for n from 1 to 8 do
  phi, M, Dm, rv, lv := CellData(n):
  Par := DiagonalMatrix([seq((-1)^l, l = 0 .. n)]):
  Q := Par . M:
  Bd := Bsym(dl, z, Dm, rv, lv):
  Ad := MatrixInverse(M) . Bd:
  okT := okT and IsZeroM(Transpose(Bd) - Par . Bd . Par) and IsZeroM(Transpose(Ad) - Q . Ad . MatrixInverse(Q)):
end do:
Report(okT, "n=1..8: B_delta(z)^T = Par B_delta(z) Par and A_delta^T = Q A_delta Q^(-1), Par = diag((-1)^l), Q = Par M, identically in delta and z"):

okC := true:
for n from 1 to 3 do
  phi, M, Dm, rv, lv := CellData(n):
  Mi := MatrixInverse(M):
  A1 := Mi . Bsym(d1, z, Dm, rv, lv):
  A2 := Mi . Bsym(d2, z, Dm, rv, lv):
  A3 := Mi . Bsym(d3, z, Dm, rv, lv):
  A4 := Mi . Bsym(d4, z, Dm, rv, lv):
  P1 := CharP(A1 . A2 . A3 . A4):
  okC := okC and SameP(P1, CharP(A4 . A3 . A2 . A1)) and not SameP(P1, CharP(A1 . A3 . A2 . A4)):
end do:
Report(okC, "control n=1..3, four symbolic traces d1..d4: charpoly(A_d4 A_d3 A_d2 A_d1) = charpoly(A_d1 A_d2 A_d3 A_d4), while charpoly(A_d1 A_d3 A_d2 A_d4) differs"):

printf("%d/%d checks passed\n", npass, ntot):
