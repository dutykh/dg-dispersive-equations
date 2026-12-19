# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
# The middle trace of the LDG scheme for u_t + u_xxxxx = 0 (independent check in Maple).
#
# Statement. With the shifted Legendre cell data (M, D, rho, ell) on [0, 1], B_delta(z) the Bloch symbol of the
# DG derivative times M, A_delta = M^(-1) B_delta, and the words (0, 1, c, 0, 1) and (1, 0, c, 1, 0), let
# G = -B_d1 A_d2 A_c A_d4 A_d5 (so that u^H M u_t = u^H G u for u_t = -A_d1 ... A_d5 u), Y = A_d4 A_d5 and
# w = rho - z^(-1) ell. On |z| = 1,
#   G + G^H = (2c - 1) Y^H w w^H Y,
# that is 2 Re(u^H M u_t) = (2c - 1) |J(r)|^2 with r = Y u, for every real c and n = 1..3.
# Method (involution). z stays a symbol; on |z| = 1 complex conjugation acts on the rational functions of z and
# the real parameter c with rational coefficients by sending z to 1/z, and the conjugate transpose of a matrix is
# the transpose of its entrywise image. The identity is tested entrywise by normal().
# Degree one. At z = 1 the vector e_2 (the Legendre polynomial phi_1) is an eigenvector of L with eigenvalue
# 6^5 (1 - 2c), equal to -7776 for c = 1.
# Control: with the factor (2c - 1) replaced by (1 - 2c), the identity must fail.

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

Bsym := proc(dl, z, Dm, rv, lv)
  -Transpose(Dm) + rv . ((1 - dl)*Transpose(rv) + dl*z*Transpose(lv))
                 - lv . ((1 - dl)/z*Transpose(rv) + dl*Transpose(lv));
end proc:

# Conjugate transpose on |z| = 1 for matrices with real rational coefficients in z and c.
HC := proc(X)
  Transpose(map(e -> normal(subs(z = 1/z, e)), X));
end proc:

words := [[0, 1, c, 0, 1], [1, 0, c, 1, 0]]:

for n from 1 to 3 do
  phi, M, Dm, rv, lv := CellData(n);
  Mi := MatrixInverse(M);
  w := rv - lv/z;
  wwH := w . HC(w);
  # HC(w) is the row vector w^H, since w is a column with entries rational in z
  for wd in words do
    B1 := Bsym(wd[1], z, Dm, rv, lv);
    As := [seq(Mi . Bsym(wd[k], z, Dm, rv, lv), k = 2 .. 5)];
    G := -(B1 . As[1] . As[2] . As[3] . As[4]);
    Y := As[3] . As[4];
    leftM := G + HC(G);
    rightM := (2*c - 1) * (HC(Y) . wwH . Y);
    Report(IsZeroM(leftM - rightM),
      sprintf("n=%d, word %a: G + G^H = (2c - 1) Y^H w w^H Y (symbolic c, |z| = 1)", n, wd));
    if n = 1 then
      Report(not IsZeroM(leftM + rightM),
        sprintf("control n=1, word %a: the identity with (1 - 2c) fails", wd));
    end if;
  end do;
end do:

# Degree one at zero phase.
phi, M, Dm, rv, lv := CellData(1):
Mi := MatrixInverse(M):
for wd in words do
  Lz := Mi . Bsym(wd[1], 1, Dm, rv, lv);
  for k from 2 to 5 do Lz := Lz . (Mi . Bsym(wd[k], 1, Dm, rv, lv)); end do;
  v := Lz . Vector([0, 1]);
  Report(evalb(normal(v[1]) = 0) and evalb(normal(v[2] - 6^5*(1 - 2*c)) = 0)
         and evalb(normal(subs(c = 1, v[2])) = -7776),
    sprintf("n=1, word %a, z = 1: L phi_1 = 6^5 (1 - 2c) phi_1, eigenvalue -7776 for c = 1", wd));
end do:

printf("%d/%d checks passed\n", npass, ntot);
