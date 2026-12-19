// Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
//
// ldg1d.h: declarations shared by the parts of the program ldg1d.
//
// ldg1d is a deal.II implementation of the local discontinuous Galerkin (LDG) semi-discretisation
// of the Airy equation u_t + u_xxx = 0 and of the KdV equation u_t + 6 u u_x + u_xxx = 0 on a
// uniform periodic mesh of m cells of [0, L), in the conventions of CONVENTIONS.md:
//
//   trace with parameter delta:   chi*(delta) = (1 - delta) chi^- + delta chi^+, where chi^- is the
//                                 value from the left cell and chi^+ the value from the right cell;
//   jump:                         [chi] = chi^- - chi^+;
//   DG derivative q = D_delta u:  int_K q v = -int_K u v' + u*(x_{K+1}) v(x_{K+1}^-) - u*(x_K) v(x_K^+)
//                                 for every cell K = (x_K, x_{K+1}) and every test polynomial v;
//   Airy:                         u_t + p_x = 0, p = q_x, q = u_x with traces p*(alpha), q*(beta),
//                                 u*(gamma), so that u_t = -L u, L = D_alpha D_beta D_gamma;
//   KdV:                          u_t + (3 u^2 + p)_x = 0, with p and q as for Airy and the
//                                 energy-conservative trace fhat = (u^-)^2 + u^- u^+ + (u^+)^2 of
//                                 the flux f(u) = 3 u^2.
//
// In matrix form, with the global mass matrix M and the matrix G_delta of the right-hand side of the
// DG derivative (rows: test functions, columns: trial functions), D_delta = M^{-1} G_delta.

#ifndef LDG1D_H
#define LDG1D_H

#include <deal.II/base/function.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>

#include <complex>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace LDG1D
{
  using namespace dealii;

  // Trace parameters of the Airy system u_t + p_x = 0, p = q_x, q = u_x: p*(alpha), q*(beta),
  // u*(gamma).
  struct Traces
  {
    double alpha;
    double beta;
    double gamma;

    // Tag used in file names: (1, 1, 0) -> a1_b1_g0, (3/4, 3/4, 1/4) -> a0p75_b0p75_g0p25.
    std::string
    tag() const;

    // Human-readable form: (1, 1, 0).
    std::string
    label() const;
  };

  // Basis of the polynomial space on each cell. The space, hence the dispersion relation, is the
  // same for both; only the matrices differ.
  enum class Basis
  {
    legendre, // FE_DGQLegendre: Legendre polynomials orthonormal on the cell
    lobatto   // FE_DGQArbitraryNodes: Lagrange polynomials at the Gauss-Lobatto points
  };

  std::string
  basis_name(Basis basis);

  // Local matrices of one cell K of length h in the basis {phi_l} of the finite element:
  //   mass(l, r)      = int_K phi_l phi_r,
  //   cell_term(l, r) = -int_K phi_r phi_l'   (the matrix -D^T of the conventions),
  //   rho(l)          = phi_l at the right end of K,  ell(l) = phi_l at the left end of K.
  struct CellMatrices
  {
    FullMatrix<double> mass;
    FullMatrix<double> cell_term;
    Vector<double>     rho;
    Vector<double>     ell;
  };

  // The discontinuous polynomial space of degree n on the uniform periodic mesh of m cells of
  // [0, L), with the operators of the LDG schemes.
  class PeriodicDG
  {
  public:
    PeriodicDG(unsigned int degree,
               unsigned int n_cells,
               double       length,
               Basis        basis = Basis::legendre);

    unsigned int
    n_dofs() const;

    // Matrix G_delta of the bilinear form
    //   g_delta(u, v) = -sum_K int_K u v' + sum_{interfaces} u*(delta) [v],
    // assembled with MeshWorker::mesh_loop and FEInterfaceValues; the periodic face is an
    // interior face. G must be initialised with flux_pattern.
    void
    assemble_derivative_form(double delta, SparseMatrix<double> &G) const;

    // DG derivative D_delta = M^{-1} G_delta, on flux_pattern.
    void
    derivative_matrix(double delta, SparseMatrix<double> &D) const;

    // Nonlinear part of the KdV residual, with the energy-conservative trace:
    //   N(u)_i = -sum_K int_K 3 u^2 phi_i' + sum_{interfaces} fhat(u^-, u^+) [phi_i],
    // so that the semi-discrete KdV equation reads M u_t = -G_alpha p - N(u).
    void
    assemble_kdv_flux(const Vector<double> &u, Vector<double> &N) const;

    // dst = M^{-1} src, cell by cell.
    void
    apply_inverse_mass(const Vector<double> &src, Vector<double> &dst) const;

    // L2 projection of f onto the DG space, cell by cell.
    void
    project(const Function<1> &f, Vector<double> &u) const;

    // || u - exact ||_{L2(0, L)}, by Gauss quadrature of high order on every cell.
    double
    l2_error(const Vector<double> &u, const Function<1> &exact) const;

    // int_0^L u dx.
    double
    integral(const Vector<double> &u) const;

    // || u ||_{L2(0, L)} = sqrt(u^T M u).
    double
    l2_norm(const Vector<double> &u) const;

    // Local matrices of the first cell, computed by the same routine as the cell term of the
    // assembly.
    CellMatrices
    first_cell_matrices() const;

    // Largest deviation, over all cells and over the three blocks of each block row, between the
    // assembled G_delta and the block-circulant structure predicted from the cell matrices:
    //   G[K][K]   = cell_term + (1 - delta) rho rho^T - delta ell ell^T,
    //   G[K][K+1] = delta rho ell^T,   G[K][K-1] = -(1 - delta) ell rho^T,
    // the neighbours being periodic. The deviation is relative to the largest entry of G.
    double
    block_structure_defect(double delta, const SparseMatrix<double> &G, const CellMatrices &cm) const;

    const unsigned int degree;
    const unsigned int n_cells;
    const double       length;
    const double       h;

    Triangulation<1>                  triangulation;
    std::unique_ptr<FiniteElement<1>> fe;
    MappingQ1<1>                      mapping;
    DoFHandler<1>                     dof_handler;

    // Couplings of every cell with itself and with its left and right neighbours.
    SparsityPattern      flux_pattern;
    SparseMatrix<double> mass_matrix;

    // Per active cell: global DoF indices, inverse of the cell mass matrix, and the DoF indices of
    // the left and right (periodic) neighbours.
    std::vector<std::vector<types::global_dof_index>> cell_dofs;
    std::vector<std::vector<types::global_dof_index>> left_dofs;
    std::vector<std::vector<types::global_dof_index>> right_dofs;
    std::vector<FullMatrix<double>>                   inverse_mass;
  };

  // The Airy operator L = D_alpha D_beta D_gamma as a sparse matrix; it couples every cell with its
  // three neighbours on either side.
  class AiryOperator
  {
  public:
    AiryOperator(const PeriodicDG &space, const Traces &traces);

    const SparseMatrix<double> &
    matrix() const
    {
      return L;
    }

    SparseMatrix<double> D_alpha;
    SparseMatrix<double> D_beta;
    SparseMatrix<double> D_gamma;

  private:
    SparsityPattern      pattern_beta_gamma;
    SparsityPattern      pattern_L;
    SparseMatrix<double> D_beta_gamma;
    SparseMatrix<double> L;
  };

  // Direct solver for (I + c L) x = b with UMFPACK; the factorisation is redone only when the shift
  // c changes by more than a relative 1e-9.
  class ShiftedSolver
  {
  public:
    explicit ShiftedSolver(const SparseMatrix<double> &L);

    // Factorise I + c L unless the current factorisation has this c up to a relative 1e-9.
    void
    prepare(double c);

    void
    solve(const Vector<double> &b, Vector<double> &x) const;

    double
    shift() const
    {
      return c;
    }

    unsigned int
    n_factorizations() const
    {
      return count;
    }

  private:
    const SparseMatrix<double> &L;
    SparseMatrix<double>        A;
    SparseDirectUMFPACK         umfpack;
    double                      c;
    unsigned int                count;
  };

  // u(x, t) = sin(k x + k^3 t), k = 2 pi / L: the exact solution of the periodic Airy problem with
  // u0 = sin(2 pi x / L).
  class AirySine : public Function<1>
  {
  public:
    explicit AirySine(double length);
    double
    value(const Point<1> &p, unsigned int component = 0) const override;

  private:
    const double k;
  };

  // Periodised Gaussian u0(x) = sum_j exp(-(x - x0 - j L)^2 / sigma^2), evolved exactly by the
  // Airy equation through its Fourier series:
  //   u(x, t) = c_0 + 2 sum_{j ⩾ 1} c_j cos(k_j (x - x0) + k_j^3 t),
  //   k_j = 2 pi j / L,  c_j = (sigma sqrt(pi) / L) exp(-k_j^2 sigma^2 / 4).
  class AiryGaussian : public Function<1>
  {
  public:
    AiryGaussian(double length, double x0, double sigma);
    double
    value(const Point<1> &p, unsigned int component = 0) const override;

  private:
    const double        length;
    const double        x0;
    std::vector<double> wavenumber;
    std::vector<double> coefficient;
  };

  // Solitary wave of u_t + 6 u u_x + u_xxx = 0, u = (c/2) sech^2((sqrt(c)/2)(x - c t - x0)),
  // periodised over the images x0 + j L, j = -2, ..., 2.
  class KdVSoliton : public Function<1>
  {
  public:
    KdVSoliton(double length, double speed, double x0);
    double
    value(const Point<1> &p, unsigned int component = 0) const override;

  private:
    const double length;
    const double speed;
    const double x0;
  };

  struct RunOptions
  {
    std::string results_dir;
    bool        quick = false;
  };

  // Full-precision formatting of a number for the CSV files.
  std::string
  fmt(double x);

  // Opens results_dir/name for writing; throws if the file cannot be opened.
  std::ofstream
  open_csv(const RunOptions &options, const std::string &name);

  // The three parts of the program; each returns the number of failed checks.
  int
  run_spectrum(const RunOptions &options);
  int
  run_airy(const RunOptions &options);
  int
  run_kdv(const RunOptions &options);
} // namespace LDG1D

#endif
