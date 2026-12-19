// Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
//
// periodic_dg.cc: the periodic DG space of ldg1d and its operators.
//
// The mesh is GridGenerator::subdivided_hyper_cube with colorize = true, so the point x = 0 carries
// boundary id 0 and x = L boundary id 1. GridTools::collect_periodic_faces matches the two points
// and Triangulation::add_periodicity registers the pair, after which every cell has a left and a
// right neighbour (cell->neighbor_or_periodic_neighbor(f), face 0 = left end, face 1 = right end).
// MeshWorker::mesh_loop treats the periodic face as an interior face and passes it to the face
// worker once, from the cell of smaller index, which is the first cell. FEInterfaceValues then
// calls the first cell 'here' although it lies to the right of the interface x = 0 = L. The face
// worker therefore never assumes that 'here' is the left cell: it reads the orientation from the
// normal of cell 'here', which points in the positive x direction exactly when 'here' is the left
// cell (the cell carrying chi^-). With this rule interior and periodic faces are treated alike.
// The sparsity pattern is built explicitly from the neighbour lists, so that the periodic coupling
// is present by construction, and block_structure_defect() verifies the assembled matrix entry by
// entry, the periodic blocks included.

#include "ldg1d.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/meshworker/mesh_loop.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>

namespace LDG1D
{
  // ------------------------------------------------------------------------------------------
  // Small utilities
  // ------------------------------------------------------------------------------------------

  namespace
  {
    std::string
    number_tag(const double x)
    {
      std::ostringstream s;
      s << x;
      std::string t = s.str();
      std::replace(t.begin(), t.end(), '.', 'p');
      std::replace(t.begin(), t.end(), '-', 'm');
      return t;
    }
  } // namespace

  std::string
  Traces::tag() const
  {
    return "a" + number_tag(alpha) + "_b" + number_tag(beta) + "_g" + number_tag(gamma);
  }

  std::string
  Traces::label() const
  {
    std::ostringstream s;
    s << '(' << alpha << ", " << beta << ", " << gamma << ')';
    return s.str();
  }

  std::string
  basis_name(const Basis basis)
  {
    return basis == Basis::legendre ? "FE_DGQLegendre" : "FE_DGQArbitraryNodes(Gauss-Lobatto)";
  }

  std::string
  fmt(const double x)
  {
    std::ostringstream s;
    s << std::setprecision(17) << (x == 0. ? 0. : x); // no negative zero in the files
    return s.str();
  }

  std::ofstream
  open_csv(const RunOptions &options, const std::string &name)
  {
    const std::string path = options.results_dir + "/" + name;
    std::ofstream     out(path);
    AssertThrow(out.good(), ExcMessage("Cannot open " + path + " for writing."));
    return out;
  }

  // ------------------------------------------------------------------------------------------
  // Local integrals and the data of mesh_loop
  // ------------------------------------------------------------------------------------------

  namespace
  {
    using Iterator = DoFHandler<1>::active_cell_iterator;

    // mass(i, j) = int_K phi_i phi_j.
    void
    local_mass(const FEValues<1> &fe_values, FullMatrix<double> &mass)
    {
      const unsigned int n = fe_values.get_fe().n_dofs_per_cell();
      mass.reinit(n, n);
      for (const unsigned int q : fe_values.quadrature_point_indices())
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int j = 0; j < n; ++j)
            mass(i, j) += fe_values.shape_value(i, q) * fe_values.shape_value(j, q) * fe_values.JxW(q);
    }

    // cell_term(i, j) = -int_K phi_j phi_i': the cell part of g_delta(phi_j, phi_i).
    void
    local_cell_term(const FEValues<1> &fe_values, FullMatrix<double> &cell_term)
    {
      const unsigned int n = fe_values.get_fe().n_dofs_per_cell();
      cell_term.reinit(n, n);
      for (const unsigned int q : fe_values.quadrature_point_indices())
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int j = 0; j < n; ++j)
            cell_term(i, j) -=
              fe_values.shape_value(j, q) * fe_values.shape_grad(i, q)[0] * fe_values.JxW(q);
    }

    // At an interface, cell 0 of FEInterfaceValues ('here') is the left cell, which carries chi^-,
    // exactly when its outward normal points in the positive x direction.
    bool
    here_is_left(const FEInterfaceValues<1> &fe_iv)
    {
      return fe_iv.normal_vector(0)[0] > 0.0;
    }

    struct ScratchData
    {
      ScratchData(const Mapping<1>        &mapping,
                  const FiniteElement<1>  &fe,
                  const Quadrature<1>     &quadrature,
                  const UpdateFlags        cell_flags,
                  const UpdateFlags        face_flags)
        : fe_values(mapping, fe, quadrature, cell_flags)
        , fe_interface_values(mapping, fe, QGauss<0>(1), face_flags)
        , values(quadrature.size())
        , face_here(1)
        , face_there(1)
      {}

      ScratchData(const ScratchData &other)
        : fe_values(other.fe_values.get_mapping(),
                    other.fe_values.get_fe(),
                    other.fe_values.get_quadrature(),
                    other.fe_values.get_update_flags())
        , fe_interface_values(other.fe_interface_values.get_mapping(),
                              other.fe_interface_values.get_fe(),
                              other.fe_interface_values.get_quadrature(),
                              other.fe_interface_values.get_update_flags())
        , values(other.values.size())
        , face_here(1)
        , face_there(1)
      {}

      FEValues<1>          fe_values;
      FEInterfaceValues<1> fe_interface_values;
      std::vector<double>  values;
      std::vector<double>  face_here;
      std::vector<double>  face_there;
    };

    struct FaceMatrix
    {
      FullMatrix<double>                   matrix;
      std::vector<types::global_dof_index> joint_dof_indices;
    };

    struct MatrixCopyData
    {
      FullMatrix<double>                   cell_matrix;
      std::vector<types::global_dof_index> local_dof_indices;
      std::vector<FaceMatrix>              faces;
    };

    struct FaceVector
    {
      Vector<double>                       values;
      std::vector<types::global_dof_index> joint_dof_indices;
    };

    struct VectorCopyData
    {
      Vector<double>                       cell_vector;
      std::vector<types::global_dof_index> local_dof_indices;
      std::vector<FaceVector>              faces;
    };

    template <typename CopyData>
    void
    no_boundary_faces(const Iterator &, const unsigned int, ScratchData &, CopyData &)
    {
      AssertThrow(false,
                  ExcMessage("mesh_loop met a boundary face: the mesh has not been made periodic."));
    }
  } // namespace

  // ------------------------------------------------------------------------------------------
  // PeriodicDG
  // ------------------------------------------------------------------------------------------

  PeriodicDG::PeriodicDG(const unsigned int degree,
                         const unsigned int n_cells,
                         const double       length,
                         const Basis        basis)
    : degree(degree)
    , n_cells(n_cells)
    , length(length)
    , h(length / n_cells)
    , dof_handler(triangulation)
  {
    AssertThrow(n_cells >= 3, ExcMessage("The periodic mesh needs at least three cells."));
    GridGenerator::subdivided_hyper_cube(triangulation, n_cells, 0.0, length, true);

    std::vector<GridTools::PeriodicFacePair<Triangulation<1>::cell_iterator>> periodic_faces;
    GridTools::collect_periodic_faces(triangulation, 0, 1, 0, periodic_faces);
    AssertThrow(periodic_faces.size() == 1,
                ExcMessage("Exactly one periodic pair of boundary points is expected."));
    triangulation.add_periodicity(periodic_faces);

    if (basis == Basis::legendre)
      fe = std::make_unique<FE_DGQLegendre<1>>(degree);
    else
      fe = std::make_unique<FE_DGQArbitraryNodes<1>>(QGaussLobatto<1>(degree + 1));
    dof_handler.distribute_dofs(*fe);

    const unsigned int n_local = fe->n_dofs_per_cell();
    cell_dofs.assign(n_cells, std::vector<types::global_dof_index>(n_local));
    left_dofs  = cell_dofs;
    right_dofs = cell_dofs;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        const unsigned int K = cell->active_cell_index();
        cell->get_dof_indices(cell_dofs[K]);
        for (const unsigned int f : cell->face_indices())
          {
            AssertThrow(!cell->at_boundary(f) || cell->has_periodic_neighbor(f),
                        ExcMessage("A cell without a left or right neighbour was found."));
            const auto neighbor = cell->neighbor_or_periodic_neighbor(f);
            neighbor->get_dof_indices(f == 0 ? left_dofs[K] : right_dofs[K]);
          }
      }

    DynamicSparsityPattern dsp(n_dofs(), n_dofs());
    for (unsigned int K = 0; K < n_cells; ++K)
      for (const auto i : cell_dofs[K])
        for (const auto *columns : {&cell_dofs[K], &left_dofs[K], &right_dofs[K]})
          for (const auto j : *columns)
            dsp.add(i, j);
    flux_pattern.copy_from(dsp);

    mass_matrix.reinit(flux_pattern);
    inverse_mass.resize(n_cells);
    FEValues<1>        fe_values(mapping,
                          *fe,
                          QGauss<1>(degree + 2),
                          update_values | update_gradients | update_JxW_values);
    FullMatrix<double> cell_mass;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        const unsigned int K = cell->active_cell_index();
        fe_values.reinit(cell);
        local_mass(fe_values, cell_mass);
        mass_matrix.add(cell_dofs[K], cell_mass);
        inverse_mass[K].reinit(n_local, n_local);
        inverse_mass[K].invert(cell_mass);
      }
  }

  unsigned int
  PeriodicDG::n_dofs() const
  {
    return dof_handler.n_dofs();
  }

  void
  PeriodicDG::assemble_derivative_form(const double delta, SparseMatrix<double> &G) const
  {
    G = 0.;

    const auto cell_worker = [](const Iterator &cell, ScratchData &scratch, MatrixCopyData &copy) {
      scratch.fe_values.reinit(cell);
      local_cell_term(scratch.fe_values, copy.cell_matrix);
      copy.local_dof_indices.resize(scratch.fe_values.get_fe().n_dofs_per_cell());
      cell->get_dof_indices(copy.local_dof_indices);
      copy.faces.clear();
    };

    // Face term u*(delta) [v] at one interface, in the joint numbering of the two cells.
    const auto face_worker = [delta](const Iterator     &cell,
                                     const unsigned int  f,
                                     const unsigned int  sf,
                                     const Iterator     &ncell,
                                     const unsigned int  nf,
                                     const unsigned int  nsf,
                                     ScratchData        &scratch,
                                     MatrixCopyData     &copy) {
      FEInterfaceValues<1> &fe_iv = scratch.fe_interface_values;
      fe_iv.reinit(cell, f, sf, ncell, nf, nsf);
      const bool         left = here_is_left(fe_iv);
      const unsigned int n    = fe_iv.n_current_interface_dofs();
      const double       JxW  = fe_iv.JxW(0);

      FaceMatrix &face       = copy.faces.emplace_back();
      face.joint_dof_indices = fe_iv.get_interface_dof_indices();
      face.matrix.reinit(n, n);
      for (unsigned int i = 0; i < n; ++i)
        {
          const double jump_v = fe_iv.shape_value(left, i, 0) - fe_iv.shape_value(!left, i, 0);
          for (unsigned int j = 0; j < n; ++j)
            {
              const double trace_u = (1.0 - delta) * fe_iv.shape_value(left, j, 0) +
                                     delta * fe_iv.shape_value(!left, j, 0);
              face.matrix(i, j) = trace_u * jump_v * JxW;
            }
        }
    };

    const auto copier = [&G](const MatrixCopyData &copy) {
      G.add(copy.local_dof_indices, copy.cell_matrix, false);
      for (const auto &face : copy.faces)
        G.add(face.joint_dof_indices, face.matrix, false);
    };

    ScratchData    scratch(mapping,
                        *fe,
                        QGauss<1>(degree + 2),
                        update_values | update_gradients | update_JxW_values,
                        update_values | update_JxW_values | update_normal_vectors);
    MatrixCopyData copy;
    MeshWorker::mesh_loop(dof_handler.begin_active(),
                          dof_handler.end(),
                          cell_worker,
                          copier,
                          scratch,
                          copy,
                          MeshWorker::assemble_own_cells | MeshWorker::assemble_boundary_faces |
                            MeshWorker::assemble_own_interior_faces_once,
                          no_boundary_faces<MatrixCopyData>,
                          face_worker);
  }

  void
  PeriodicDG::derivative_matrix(const double delta, SparseMatrix<double> &D) const
  {
    SparseMatrix<double> G(flux_pattern);
    assemble_derivative_form(delta, G);

    // The block row of cell K couples K with its two neighbours only, and M is block diagonal, so
    // the block row of D_delta = M^{-1} G_delta is M_K^{-1} times the block row of G_delta.
    D.reinit(flux_pattern);
    const unsigned int                   n = fe->n_dofs_per_cell();
    std::vector<types::global_dof_index> columns;
    FullMatrix<double>                   rows, product;
    for (unsigned int K = 0; K < n_cells; ++K)
      {
        columns = cell_dofs[K];
        columns.insert(columns.end(), left_dofs[K].begin(), left_dofs[K].end());
        columns.insert(columns.end(), right_dofs[K].begin(), right_dofs[K].end());
        rows.reinit(n, columns.size());
        product.reinit(n, columns.size());
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int c = 0; c < columns.size(); ++c)
            rows(i, c) = G.el(cell_dofs[K][i], columns[c]);
        inverse_mass[K].mmult(product, rows);
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int c = 0; c < columns.size(); ++c)
            D.set(cell_dofs[K][i], columns[c], product(i, c));
      }
  }

  void
  PeriodicDG::assemble_kdv_flux(const Vector<double> &u, Vector<double> &N) const
  {
    if (N.size() != n_dofs())
      N.reinit(n_dofs());
    else
      N = 0.;

    // -int_K 3 u^2 phi_i'.
    const auto cell_worker = [&u](const Iterator &cell, ScratchData &scratch, VectorCopyData &copy) {
      FEValues<1> &fe_values = scratch.fe_values;
      fe_values.reinit(cell);
      fe_values.get_function_values(u, scratch.values);
      const unsigned int n = fe_values.get_fe().n_dofs_per_cell();
      copy.cell_vector.reinit(n);
      for (const unsigned int q : fe_values.quadrature_point_indices())
        {
          const double flux = 3.0 * scratch.values[q] * scratch.values[q] * fe_values.JxW(q);
          for (unsigned int i = 0; i < n; ++i)
            copy.cell_vector(i) -= flux * fe_values.shape_grad(i, q)[0];
        }
      copy.local_dof_indices.resize(n);
      cell->get_dof_indices(copy.local_dof_indices);
      copy.faces.clear();
    };

    // fhat(u^-, u^+) [phi_i] with fhat = (u^-)^2 + u^- u^+ + (u^+)^2.
    const auto face_worker = [&u](const Iterator     &cell,
                                  const unsigned int  f,
                                  const unsigned int  sf,
                                  const Iterator     &ncell,
                                  const unsigned int  nf,
                                  const unsigned int  nsf,
                                  ScratchData        &scratch,
                                  VectorCopyData     &copy) {
      FEInterfaceValues<1> &fe_iv = scratch.fe_interface_values;
      fe_iv.reinit(cell, f, sf, ncell, nf, nsf);
      fe_iv.get_fe_face_values(0).get_function_values(u, scratch.face_here);
      fe_iv.get_fe_face_values(1).get_function_values(u, scratch.face_there);
      const bool   left    = here_is_left(fe_iv);
      const double u_minus = left ? scratch.face_here[0] : scratch.face_there[0];
      const double u_plus  = left ? scratch.face_there[0] : scratch.face_here[0];
      const double fhat    = u_minus * u_minus + u_minus * u_plus + u_plus * u_plus;

      const unsigned int n    = fe_iv.n_current_interface_dofs();
      FaceVector        &face = copy.faces.emplace_back();
      face.joint_dof_indices  = fe_iv.get_interface_dof_indices();
      face.values.reinit(n);
      for (unsigned int i = 0; i < n; ++i)
        face.values(i) =
          fhat * (fe_iv.shape_value(left, i, 0) - fe_iv.shape_value(!left, i, 0)) * fe_iv.JxW(0);
    };

    const auto copier = [&N](const VectorCopyData &copy) {
      N.add(copy.local_dof_indices, copy.cell_vector);
      for (const auto &face : copy.faces)
        N.add(face.joint_dof_indices, face.values);
    };

    // The integrand 3 u^2 phi_i' has degree 3n - 1; 2n + 1 Gauss points integrate it exactly.
    ScratchData    scratch(mapping,
                        *fe,
                        QGauss<1>(2 * degree + 1),
                        update_values | update_gradients | update_JxW_values,
                        update_values | update_JxW_values | update_normal_vectors);
    VectorCopyData copy;
    MeshWorker::mesh_loop(dof_handler.begin_active(),
                          dof_handler.end(),
                          cell_worker,
                          copier,
                          scratch,
                          copy,
                          MeshWorker::assemble_own_cells | MeshWorker::assemble_boundary_faces |
                            MeshWorker::assemble_own_interior_faces_once,
                          no_boundary_faces<VectorCopyData>,
                          face_worker);
  }

  void
  PeriodicDG::apply_inverse_mass(const Vector<double> &src, Vector<double> &dst) const
  {
    Assert(&src != &dst, ExcMessage("apply_inverse_mass does not work in place."));
    if (dst.size() != src.size())
      dst.reinit(src.size());
    const unsigned int n = fe->n_dofs_per_cell();
    Vector<double>     local_src(n), local_dst(n);
    for (unsigned int K = 0; K < n_cells; ++K)
      {
        for (unsigned int i = 0; i < n; ++i)
          local_src(i) = src(cell_dofs[K][i]);
        inverse_mass[K].vmult(local_dst, local_src);
        for (unsigned int i = 0; i < n; ++i)
          dst(cell_dofs[K][i]) = local_dst(i);
      }
  }

  void
  PeriodicDG::project(const Function<1> &f, Vector<double> &u) const
  {
    u.reinit(n_dofs());
    const unsigned int n = fe->n_dofs_per_cell();
    FEValues<1>        fe_values(mapping,
                          *fe,
                          QGauss<1>(degree + 10),
                          update_values | update_quadrature_points | update_JxW_values);
    Vector<double>     rhs(n), coefficients(n);
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        fe_values.reinit(cell);
        rhs = 0.;
        for (const unsigned int q : fe_values.quadrature_point_indices())
          {
            const double fq = f.value(fe_values.quadrature_point(q)) * fe_values.JxW(q);
            for (unsigned int i = 0; i < n; ++i)
              rhs(i) += fq * fe_values.shape_value(i, q);
          }
        inverse_mass[cell->active_cell_index()].vmult(coefficients, rhs);
        cell->set_dof_values(coefficients, u);
      }
  }

  double
  PeriodicDG::l2_error(const Vector<double> &u, const Function<1> &exact) const
  {
    Vector<double> cellwise(n_cells);
    VectorTools::integrate_difference(
      mapping, dof_handler, u, exact, cellwise, QGauss<1>(degree + 10), VectorTools::L2_norm);
    return VectorTools::compute_global_error(triangulation, cellwise, VectorTools::L2_norm);
  }

  double
  PeriodicDG::integral(const Vector<double> &u) const
  {
    FEValues<1>         fe_values(mapping, *fe, QGauss<1>(degree + 2), update_values | update_JxW_values);
    std::vector<double> values(fe_values.n_quadrature_points);
    double              sum = 0.;
    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        fe_values.reinit(cell);
        fe_values.get_function_values(u, values);
        for (const unsigned int q : fe_values.quadrature_point_indices())
          sum += values[q] * fe_values.JxW(q);
      }
    return sum;
  }

  double
  PeriodicDG::l2_norm(const Vector<double> &u) const
  {
    return std::sqrt(mass_matrix.matrix_norm_square(u));
  }

  CellMatrices
  PeriodicDG::first_cell_matrices() const
  {
    const unsigned int n    = fe->n_dofs_per_cell();
    const auto         cell = dof_handler.begin_active();
    CellMatrices       cm;

    FEValues<1> fe_values(mapping,
                          *fe,
                          QGauss<1>(degree + 2),
                          update_values | update_gradients | update_JxW_values);
    fe_values.reinit(cell);
    local_mass(fe_values, cm.mass);
    local_cell_term(fe_values, cm.cell_term);

    FEFaceValues<1> fe_face(mapping, *fe, QGauss<0>(1), update_values);
    cm.rho.reinit(n);
    cm.ell.reinit(n);
    fe_face.reinit(cell, 1);
    for (unsigned int i = 0; i < n; ++i)
      cm.rho(i) = fe_face.shape_value(i, 0);
    fe_face.reinit(cell, 0);
    for (unsigned int i = 0; i < n; ++i)
      cm.ell(i) = fe_face.shape_value(i, 0);
    return cm;
  }

  double
  PeriodicDG::block_structure_defect(const double                delta,
                                     const SparseMatrix<double> &G,
                                     const CellMatrices         &cm) const
  {
    const unsigned int n       = fe->n_dofs_per_cell();
    double             defect  = 0.;
    double             largest = 0.;
    for (unsigned int K = 0; K < n_cells; ++K)
      for (unsigned int i = 0; i < n; ++i)
        {
          const auto row = cell_dofs[K][i];
          for (unsigned int j = 0; j < n; ++j)
            {
              const double own = cm.cell_term(i, j) + (1.0 - delta) * cm.rho(i) * cm.rho(j) -
                                 delta * cm.ell(i) * cm.ell(j);
              const double right = delta * cm.rho(i) * cm.ell(j);
              const double left  = -(1.0 - delta) * cm.ell(i) * cm.rho(j);
              defect = std::max({defect,
                                 std::abs(G.el(row, cell_dofs[K][j]) - own),
                                 std::abs(G.el(row, right_dofs[K][j]) - right),
                                 std::abs(G.el(row, left_dofs[K][j]) - left)});
            }
          // Entries outside the three blocks of the block row must vanish.
          double row_sum = 0., block_sum = 0.;
          for (auto it = G.begin(row); it != G.end(row); ++it)
            {
              row_sum += std::abs(it->value());
              largest = std::max(largest, std::abs(it->value()));
            }
          for (const auto *columns : {&cell_dofs[K], &left_dofs[K], &right_dofs[K]})
            for (const auto c : *columns)
              block_sum += std::abs(G.el(row, c));
          defect = std::max(defect, std::abs(row_sum - block_sum));
        }
    return defect / largest;
  }

  // ------------------------------------------------------------------------------------------
  // AiryOperator and ShiftedSolver
  // ------------------------------------------------------------------------------------------

  AiryOperator::AiryOperator(const PeriodicDG &space, const Traces &traces)
  {
    space.derivative_matrix(traces.alpha, D_alpha);
    space.derivative_matrix(traces.beta, D_beta);
    space.derivative_matrix(traces.gamma, D_gamma);
    // SparseMatrix::mmult rebuilds the sparsity pattern of the product into the pattern the
    // result matrix is attached to.
    D_beta_gamma.reinit(pattern_beta_gamma);
    D_beta.mmult(D_beta_gamma, D_gamma);
    L.reinit(pattern_L);
    D_alpha.mmult(L, D_beta_gamma);
  }

  ShiftedSolver::ShiftedSolver(const SparseMatrix<double> &L)
    : L(L)
    , c(std::numeric_limits<double>::quiet_NaN())
    , count(0)
  {
    A.reinit(L.get_sparsity_pattern());
  }

  void
  ShiftedSolver::prepare(const double new_c)
  {
    // A shift that differs from the factorised one by round-off only reuses the factorisation:
    // ARKODE shortens the step that ends on an output time by the round-off accumulated in the
    // time variable (below 1e-10 relative), and the iterative refinement of the KdV linear solver
    // reduces the effect of a relative difference d to the order of d^2.
    if (count > 0 && std::abs(new_c - c) <= 1e-9 * std::abs(c))
      return;
    A.copy_from(L);
    A *= new_c;
    for (unsigned int i = 0; i < A.m(); ++i)
      A.diag_element(i) += 1.0;
    umfpack.factorize(A);
    c = new_c;
    ++count;
  }

  void
  ShiftedSolver::solve(const Vector<double> &b, Vector<double> &x) const
  {
    umfpack.vmult(x, b);
  }

  // ------------------------------------------------------------------------------------------
  // Exact solutions
  // ------------------------------------------------------------------------------------------

  AirySine::AirySine(const double length)
    : Function<1>()
    , k(2.0 * numbers::PI / length)
  {}

  double
  AirySine::value(const Point<1> &p, const unsigned int) const
  {
    return std::sin(k * p[0] + k * k * k * get_time());
  }

  AiryGaussian::AiryGaussian(const double length, const double x0, const double sigma)
    : Function<1>()
    , length(length)
    , x0(x0)
  {
    // Keep the modes with c_j / c_0 > 1e-20: k_j sigma / 2 < sqrt(20 ln 10).
    const double       k1     = 2.0 * numbers::PI / length;
    const double       k_max  = 2.0 * std::sqrt(20.0 * std::log(10.0)) / sigma;
    const unsigned int n_mode = static_cast<unsigned int>(std::ceil(k_max / k1)) + 2;
    for (unsigned int j = 0; j <= n_mode; ++j)
      {
        const double kj = j * k1;
        wavenumber.push_back(kj);
        coefficient.push_back(sigma * std::sqrt(numbers::PI) / length *
                              std::exp(-0.25 * kj * kj * sigma * sigma));
      }
  }

  double
  AiryGaussian::value(const Point<1> &p, const unsigned int) const
  {
    const double t   = get_time();
    double       sum = coefficient[0];
    for (unsigned int j = 1; j < wavenumber.size(); ++j)
      {
        const double kj = wavenumber[j];
        sum += 2.0 * coefficient[j] * std::cos(kj * (p[0] - x0) + kj * kj * kj * t);
      }
    return sum;
  }

  KdVSoliton::KdVSoliton(const double length, const double speed, const double x0)
    : Function<1>()
    , length(length)
    , speed(speed)
    , x0(x0)
  {}

  double
  KdVSoliton::value(const Point<1> &p, const unsigned int) const
  {
    double xi = p[0] - speed * get_time() - x0;
    xi -= length * std::floor(xi / length + 0.5);
    const double a   = 0.5 * std::sqrt(speed);
    double       sum = 0.;
    for (int j = -2; j <= 2; ++j)
      {
        const double s = 1.0 / std::cosh(a * (xi - j * length));
        sum += 0.5 * speed * s * s;
      }
    return sum;
  }
} // namespace LDG1D
