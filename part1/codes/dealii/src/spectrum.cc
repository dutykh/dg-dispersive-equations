// Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
//
// spectrum.cc: spectral cross-check of the Airy LDG operator L = D_alpha D_beta D_gamma, u_t = -L u.
//
// On a periodic mesh of m cells the assembled operator is block circulant, so its spectrum is the
// union, over the Bloch phases theta_l = 2 pi l / m (l = 0, ..., m - 1), of the spectra of the
// Bloch symbol (CONVENTIONS.md)
//   L(theta) = A_alpha(theta) A_beta(theta) A_gamma(theta),   A_delta(theta) = M_K^{-1} B_delta(theta),
//   B_delta(theta) = -D^T + rho ((1 - delta) rho^T + delta z ell^T)
//                         - ell ((1 - delta) z^{-1} rho^T + delta ell^T),   z = exp(i theta),
// where M_K, -D^T, rho and ell are the cell matrices of the assembly (the mass matrix of a cell
// of length h, the cell term, and the values of the basis functions at the right and left ends).
//
// For every degree n = 1, ..., 4, every trace triple and m = 8, 12, 16, the program computes all
// eigenvalues of the assembled global matrix (LAPACK, LAPACKFullMatrix::compute_eigenvalues) and
// all eigenvalues of the Bloch symbols (LAPACK, complex arithmetic), matches the two sets one to
// one (greedy matching on increasing distance) and records the largest distance relative to the
// spectral radius, together with the symmetric Hausdorff distance. It also verifies the block
// structure of G_delta entry by entry against the formula above (this covers the periodic
// coupling), the independence of the spectrum from the basis (Legendre against the Lagrange basis
// at the Gauss-Lobatto points), and the reference cell matrices of the conventions,
// M = diag(1/(2l + 1)), D(l, r) = 2 for r > l with r - l odd and 0 otherwise, rho = 1,
// ell(l) = (-1)^l, after rescaling the orthonormal Legendre basis of deal.II.

#include "ldg1d.h"

#include <deal.II/lac/lapack_full_matrix.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <tuple>

namespace LDG1D
{
  namespace
  {
    using Complex = std::complex<double>;

    // Dense complex p x p matrix, row major.
    struct CMatrix
    {
      explicit CMatrix(const unsigned int p)
        : p(p)
        , a(p * p, Complex(0.))
      {}
      Complex &
      operator()(const unsigned int i, const unsigned int j)
      {
        return a[i * p + j];
      }
      const Complex &
      operator()(const unsigned int i, const unsigned int j) const
      {
        return a[i * p + j];
      }
      unsigned int         p;
      std::vector<Complex> a;
    };

    CMatrix
    operator*(const CMatrix &A, const CMatrix &B)
    {
      CMatrix C(A.p);
      for (unsigned int i = 0; i < A.p; ++i)
        for (unsigned int k = 0; k < A.p; ++k)
          for (unsigned int j = 0; j < A.p; ++j)
            C(i, j) += A(i, k) * B(k, j);
      return C;
    }

    std::vector<Complex>
    eigenvalues(const CMatrix &A)
    {
      LAPACKFullMatrix<Complex> lapack(A.p, A.p);
      for (unsigned int i = 0; i < A.p; ++i)
        for (unsigned int j = 0; j < A.p; ++j)
          lapack(i, j) = A(i, j);
      lapack.compute_eigenvalues();
      std::vector<Complex> ev(A.p);
      for (unsigned int i = 0; i < A.p; ++i)
        ev[i] = lapack.eigenvalue(i);
      return ev;
    }

    std::vector<Complex>
    eigenvalues(const SparseMatrix<double> &L)
    {
      LAPACKFullMatrix<double> lapack(L.m(), L.n());
      lapack = L;
      lapack.compute_eigenvalues();
      std::vector<Complex> ev(L.m());
      for (unsigned int i = 0; i < L.m(); ++i)
        ev[i] = lapack.eigenvalue(i);
      return ev;
    }

    // A_delta(theta) = M_K^{-1} B_delta(theta).
    CMatrix
    bloch_derivative(const CellMatrices &cm, const FullMatrix<double> &mass_inverse, const double delta, const double theta)
    {
      const unsigned int p = cm.mass.m();
      const Complex      z = std::polar(1.0, theta);
      CMatrix            B(p), A(p);
      for (unsigned int l = 0; l < p; ++l)
        for (unsigned int r = 0; r < p; ++r)
          B(l, r) = cm.cell_term(l, r) +
                    cm.rho(l) * ((1.0 - delta) * cm.rho(r) + delta * z * cm.ell(r)) -
                    cm.ell(l) * ((1.0 - delta) / z * cm.rho(r) + delta * cm.ell(r));
      for (unsigned int l = 0; l < p; ++l)
        for (unsigned int k = 0; k < p; ++k)
          for (unsigned int r = 0; r < p; ++r)
            A(l, r) += mass_inverse(l, k) * B(k, r);
      return A;
    }

    // Phase theta_l = 2 pi l / m mapped to (-pi, pi].
    double
    bloch_phase(const unsigned int l, const unsigned int m)
    {
      double theta = 2.0 * numbers::PI * l / m;
      if (theta > numbers::PI + 1e-14)
        theta -= 2.0 * numbers::PI;
      return theta;
    }

    struct Match
    {
      std::vector<unsigned int> partner;  // a[i] is matched with b[partner[i]]
      double                    largest;  // max_i |a[i] - b[partner[i]]|
      double                    hausdorff; // symmetric Hausdorff distance of the two sets
    };

    Match
    match_spectra(const std::vector<Complex> &a, const std::vector<Complex> &b)
    {
      const unsigned int N = a.size();
      AssertThrow(b.size() == N, ExcMessage("The two spectra have different sizes."));
      std::vector<std::tuple<double, unsigned int, unsigned int>> pairs;
      pairs.reserve(N * N);
      for (unsigned int i = 0; i < N; ++i)
        for (unsigned int j = 0; j < N; ++j)
          pairs.emplace_back(std::abs(a[i] - b[j]), i, j);
      std::sort(pairs.begin(), pairs.end());

      Match             match{std::vector<unsigned int>(N, numbers::invalid_unsigned_int), 0., 0.};
      std::vector<bool> used_a(N, false), used_b(N, false);
      unsigned int      n_matched = 0;
      for (const auto &[d, i, j] : pairs)
        if (!used_a[i] && !used_b[j])
          {
            used_a[i] = used_b[j] = true;
            match.partner[i]      = j;
            match.largest         = std::max(match.largest, d);
            if (++n_matched == N)
              break;
          }

      for (unsigned int i = 0; i < N; ++i)
        {
          double da = std::numeric_limits<double>::max(), db = da;
          for (unsigned int j = 0; j < N; ++j)
            {
              da = std::min(da, std::abs(a[i] - b[j]));
              db = std::min(db, std::abs(b[i] - a[j]));
            }
          match.hausdorff = std::max({match.hausdorff, da, db});
        }
      return match;
    }

    // Reference cell matrices in the basis of the conventions, phi_l(xi) = P_l(2 xi - 1) on [0, 1],
    // from the orthonormal Legendre basis psi_l of deal.II: phi_l = psi_l / psi_l(1).
    unsigned int
    write_cell_matrices(const RunOptions &options)
    {
      std::ofstream out = open_csv(options, "dealii_cell_matrices.csv");
      out << "# Reference cell matrices on [0, 1] in the basis phi_l(xi) = P_l(2 xi - 1) of CONVENTIONS.md,\n"
          << "# obtained from the deal.II element FE_DGQLegendre after rescaling phi_l = psi_l / psi_l(1).\n"
          << "# M(l, r) = int phi_l phi_r,  D(l, r) = int phi_l phi_r',  rho(l) = phi_l(1),  ell(l) = phi_l(0).\n"
          << "n,matrix,l,r,value,exact\n";
      unsigned int failures = 0;
      for (unsigned int n = 1; n <= 4; ++n)
        {
          const PeriodicDG   space(n, 8, 8.0); // h = 1, so the cell matrices are those of [0, 1]
          const CellMatrices cm = space.first_cell_matrices();
          const unsigned int p  = n + 1;
          double             defect = 0.;
          for (unsigned int l = 0; l < p; ++l)
            {
              const double sl = cm.rho(l);
              for (unsigned int r = 0; r < p; ++r)
                {
                  const double sr     = cm.rho(r);
                  const double M      = cm.mass(l, r) / (space.h * sl * sr);
                  const double D      = -cm.cell_term(r, l) / (sl * sr);
                  const double M_true = (l == r) ? 1.0 / (2.0 * l + 1.0) : 0.0;
                  const double D_true = (r > l && (r - l) % 2 == 1) ? 2.0 : 0.0;
                  out << n << ",M," << l << ',' << r << ',' << fmt(M) << ',' << fmt(M_true) << '\n';
                  out << n << ",D," << l << ',' << r << ',' << fmt(D) << ',' << fmt(D_true) << '\n';
                  defect = std::max({defect, std::abs(M - M_true), std::abs(D - D_true)});
                }
              const double rho      = cm.rho(l) / sl;
              const double ell      = cm.ell(l) / sl;
              const double ell_true = (l % 2 == 0) ? 1.0 : -1.0;
              out << n << ",rho," << l << ",0," << fmt(rho) << ",1\n";
              out << n << ",ell," << l << ",0," << fmt(ell) << ',' << fmt(ell_true) << '\n';
              defect = std::max(defect, std::abs(ell - ell_true));
            }
          const bool pass = defect < 1e-12;
          failures += pass ? 0 : 1;
          std::cout << "  cell matrices, n = " << n << ": largest deviation from the conventions "
                    << std::scientific << std::setprecision(2) << defect << (pass ? "  PASS" : "  FAIL")
                    << std::defaultfloat << '\n';
        }
      return failures;
    }
  } // namespace

  int
  run_spectrum(const RunOptions &options)
  {
    std::cout << "\n=== Spectral cross-check: global LDG operator against its Bloch symbol\n";
    unsigned int failures = write_cell_matrices(options);

    const double                    length = 2.0 * numbers::PI;
    const double                    tolerance = 1e-10;
    const std::vector<Traces>       trace_sets{{1., 1., 0.}, {0.5, 0.5, 0.5}, {0.75, 0.75, 0.25}, {1., 0., 1.}};
    const std::vector<unsigned int> mesh_sizes{8, 12, 16};

    std::ofstream summary = open_csv(options, "dealii_spectrum_check.csv");
    summary << "# Spectral cross-check of the deal.II LDG Airy operator L = D_alpha D_beta D_gamma (u_t = -L u)\n"
            << "# on [0, 2 pi) with m cells, FE_DGQLegendre(n). rel_* are relative to the spectral radius.\n"
            << "# max_rel_dist: largest distance of a one-to-one matching between the eigenvalues of the global\n"
            << "# matrix and those of the Bloch symbols at theta = 2 pi l / m; hausdorff_rel: Hausdorff distance;\n"
            << "# block_defect: largest deviation of G_delta from its block-circulant formula (relative to max |G|);\n"
            << "# lobatto_rel_dist: distance to the global spectrum computed in the Gauss-Lobatto Lagrange basis;\n"
            << "# min_re_lambda_rel: min Re(lambda) / rho (stability requires a non-negative Re(lambda));\n"
            << "# n_stationary: eigenvalues with |lambda| < 1e-8 rho.\n"
            << "n,m,alpha,beta,gamma,N,spectral_radius,max_abs_dist,max_rel_dist,hausdorff_rel,block_defect,"
               "lobatto_rel_dist,min_re_lambda_rel,n_stationary,pass\n";

    std::cout << "   n   m  traces              N   rho(L)      match_rel   hausdorff   block       lobatto     "
                 "minRe/rho   n0\n";
    for (unsigned int n = 1; n <= 4; ++n)
      for (const Traces &traces : trace_sets)
        for (const unsigned int m : mesh_sizes)
          {
            const PeriodicDG   space(n, m, length, Basis::legendre);
            const AiryOperator op(space, traces);
            const auto         global = eigenvalues(op.matrix());
            const unsigned int N      = global.size();

            // Bloch spectra from the cell matrices.
            const CellMatrices   cm = space.first_cell_matrices();
            FullMatrix<double>   mass_inverse(n + 1, n + 1);
            mass_inverse.invert(cm.mass);
            std::vector<Complex>      bloch;
            std::vector<unsigned int> bloch_phase_index;
            for (unsigned int l = 0; l < m; ++l)
              {
                const double theta = bloch_phase(l, m);
                const CMatrix Lt   = bloch_derivative(cm, mass_inverse, traces.alpha, theta) *
                                   bloch_derivative(cm, mass_inverse, traces.beta, theta) *
                                   bloch_derivative(cm, mass_inverse, traces.gamma, theta);
                for (const Complex &ev : eigenvalues(Lt))
                  {
                    bloch.push_back(ev);
                    bloch_phase_index.push_back(l);
                  }
              }
            const Match match = match_spectra(global, bloch);

            double radius = 0., min_re = std::numeric_limits<double>::max();
            for (const Complex &ev : global)
              {
                radius = std::max(radius, std::abs(ev));
                min_re = std::min(min_re, ev.real());
              }
            unsigned int n_stationary = 0;
            for (const Complex &ev : global)
              if (std::abs(ev) < 1e-8 * radius)
                ++n_stationary;

            // Block structure of G_delta for each of the three traces.
            double block_defect = 0.;
            for (const double delta : {traces.alpha, traces.beta, traces.gamma})
              {
                SparseMatrix<double> G(space.flux_pattern);
                space.assemble_derivative_form(delta, G);
                block_defect = std::max(block_defect, space.block_structure_defect(delta, G, cm));
              }

            // Basis independence.
            const PeriodicDG   lobatto(n, m, length, Basis::lobatto);
            const AiryOperator op_lobatto(lobatto, traces);
            const Match        match_lobatto = match_spectra(global, eigenvalues(op_lobatto.matrix()));

            const double rel       = match.largest / radius;
            const double haus      = match.hausdorff / radius;
            const double lob       = match_lobatto.largest / radius;
            const bool   pass      = rel < tolerance && haus < tolerance && lob < tolerance && block_defect < 1e-13;
            failures += pass ? 0 : 1;

            summary << n << ',' << m << ',' << fmt(traces.alpha) << ',' << fmt(traces.beta) << ','
                    << fmt(traces.gamma) << ',' << N << ',' << fmt(radius) << ',' << fmt(match.largest) << ','
                    << fmt(rel) << ',' << fmt(haus) << ',' << fmt(block_defect) << ',' << fmt(lob) << ','
                    << fmt(min_re / radius) << ',' << n_stationary << ',' << (pass ? "yes" : "no") << '\n';

            std::cout << std::setw(4) << n << std::setw(4) << m << "  " << std::left << std::setw(18)
                      << traces.label() << std::right << std::setw(4) << N << std::scientific
                      << std::setprecision(3) << "  " << radius << "  " << rel << "  " << haus << "  "
                      << block_defect << "  " << lob << "  " << std::setw(10) << min_re / radius << "  "
                      << n_stationary << (pass ? "  PASS" : "  FAIL") << std::defaultfloat << '\n';

            // The two spectra, matched, ordered by Bloch phase, then by imaginary part.
            std::vector<unsigned int> order(N);
            for (unsigned int i = 0; i < N; ++i)
              order[i] = i;
            const auto key = [&](const unsigned int i) {
              const unsigned int j = match.partner[i];
              return std::make_tuple(bloch_phase_index[j], bloch[j].imag(), bloch[j].real());
            };
            std::sort(order.begin(), order.end(), [&](const unsigned int a, const unsigned int b) {
              return key(a) < key(b);
            });

            std::ofstream out = open_csv(options,
                                         "dealii_spectrum_n" + std::to_string(n) + "_m" + std::to_string(m) +
                                           "_" + traces.tag() + ".csv");
            out << "# Eigenvalues lambda of the deal.II LDG Airy operator L = D_alpha D_beta D_gamma, u_t = -L u,\n"
                << "# for u_t + u_xxx = 0 on [0, L) with m periodic cells; omega = -i lambda (exact: omega = -k^3).\n"
                << "# n = " << n << ", m = " << m << ", L = " << fmt(length) << ", h = " << fmt(space.h)
                << ", (alpha, beta, gamma) = " << traces.label() << ", basis " << basis_name(Basis::legendre) << ".\n"
                << "# Each global eigenvalue is matched with an eigenvalue of the Bloch symbol L(theta), theta = kh,\n"
                << "# at the phase theta_l = 2 pi l / m mapped to (-pi, pi]; k = theta / h.\n"
                << "l,theta,k,re_lambda,im_lambda,re_omega,im_omega,re_lambda_bloch,im_lambda_bloch,abs_diff\n";
            for (const unsigned int i : order)
              {
                const unsigned int j     = match.partner[i];
                const double       theta = bloch_phase(bloch_phase_index[j], m);
                out << bloch_phase_index[j] << ',' << fmt(theta) << ',' << fmt(theta / space.h) << ','
                    << fmt(global[i].real()) << ',' << fmt(global[i].imag()) << ',' << fmt(global[i].imag())
                    << ',' << fmt(-global[i].real()) << ',' << fmt(bloch[j].real()) << ','
                    << fmt(bloch[j].imag()) << ',' << fmt(std::abs(global[i] - bloch[j])) << '\n';
              }
          }
    std::cout << "  spectral cross-check: " << failures << " failure(s)\n";
    return failures;
  }
} // namespace LDG1D
