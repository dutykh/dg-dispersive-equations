// Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
//
// airy.cc: time integration of the periodic Airy problem u_t + u_xxx = 0 on [0, 2 pi), written as
// the linear system u_t = -L u, L = D_alpha D_beta D_gamma, and L2 errors against exact solutions.
//
// Two A-stable implicit integrators are used, both with UMFPACK factorisations computed once:
//   Crank-Nicolson (order 2):   (I + dt/2 L) u^{k+1} = (I - dt/2 L) u^k;
//   two-stage Gauss method (order 4), with the Butcher matrix
//     a = [[1/4, 1/4 - sqrt(3)/6], [1/4 + sqrt(3)/6, 1/4]], b = [1/2, 1/2]:
//     stages K_s = -L (u^k + dt sum_r a_{sr} K_r), solved as one 2N x 2N sparse system,
//     u^{k+1} = u^k + dt (K_1 + K_2) / 2.
// Both preserve the quadratic invariant u^T M u when L is skew-adjoint in the M inner product
// (the conservative traces beta = 1/2, alpha + gamma = 1), so that norm drifts measure the
// dissipation of the space discretisation only.
//
// Studies:
//   space: u0 = sin(x), T = 1, and the periodised Gaussian u0 = sum_j exp(-(x - pi - 2 pi j)^2),
//          T = 1, both with the Gauss method at a step small enough for its error to be negligible;
//          n = 1, ..., 4, the four trace triples, m doubling;
//   time:  u0 = sin(x), n = 4, m = 128, traces (1, 1, 0), both integrators, dt halving.
// Output: results/dealii_airy_errors.csv and results/dealii_airy_time_order.csv.

#include "ldg1d.h"

#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace LDG1D
{
  namespace
  {
    class CrankNicolson
    {
    public:
      CrankNicolson(const SparseMatrix<double> &L, const double dt)
        : L(L)
        , dt(dt)
        , solver(L)
        , Lu(L.m())
        , rhs(L.m())
      {
        solver.prepare(0.5 * dt);
      }

      void
      step(Vector<double> &u)
      {
        L.vmult(Lu, u);
        rhs = u;
        rhs.add(-0.5 * dt, Lu);
        solver.solve(rhs, u);
      }

    private:
      const SparseMatrix<double> &L;
      const double                dt;
      ShiftedSolver               solver;
      Vector<double>              Lu, rhs;
    };

    class GaussTwoStage
    {
    public:
      GaussTwoStage(const SparseMatrix<double> &L, const double dt)
        : L(L)
        , dt(dt)
        , N(L.m())
        , Lu(N)
        , rhs(2 * N)
        , stages(2 * N)
      {
        const double s3 = std::sqrt(3.0);
        const double a[2][2] = {{0.25, 0.25 - s3 / 6.0}, {0.25 + s3 / 6.0, 0.25}};

        DynamicSparsityPattern dsp(2 * N, 2 * N);
        for (unsigned int i = 0; i < N; ++i)
          {
            for (auto it = L.begin(i); it != L.end(i); ++it)
              for (unsigned int s = 0; s < 2; ++s)
                for (unsigned int r = 0; r < 2; ++r)
                  dsp.add(s * N + i, r * N + it->column());
            dsp.add(i, i);
            dsp.add(N + i, N + i);
          }
        pattern.copy_from(dsp);
        system.reinit(pattern);
        for (unsigned int i = 0; i < N; ++i)
          {
            for (auto it = L.begin(i); it != L.end(i); ++it)
              for (unsigned int s = 0; s < 2; ++s)
                for (unsigned int r = 0; r < 2; ++r)
                  system.add(s * N + i, r * N + it->column(), dt * a[s][r] * it->value());
            system.add(i, i, 1.0);
            system.add(N + i, N + i, 1.0);
          }
        solver.factorize(system);
      }

      void
      step(Vector<double> &u)
      {
        L.vmult(Lu, u);
        for (unsigned int i = 0; i < N; ++i)
          rhs(i) = rhs(N + i) = -Lu(i);
        solver.vmult(stages, rhs);
        for (unsigned int i = 0; i < N; ++i)
          u(i) += 0.5 * dt * (stages(i) + stages(N + i));
      }

    private:
      const SparseMatrix<double> &L;
      const double                dt;
      const unsigned int          N;
      SparsityPattern             pattern;
      SparseMatrix<double>        system;
      SparseDirectUMFPACK         solver;
      Vector<double>              Lu, rhs, stages;
    };

    enum class Integrator
    {
      crank_nicolson,
      gauss
    };

    std::string
    integrator_name(const Integrator integrator)
    {
      return integrator == Integrator::gauss ? "gauss2" : "crank_nicolson";
    }

    struct AiryResult
    {
      double error;
      double mass_change;
      double norm_change;
    };

    AiryResult
    integrate(const PeriodicDG   &space,
              const AiryOperator &op,
              Function<1>        &exact,
              const Integrator    integrator,
              const double        final_time,
              const unsigned int  n_steps)
    {
      exact.set_time(0.);
      Vector<double> u;
      space.project(exact, u);
      const double mass0 = space.integral(u);
      const double norm0 = space.l2_norm(u);
      const double dt    = final_time / n_steps;
      if (integrator == Integrator::gauss)
        {
          GaussTwoStage method(op.matrix(), dt);
          for (unsigned int k = 0; k < n_steps; ++k)
            method.step(u);
        }
      else
        {
          CrankNicolson method(op.matrix(), dt);
          for (unsigned int k = 0; k < n_steps; ++k)
            method.step(u);
        }
      exact.set_time(final_time);
      return {space.l2_error(u, exact), space.integral(u) - mass0, space.l2_norm(u) / norm0 - 1.0};
    }
  } // namespace

  int
  run_airy(const RunOptions &options)
  {
    std::cout << "\n=== Airy equation: time integration and errors against the exact solutions\n";
    const auto   start  = std::chrono::steady_clock::now();
    const double length = 2.0 * numbers::PI;
    unsigned int failures = 0;

    const std::vector<Traces> trace_sets{{1., 1., 0.}, {0.5, 0.5, 0.5}, {0.75, 0.75, 0.25}, {1., 0., 1.}};

    // --- spatial convergence ----------------------------------------------------------------
    struct Datum
    {
      std::string               name;
      double                    final_time;
      unsigned int              n_steps;
      std::vector<unsigned int> meshes;
    };
    std::vector<Datum> data{{"sine", 1.0, 1000, {8, 16, 32, 64}},
                            {"gaussian", 1.0, 10000, {16, 32, 64, 128}}};
    if (options.quick)
      {
        data[0].meshes = {8, 16, 32};
        data[1]        = {"gaussian", 0.1, 1000, {16, 32, 64}};
      }

    std::ofstream out = open_csv(options, "dealii_airy_errors.csv");
    out << "# Airy equation u_t + u_xxx = 0 on [0, 2 pi), periodic; deal.II LDG with traces (alpha, beta, gamma),\n"
        << "# FE_DGQLegendre(n), m cells; two-stage Gauss method with dt = T / steps and UMFPACK.\n"
        << "# sine: u0 = sin(x), exact u = sin(x + t). gaussian: u0 = sum_j exp(-(x - pi - 2 pi j)^2), exact solution\n"
        << "# by its Fourier series. l2_error = ||u_h(T) - u(T)||; rate = log2 of the error ratio between m/2 and m;\n"
        << "# mass_change = int u_h(T) - int u_h(0); l2_norm_rel_change = ||u_h(T)|| / ||u_h(0)|| - 1.\n"
        << "datum,integrator,n,alpha,beta,gamma,m,h,dt,steps,T,l2_error,rate,mass_change,l2_norm_rel_change\n";

    std::cout << "  datum      n  traces              m      l2 error    rate   mass change  norm change\n";
    for (const Datum &datum : data)
      for (unsigned int n = 1; n <= 4; ++n)
        for (const Traces &traces : trace_sets)
          {
            double previous = 0.;
            for (const unsigned int m : datum.meshes)
              {
                const PeriodicDG             space(n, m, length);
                const AiryOperator           op(space, traces);
                std::unique_ptr<Function<1>> exact;
                if (datum.name == "sine")
                  exact = std::make_unique<AirySine>(length);
                else
                  exact = std::make_unique<AiryGaussian>(length, numbers::PI, 1.0);
                const AiryResult r =
                  integrate(space, op, *exact, Integrator::gauss, datum.final_time, datum.n_steps);
                const double rate = previous > 0. ? std::log2(previous / r.error) : 0.;

                out << datum.name << ",gauss2," << n << ',' << fmt(traces.alpha) << ',' << fmt(traces.beta)
                    << ',' << fmt(traces.gamma) << ',' << m << ',' << fmt(space.h) << ','
                    << fmt(datum.final_time / datum.n_steps) << ',' << datum.n_steps << ','
                    << fmt(datum.final_time) << ',' << fmt(r.error) << ','
                    << (previous > 0. ? fmt(rate) : std::string()) << ',' << fmt(r.mass_change) << ','
                    << fmt(r.norm_change) << '\n';
                std::cout << "  " << std::left << std::setw(9) << datum.name << std::right << std::setw(3) << n
                          << "  " << std::left << std::setw(18) << traces.label() << std::right << std::setw(4)
                          << m << "  " << std::scientific << std::setprecision(3) << r.error << "  "
                          << std::fixed << std::setprecision(2) << std::setw(5)
                          << (previous > 0. ? rate : 0.) << "  " << std::scientific << std::setprecision(2)
                          << std::setw(10) << r.mass_change << "  " << std::setw(10) << r.norm_change
                          << std::defaultfloat << '\n';
                previous = r.error;

                // Mass is conserved by both integrators for every trace; the L2 norm is conserved
                // exactly by the conservative traces (beta = 1/2, alpha + gamma = 1) and does not
                // grow for (1, 1, 0) (energy identity: d/dt ||u||^2 = -|[q]|^2 summed over the interfaces),
                // the Gauss method being algebraically stable. The tolerance is set above the
                // round-off, which grows like dt ||L|| ~ h^{-3} and reaches about 4e-10 on the finest
                // mesh (1e4 steps, dt ||L|| up to 1e5), and far below any defect of the scheme.
                const double round_off    = 1e-8;
                const bool   conservative = traces.beta == 0.5 && traces.alpha + traces.gamma == 1.0;
                if (std::abs(r.mass_change) > round_off)
                  {
                    ++failures;
                    std::cout << "    FAIL: mass not conserved\n";
                  }
                if (conservative && std::abs(r.norm_change) > round_off)
                  {
                    ++failures;
                    std::cout << "    FAIL: L2 norm not conserved by a conservative scheme\n";
                  }
                if (traces.alpha == 1. && traces.beta == 1. && traces.gamma == 0. && r.norm_change > round_off)
                  {
                    ++failures;
                    std::cout << "    FAIL: L2 norm grows for the dissipative scheme (1, 1, 0)\n";
                  }
              }
          }

    // --- temporal convergence ---------------------------------------------------------------
    {
      const unsigned int n = 4;
      const unsigned int m = options.quick ? 64 : 128;
      const Traces       traces{1., 1., 0.};
      const PeriodicDG   space(n, m, length);
      const AiryOperator op(space, traces);
      AirySine           exact(length);

      std::ofstream tout = open_csv(options, "dealii_airy_time_order.csv");
      tout << "# Temporal order of the integrators for u_t + u_xxx = 0, u0 = sin(x), T = 1, deal.II LDG with\n"
           << "# traces (1, 1, 0), FE_DGQLegendre(" << n << "), m = " << m
           << " cells, whose spatial error (about 1e-11) and round-off\n"
           << "# (about 3e-10 for the Gauss method at dt = 1/64, growing with dt ||L||) stay below the temporal error.\n"
           << "# rate = log2 of the error ratio between dt and dt/2.\n"
           << "datum,integrator,n,alpha,beta,gamma,m,dt,steps,T,l2_error,rate\n";
      std::cout << "  time order, n = " << n << ", m = " << m << ", traces (1, 1, 0)\n"
                << "  integrator       steps   l2 error    rate\n";
      for (const Integrator integrator : {Integrator::crank_nicolson, Integrator::gauss})
        {
          double                          previous = 0.;
          std::vector<double>             rates;
          const std::vector<unsigned int> steps_list =
            integrator == Integrator::gauss ?
              (options.quick ? std::vector<unsigned int>{2, 4, 8, 16} : std::vector<unsigned int>{2, 4, 8, 16, 32}) :
                                              std::vector<unsigned int>{10, 20, 40, 80, 160, 320, 640};
          for (const unsigned int steps : steps_list)
            {
              const AiryResult r    = integrate(space, op, exact, integrator, 1.0, steps);
              const double     rate = previous > 0. ? std::log2(previous / r.error) : 0.;
              if (previous > 0.)
                rates.push_back(rate);
              tout << "sine," << integrator_name(integrator) << ',' << n << ",1,1,0," << m << ','
                   << fmt(1.0 / steps) << ',' << steps << ",1," << fmt(r.error) << ','
                   << (previous > 0. ? fmt(rate) : std::string()) << '\n';
              std::cout << "  " << std::left << std::setw(15) << integrator_name(integrator) << std::right
                        << std::setw(6) << steps << "  " << std::scientific << std::setprecision(3) << r.error
                        << "  " << std::fixed << std::setprecision(2) << (previous > 0. ? rate : 0.)
                        << std::defaultfloat << '\n';
              previous = r.error;
            }
          const double expected = integrator == Integrator::gauss ? 4.0 : 2.0;
          if (std::abs(rates.back() - expected) > 0.15)
            {
              ++failures;
              std::cout << "    FAIL: observed temporal order " << rates.back() << ", expected " << expected
                        << '\n';
            }
        }
    }

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << "  Airy part: " << failures << " failure(s), " << std::fixed << std::setprecision(1) << seconds
              << " s\n"
              << std::defaultfloat;
    return failures;
  }
} // namespace LDG1D
