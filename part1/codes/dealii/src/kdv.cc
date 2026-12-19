// Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
//
// kdv.cc: the KdV equation u_t + 6 u u_x + u_xxx = 0 on the periodic interval [0, 40), started
// from the solitary wave u0 = (c/2) sech^2((sqrt(c)/2)(x - x0)), c = 1, x0 = 20, and followed for
// one passage around the domain (T = 40), when the wave is back at its initial position.
//
// The LDG semi-discretisation reads M u_t = -G_alpha p - N(u), p = D_beta q, q = D_gamma u, with
// the energy-conservative trace fhat = (u^-)^2 + u^- u^+ + (u^+)^2 of f(u) = 3 u^2 in N(u). It is
// integrated by SUNDIALS ARKODE through deal.II's SUNDIALS::ARKode, with the additive Runge-Kutta
// (IMEX) pair ARK4(3)6L[2]SA of Kennedy and Carpenter (order 4):
//   implicit part  f_I(u) = -L u,           L = D_alpha D_beta D_gamma (linear, time independent);
//   explicit part  f_E(u) = -M^{-1} N(u).
// Each implicit stage requires the solution of (I + gamma L) x = b, gamma = dt a_ii supplied by
// ARKODE. These systems are solved directly: the preconditioner callbacks receive gamma, the
// matrix I + gamma L is factorised by UMFPACK whenever gamma changes by more than a relative 1e-9,
// and the custom linear solver applies this inverse followed by one step of iterative refinement
// against the operator passed by ARKODE.
//
// Two kinds of runs are made.
//   Fixed step (the main runs, T = 40): dt = 0.5 / ceil(0.5 / dt_max), dt_max = 0.2 h / (2n + 1),
//   a CFL condition for the explicit flux term (|f'(u)| = 6|u| ⩽ 3), the output interval 0.5
//   being a multiple of dt. The L-stable implicit stages damp the stiff dispersive modes that the
//   step does not resolve (|lambda dt| >> 1, spurious branches and the far tail of the physical
//   branch); for the conservative traces this damping and the round-off are the only sources of
//   L2-norm drift.
//   Adaptive (short control runs, T = 5, rtol = 1e-9, atol = 1e-11): the error controller then
//   resolves the stiff modes as well, so these runs integrate the semi-discrete system itself and
//   show its invariants: the L2 norm is conserved for (1/2, 1/2, 1/2) and decays for (1, 1, 0).
//
// The reference solution is the solitary wave periodised over its images x0 + j L. On the domain
// of length 40 the images differ from the periodic travelling wave by terms of the order of
// exp(-L sqrt(c) / 2), about 2e-9, which bounds the error that can be resolved.
//
// Output: results/dealii_kdv_n<n>_m<m>_<traces>_<stepping>.csv (error and invariants in time) and
// results/dealii_kdv_summary.csv.

#include "ldg1d.h"

#include <deal.II/sundials/arkode.h>

#include <arkode/arkode.h>
#include <arkode/arkode_arkstep.h>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace LDG1D
{
  namespace
  {
    // Time stepping of one run: a fixed step dt, or adaptive steps with tolerances rtol, atol.
    struct Stepping
    {
      bool   adaptive;
      double dt;
      double rtol;
      double atol;

      std::string
      tag() const
      {
        return adaptive ? "adaptive" : "fixed";
      }

      std::string
      describe() const
      {
        std::ostringstream s;
        if (adaptive)
          s << "adaptive steps, rtol = " << rtol << ", atol = " << atol;
        else
          s << "fixed step dt = " << fmt(dt);
        return s.str();
      }
    };

    struct KdVResult
    {
      double       final_error      = 0.;
      double       max_error        = 0.;
      double       max_mass_drift   = 0.;
      double       max_norm_drift   = 0.;
      double       final_norm_drift = 0.;
      long int     steps = 0, attempts = 0, error_test_fails = 0, rhs_explicit = 0, rhs_implicit = 0,
               prec_solves = 0;
      unsigned int factorizations = 0;
      double       seconds        = 0.;
    };

    KdVResult
    run_case(const RunOptions  &options,
             const unsigned int n,
             const unsigned int m,
             const Traces      &traces,
             const double       final_time,
             const double       output_interval,
             const Stepping    &stepping)
    {
      const auto   start  = std::chrono::steady_clock::now();
      const double length = 40.0, speed = 1.0, x0 = 20.0;

      const PeriodicDG            space(n, m, length);
      const AiryOperator          op(space, traces);
      const SparseMatrix<double> &L = op.matrix();
      ShiftedSolver               shifted(L);
      KdVSoliton                  exact(length, speed, x0);

      Vector<double> u;
      exact.set_time(0.);
      space.project(exact, u);
      const double   mass0 = space.integral(u);
      const double   norm0 = space.l2_norm(u);
      Vector<double> flux(u.size());

      // final_time of AdditionalData is the first output time: ARKODE then stops exactly there,
      // and every later call of solve_ode_incrementally() sets the next output time as its stop
      // time, so that no output is an interpolated value.
      SUNDIALS::ARKode<Vector<double>>::AdditionalData data(
        0.0,                                       // initial time
        output_interval,                           // first stop time
        stepping.adaptive ? 1e-4 : stepping.dt,    // initial step
        output_interval,                           // output period
        1e-12,                                     // minimum step
        4,                                         // order of the method
        10,                                        // nonlinear iterations (one is used)
        true,                                      // f_I is linear
        true,                                      // and time independent
        true,                                      // identity mass
        3,                                         // Anderson subspace (unused)
        stepping.adaptive ? stepping.atol : 1e-10, // tolerances (unused with a fixed step)
        stepping.adaptive ? stepping.rtol : 1e-8);
      SUNDIALS::ARKode<Vector<double>> ode(data);

      ode.explicit_function = [&](const double, const Vector<double> &y, Vector<double> &f) {
        space.assemble_kdv_flux(y, flux);
        space.apply_inverse_mass(flux, f);
        f *= -1.0;
      };
      ode.implicit_function = [&](const double, const Vector<double> &y, Vector<double> &f) {
        L.vmult(f, y);
        f *= -1.0;
      };
      ode.jacobian_times_vector = [&](const Vector<double> &v,
                                      Vector<double>       &Jv,
                                      const double,
                                      const Vector<double> &,
                                      const Vector<double> &) {
        L.vmult(Jv, v);
        Jv *= -1.0;
      };
      ode.jacobian_preconditioner_setup = [&](const double,
                                              const Vector<double> &,
                                              const Vector<double> &,
                                              const int,
                                              int         &jcur,
                                              const double gamma) {
        const unsigned int before = shifted.n_factorizations();
        shifted.prepare(gamma);
        jcur = shifted.n_factorizations() > before ? 1 : 0;
      };
      ode.jacobian_preconditioner_solve = [&](const double,
                                              const Vector<double> &,
                                              const Vector<double> &,
                                              const Vector<double> &r,
                                              Vector<double>       &z,
                                              const double          gamma,
                                              const double,
                                              const int) {
        shifted.prepare(gamma);
        shifted.solve(r, z);
      };
      ode.solve_linearized_system = [&](SUNDIALS::SundialsOperator<Vector<double>>       &A,
                                        SUNDIALS::SundialsPreconditioner<Vector<double>> &P,
                                        Vector<double>                                   &x,
                                        const Vector<double>                             &b,
                                        const double) {
        P.vmult(x, b);
        Vector<double> residual(b.size()), correction(b.size());
        A.vmult(residual, x);
        residual.sadd(-1.0, 1.0, b);
        P.vmult(correction, residual);
        x += correction;
      };
      ode.output_step = [](const double, const Vector<double> &, const unsigned int) {};
      ode.custom_setup = [&stepping](void *arkode_mem) {
        ARKodeSetMaxNumSteps(arkode_mem, 10000000);
        ARKStepSetTableName(arkode_mem, "ARKODE_ARK436L2SA_DIRK_6_3_4", "ARKODE_ARK436L2SA_ERK_6_3_4");
        if (!stepping.adaptive)
          ARKodeSetFixedStep(arkode_mem, stepping.dt);
      };

      std::ofstream series = open_csv(options,
                                      "dealii_kdv_n" + std::to_string(n) + "_m" + std::to_string(m) + "_" +
                                        traces.tag() + "_" + stepping.tag() + ".csv");
      series << "# KdV u_t + 6 u u_x + u_xxx = 0 on [0, 40), periodic; solitary wave c = 1, x0 = 20.\n"
             << "# deal.II LDG, FE_DGQLegendre(" << n << "), m = " << m << ", h = " << fmt(space.h)
             << ", traces (alpha, beta, gamma) = " << traces.label() << ",\n"
             << "# energy-conservative flux trace (u-)^2 + u- u+ + (u+)^2; SUNDIALS ARKODE IMEX ARK4(3)6L[2]SA,\n"
             << "# " << stepping.describe() << "; implicit dispersion solved with UMFPACK.\n"
             << "# l2_error against the periodised solitary wave; mass = int u_h; l2_norm = ||u_h||;\n"
             << "# drifts are relative to t = 0 (mass0 = " << fmt(mass0) << ", l2_norm0 = " << fmt(norm0)
             << "); steps = ARKODE steps so far.\n"
             << "t,l2_error,mass,l2_norm,mass_drift,l2_norm_drift,steps\n";

      KdVResult  result;
      const auto record = [&](const double t, const long int steps) {
        exact.set_time(t);
        const double error      = space.l2_error(u, exact);
        const double mass       = space.integral(u);
        const double norm       = space.l2_norm(u);
        const double mass_drift = (mass - mass0) / mass0;
        const double norm_drift = (norm - norm0) / norm0;
        result.final_error      = error;
        result.max_error        = std::max(result.max_error, error);
        result.max_mass_drift   = std::max(result.max_mass_drift, std::abs(mass_drift));
        result.max_norm_drift   = std::max(result.max_norm_drift, std::abs(norm_drift));
        result.final_norm_drift = norm_drift;
        series << fmt(t) << ',' << fmt(error) << ',' << fmt(mass) << ',' << fmt(norm) << ','
               << fmt(mass_drift) << ',' << fmt(norm_drift) << ',' << steps << '\n';
      };

      record(0.0, 0);
      const unsigned int n_outputs = static_cast<unsigned int>(std::lround(final_time / output_interval));
      for (unsigned int k = 1; k <= n_outputs; ++k)
        {
          const double t = k * output_interval;
          ode.solve_ode_incrementally(u, t);
          long int steps = 0;
          ARKodeGetNumSteps(ode.get_arkode_memory(), &steps);
          record(t, steps);
        }

      void *mem = ode.get_arkode_memory();
      ARKodeGetNumSteps(mem, &result.steps);
      ARKodeGetNumStepAttempts(mem, &result.attempts);
      ARKodeGetNumErrTestFails(mem, &result.error_test_fails);
      ARKStepGetNumRhsEvals(mem, &result.rhs_explicit, &result.rhs_implicit);
      ARKodeGetNumPrecSolves(mem, &result.prec_solves);
      result.factorizations = shifted.n_factorizations();
      result.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      return result;
    }

    // Fixed step: the CFL bound dt_max = C h / (2n + 1), reduced so that the output interval is a
    // whole number of steps.
    Stepping
    fixed_step(const unsigned int n, const unsigned int m, const double cfl, const double output_interval)
    {
      const double dt_max = cfl * (40.0 / m) / (2.0 * n + 1.0);
      const double steps  = std::ceil(output_interval / dt_max - 1e-9);
      return {false, output_interval / steps, 0., 0.};
    }
  } // namespace

  int
  run_kdv(const RunOptions &options)
  {
    std::cout << "\n=== KdV equation: solitary wave, ARKODE IMEX, energy-conservative flux\n";
    unsigned int failures = 0;

    const double output_interval = 0.5;
    const double cfl             = 0.2;

    struct Case
    {
      unsigned int              n;
      Traces                    traces;
      std::vector<unsigned int> meshes;
      double                    final_time;
      bool                      adaptive;
    };
    std::vector<Case> cases{{1, {1., 1., 0.}, {100, 200, 400}, 40., false},
                            {2, {1., 1., 0.}, {100, 200, 400}, 40., false},
                            {3, {1., 1., 0.}, {100, 200, 400}, 40., false},
                            {2, {0.5, 0.5, 0.5}, {100, 200, 400}, 40., false},
                            {2, {1., 1., 0.}, {50}, 5., true},
                            {2, {0.5, 0.5, 0.5}, {50}, 5., true}};
    if (options.quick)
      cases = {{2, {1., 1., 0.}, {50, 100}, 5., false},
               {2, {0.5, 0.5, 0.5}, {50, 100}, 5., false},
               {2, {0.5, 0.5, 0.5}, {50}, 2., true}};

    std::ofstream summary = open_csv(options, "dealii_kdv_summary.csv");
    summary << "# KdV solitary wave c = 1 on [0, 40), periodic; deal.II LDG FE_DGQLegendre(n), m cells, energy-conservative\n"
            << "# flux trace; SUNDIALS ARKODE IMEX ARK4(3)6L[2]SA. stepping = fixed (dt = 0.5 / ceil(0.5 (2n + 1) / (" << cfl
            << " h)))\n"
            << "# or adaptive (rtol = 1e-9, atol = 1e-11). Errors against the periodised solitary wave at T; drifts relative\n"
            << "# to t = 0; rate = log2 of the final-error ratio between m/2 and m; counts from ARKODE; factorizations =\n"
            << "# UMFPACK factorisations of I + gamma L.\n"
            << "n,m,alpha,beta,gamma,h,stepping,dt,T,final_l2_error,max_l2_error,rate,max_abs_mass_drift,"
               "max_abs_l2_norm_drift,final_l2_norm_drift,steps,step_attempts,error_test_fails,rhs_explicit,"
               "rhs_implicit,prec_solves,factorizations,seconds\n";

    std::cout << "   n  traces              m  stepping  T     final error  rate   max|mass drift|  final norm drift"
                 "   steps   seconds\n";
    for (const Case &c : cases)
      {
        double previous = 0.;
        for (const unsigned int m : c.meshes)
          {
            const Stepping stepping =
              c.adaptive ? Stepping{true, 0., 1e-9, 1e-11} : fixed_step(c.n, m, cfl, output_interval);
            const KdVResult r = run_case(options, c.n, m, c.traces, c.final_time, output_interval, stepping);
            const double    rate = previous > 0. ? std::log2(previous / r.final_error) : 0.;
            summary << c.n << ',' << m << ',' << fmt(c.traces.alpha) << ',' << fmt(c.traces.beta) << ','
                    << fmt(c.traces.gamma) << ',' << fmt(40.0 / m) << ',' << stepping.tag() << ','
                    << (stepping.adaptive ? std::string() : fmt(stepping.dt)) << ',' << fmt(c.final_time) << ','
                    << fmt(r.final_error) << ',' << fmt(r.max_error) << ','
                    << (previous > 0. ? fmt(rate) : std::string()) << ',' << fmt(r.max_mass_drift) << ','
                    << fmt(r.max_norm_drift) << ',' << fmt(r.final_norm_drift) << ',' << r.steps << ','
                    << r.attempts << ',' << r.error_test_fails << ',' << r.rhs_explicit << ','
                    << r.rhs_implicit << ',' << r.prec_solves << ',' << r.factorizations << ','
                    << fmt(r.seconds) << '\n';
            std::cout << std::setw(4) << c.n << "  " << std::left << std::setw(18) << c.traces.label()
                      << std::right << std::setw(4) << m << "  " << std::left << std::setw(8) << stepping.tag()
                      << std::right << std::fixed << std::setprecision(0) << std::setw(4) << c.final_time
                      << "  " << std::scientific
                      << std::setprecision(3) << r.final_error << "  " << std::fixed << std::setprecision(2)
                      << std::setw(5) << (previous > 0. ? rate : 0.) << "  " << std::scientific
                      << std::setprecision(2) << std::setw(13) << r.max_mass_drift << "  " << std::setw(16)
                      << r.final_norm_drift << "  " << std::setw(7) << r.steps << "  " << std::fixed
                      << std::setprecision(1) << std::setw(7) << r.seconds << std::defaultfloat << '\n';
            previous = r.final_error;

            // Mass is a linear invariant, preserved by every Runge-Kutta method up to round-off;
            // the round-off grows with |gamma L|, which reaches a few thousand on the finest meshes
            // because L scales like h^{-3}.
            if (r.max_mass_drift > 1e-8)
              {
                ++failures;
                std::cout << "    FAIL: mass drift above 1e-8\n";
              }
            // The L2 norm of the semi-discrete scheme is conserved for beta = 1/2, alpha + gamma = 1;
            // the adaptive runs integrate it closely enough to show this.
            const bool conservative = c.traces.beta == 0.5 && c.traces.alpha + c.traces.gamma == 1.0;
            if (c.adaptive && conservative && r.max_norm_drift > 1e-10)
              {
                ++failures;
                std::cout << "    FAIL: L2 norm of the conservative semi-discrete scheme drifts\n";
              }
          }
      }
    std::cout << "  KdV part: " << failures << " failure(s)\n";
    return failures;
  }
} // namespace LDG1D
