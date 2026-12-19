// Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
//
// ldg1d.cc: driver of the program ldg1d.
//
//   ldg1d [all | spectrum | airy | kdv] [--results DIR] [--quick]
//
//   spectrum  eigenvalues of the Airy LDG operator against its Bloch symbol (n = 1..4, four trace
//             triples, m = 8, 12, 16), basis independence, cell matrices of the conventions;
//   airy      Crank-Nicolson and two-stage Gauss integration of u_t + u_xxx = 0, errors against
//             exact solutions, spatial and temporal orders;
//   kdv       KdV solitary wave with SUNDIALS ARKODE (IMEX), errors and invariants in time;
//   all       the three parts in this order (default).
//
// The CSV files go to DIR, by default the results/ folder of the Airy project. With --quick every
// part runs a reduced set of cases. The exit status is 0 when every check passes.

#include "ldg1d.h"

#include <deal.II/base/multithread_info.h>

#include <filesystem>
#include <iostream>

#ifndef LDG1D_RESULTS_DIR
#  define LDG1D_RESULTS_DIR "results"
#endif

int
main(int argc, char *argv[])
{
  try
    {
      using namespace LDG1D;
      // A serial program: MPI is not initialised (no PETSc object is used, and SUNDIALS::ARKode
      // runs without a communicator), and one thread is used, so that the assembly order is fixed.
      MultithreadInfo::set_thread_limit(1);
      std::cout << std::unitbuf; // every line reaches a log file at once

      RunOptions  options;
      std::string task      = "all";
      options.results_dir = LDG1D_RESULTS_DIR;
      for (int i = 1; i < argc; ++i)
        {
          const std::string arg = argv[i];
          if (arg == "--results" && i + 1 < argc)
            options.results_dir = argv[++i];
          else if (arg == "--quick")
            options.quick = true;
          else if (arg == "all" || arg == "spectrum" || arg == "airy" || arg == "kdv")
            task = arg;
          else
            {
              std::cerr << "Usage: ldg1d [all | spectrum | airy | kdv] [--results DIR] [--quick]\n";
              return arg == "--help" || arg == "-h" ? 0 : 2;
            }
        }
      std::filesystem::create_directories(options.results_dir);
      std::cout << "ldg1d: LDG schemes for u_t + u_xxx = 0 and KdV in deal.II " << DEAL_II_PACKAGE_VERSION
                << "; results in " << std::filesystem::canonical(options.results_dir).string() << '\n';

      int failures = 0;
      if (task == "all" || task == "spectrum")
        failures += run_spectrum(options);
      if (task == "all" || task == "airy")
        failures += run_airy(options);
      if (task == "all" || task == "kdv")
        failures += run_kdv(options);

      std::cout << '\n'
                << (failures == 0 ? "All checks passed." : std::to_string(failures) + " check(s) failed.")
                << '\n';
      return failures == 0 ? 0 : 1;
    }
  catch (const std::exception &exc)
    {
      std::cerr << "\nException: " << exc.what() << "\nAborting.\n";
      return 1;
    }
  catch (...)
    {
      std::cerr << "\nUnknown exception.\nAborting.\n";
      return 1;
    }
}
