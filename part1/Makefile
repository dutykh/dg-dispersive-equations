# Makefile of the code and data of Part I,
# "Spurious modes, dissipation and stability of local discontinuous Galerkin schemes for dispersive equations"
# by Denys Dutykh.
# Author: Dr. Denys Dutykh (Mathematics Department, Khalifa University of Science and Technology, Abu Dhabi, UAE)
# Copyright (C) 2026 Denys Dutykh.
# Distributed under the GNU Lesser General Public License, version 2.1; see ../LICENSE.
#
# From the recorded results:
#   make figures        the 16 figures of the article, into figures/
# The verifications in exact arithmetic:
#   make checks         the checks c01-c13 (SymPy) and g01 (PARI/GP)
#   make second         the second computations of checks/second/ (SymPy)
#   make maple          the independent checks m01-m07 (Maple)
# The computations again:
#   make instantiate    install the Julia packages pinned in codes/julia/Project.toml and Manifest.toml
#   make tests          the 29 tests of the Julia solver
#   make julia          the experiments E1-E9 and the data of the figures, into results/
#   make dealii         build the deal.II code and run its three parts, into results/
#   make reproduce      tests, julia, figures, checks and second
# Cleaning:
#   make clean          remove the caches of Python and the build of deal.II; the results and the figures stay
#
# The commands are taken from PYTHON, JULIA, GP and MAPLE, for instance make maple MAPLE=/path/to/maple;
# THREADS sets the number of Julia threads, and DEAL_II_DIR the folder of an installation of deal.II.

PYTHON := python3
JULIA := julia
GP := gp
MAPLE := maple
THREADS := 4
DEAL_II_DIR :=

JL := $(JULIA) --project=. -t $(THREADS)
DRIVERS := run_e1_fourier_mode.jl run_e2_wave_packet.jl run_e3_stationary_modes.jl run_e4_energy.jl \
           run_e5_transient_growth.jl run_e6_kdv.jl run_e7_time_stepping.jl run_e8_transport.jl \
           run_pedagogy.jl run_e9_ghost.jl fig_data_theory.jl

.PHONY: all figures checks second maple instantiate tests julia dealii reproduce clean

all: figures

figures:
	@$(MAKE) --no-print-directory -C figures/scripts PY=$(PYTHON)

checks:
	@$(MAKE) --no-print-directory -C checks python pari PY=$(PYTHON) GP=$(GP)

second:
	@$(MAKE) --no-print-directory -C checks second PY=$(PYTHON)

maple:
	@$(MAKE) --no-print-directory -C checks maple MAPLE=$(MAPLE)

instantiate:
	@cd codes/julia && $(JULIA) --project=. -e 'using Pkg; Pkg.instantiate()'

tests:
	@cd codes/julia && $(JL) run_tests.jl | tail -1

julia:
	@cd codes/julia && for f in $(DRIVERS); do echo "=== $$f"; $(JL) $$f > /dev/null || exit 1; done

dealii:
	@cmake -S codes/dealii -B codes/dealii/build -DCMAKE_BUILD_TYPE=Release $(if $(DEAL_II_DIR),-DDEAL_II_DIR=$(DEAL_II_DIR))
	@cmake --build codes/dealii/build -j $(THREADS)
	@codes/dealii/build/ldg1d

reproduce: tests julia figures checks second

clean:
	@find . -name __pycache__ -type d -prune -exec rm -rf {} +
	@rm -rf codes/dealii/build
