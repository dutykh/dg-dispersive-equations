## ---------------------------------------------------------------------------
##
## CMakeLists.txt: ldg1d, local discontinuous Galerkin schemes for the Airy
## equation u_t + u_xxx = 0 and the KdV equation on a periodic mesh, in deal.II
##
## Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
##
## Date: 2026-10-10
##
## Build in codes/dealii/build/:
##   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
## and run build/ldg1d (or `make run` inside build/). The CSV files are written
## to the results/ folder of the Airy project (LDG1D_RESULTS_DIR below).
##
## ---------------------------------------------------------------------------

set(TARGET "ldg1d")

set(TARGET_SRC
  src/ldg1d.cc
  src/periodic_dg.cc
  src/spectrum.cc
  src/airy.cc
  src/kdv.cc
)

cmake_minimum_required(VERSION 3.13.4)

find_package(deal.II 9.7.0 REQUIRED
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} $ENV{DEAL_II_DIR}
)
deal_ii_initialize_cached_variables()

## The program needs LAPACK (eigenvalues), UMFPACK (direct sparse solves) and
## SUNDIALS (ARKODE).
foreach(_feature LAPACK UMFPACK SUNDIALS)
  if(NOT DEAL_II_WITH_${_feature})
    message(FATAL_ERROR "ldg1d needs deal.II configured with DEAL_II_WITH_${_feature}=ON.")
  endif()
endforeach()

project(${TARGET} CXX)
deal_ii_invoke_autopilot()

target_compile_definitions(${TARGET} PRIVATE
  LDG1D_RESULTS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../results"
)
