# Makefile for the exact checks of the Airy project
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
#   make python     the checks c01-c13 in exact arithmetic (SymPy), each printing "k/k checks passed"
#   make maple      the independent checks m01-m07 in Maple
#   make pari       the gap check g01 in PARI/GP
#   make second     the second computations of second/ (each stops with an error if an assertion fails)
#   make all        python, maple and pari
#
# The commands are taken from PY, MAPLE and GP, for instance make maple MAPLE=/path/to/maple.

SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
PY := python3
MAPLE := maple
GP := gp
CHECKS := $(sort $(wildcard c[0-9][0-9]_*.py))
MAPLES := $(sort $(wildcard m[0-9][0-9]_*.mpl))
GPS := $(sort $(wildcard g[0-9][0-9]_*.gp))

.PHONY: all python maple pari second list clean $(CHECKS) $(MAPLES) $(GPS)

all: python maple pari

python: $(CHECKS)

maple: $(MAPLES)

pari: $(GPS)

$(CHECKS):
	@echo "=== $@"
	@PYTHONDONTWRITEBYTECODE=1 $(PY) $@ | tail -1

$(MAPLES):
	@echo "=== $@"
	@$(MAPLE) -q $@ | tail -1

$(GPS):
	@echo "=== $@"
	@nice -n 15 $(GP) -q -s 2G $@ | tail -1

# The second computations, in second/: Le Roux's scheme in its own nodal conventions (self-test), the series of its
# physical frequency against formula (69) for n = 1..16, the closed-form root for n = 1, the word of length nine,
# and the independent weak-form jets and resultants (the last two take the longest).
second:
	@cd second && for f in nodal.py nodal_degree_one.py nine_letter_word.py; do \
	  echo "=== second/$$f"; PYTHONDONTWRITEBYTECODE=1 $(PY) $$f | tail -1 || exit 1; done
	@cd second && echo "=== second/nodal_series.py" && PYTHONDONTWRITEBYTECODE=1 $(PY) nodal_series.py --nmax 16 --check | tail -1
	@cd second && for f in jets.py resultants.py; do \
	  echo "=== second/$$f"; PYTHONDONTWRITEBYTECODE=1 $(PY) $$f | tail -1 || exit 1; done

list:
	@for f in $(CHECKS) $(MAPLES) $(GPS); do echo "  $$f"; done
	@for f in second/*.py; do echo "  $$f"; done

clean:
	rm -rf __pycache__ second/__pycache__
