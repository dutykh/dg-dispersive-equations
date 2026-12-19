# Makefile for the figures of the Airy project (house style, drawn from the data in results/)
# Author: Dr. Denys Dutykh (Khalifa University of Science and Technology, Abu Dhabi, UAE)
#
#   make          draw every figure from the CSV files of results/ (the data are written by codes/julia)
#   make clean    remove the Python caches

PY := python3

.PHONY: all clean

all:
	@$(PY) fig_theory.py
	@$(PY) fig_scheme.py
	@$(PY) fig_pedagogy.py
	@if [ -f fig_numerics.py ]; then $(PY) fig_numerics.py; fi

clean:
	@rm -rf __pycache__
