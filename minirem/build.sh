#!/bin/bash
# Builds the C++ E-step kernel next to gmm.py. gmm.py falls back to its NumPy kernel if the library is missing.
cd "$(dirname "$0")"
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC gmmk.cpp -o libgmmk.so && echo "built libgmmk.so"
