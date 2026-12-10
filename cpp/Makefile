# PARITY C++ driver. No dependencies beyond a C++17 compiler and pthreads, so this builds
# on a bare cluster node: `make` then `./parity selftest`.
CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -Wpedantic
# -march=native helps the sparse mat-vecs; drop it when building for a heterogeneous cluster.
NATIVE   ?= -march=native
LDFLAGS  ?=

SRC := src/main.cpp
HDR := $(wildcard src/*.hpp)

parity: $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) $(NATIVE) $(SRC) -o $@ $(LDFLAGS) -pthread

# Portable build for clusters whose login node differs from the compute nodes.
portable:
	$(CXX) $(CXXFLAGS) $(SRC) -o parity $(LDFLAGS) -pthread

debug:
	$(CXX) -std=c++17 -O0 -g -fsanitize=address,undefined -Wall -Wextra $(SRC) -o parity-debug $(LDFLAGS) -pthread

test: parity
	./parity selftest

clean:
	rm -f parity parity-debug

.PHONY: portable debug test clean
