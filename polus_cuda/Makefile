ARCH=sm_60
HOST_COMP=mpicc
NVCC=nvcc
MPICXX=mpicxx
CXX=g++
CXXFLAGS=-O3 -std=c++11
NVFLAGS=-O3 -std=c++11 -arch=$(ARCH) -ccbin $(HOST_COMP) -DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1

.PHONY: all cpu clean
all: mpi_cuda

mpi_cuda: mpi_cuda.cu timings.h Makefile
	$(NVCC) $(NVFLAGS) $< -o $@ -lstdc++ -lm

cpu: serial omp mpi hybrid

serial: cpu/1.cpp timings.h
	$(CXX) $(CXXFLAGS) $< -o $@

omp: cpu/1.cpp timings.h
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

mpi: cpu/2.cpp timings.h
	$(MPICXX) $(CXXFLAGS) $< -o $@

hybrid: cpu/2.cpp timings.h
	$(MPICXX) $(CXXFLAGS) -fopenmp $< -o $@

clean:
	rm -f mpi_cuda serial omp mpi hybrid
