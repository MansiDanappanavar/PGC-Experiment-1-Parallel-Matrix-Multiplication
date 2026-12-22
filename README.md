# Parallel & GPU Computing Lab

## Experiment 1: Parallel Matrix Multiplication Performance Analysis

A comparative implementation and performance study of **4000 × 4000 Matrix Multiplication** using four computing approaches:

- Sequential C
- OpenMP
- MPI
- CUDA

This project compares execution time, speedup and computational throughput across CPU-based sequential processing, shared-memory parallelism, distributed-memory parallelism and GPU acceleration.

---

## Table of Contents

1. Executive Summary
2. Project Objectives
3. Problem Definition
4. Architectural Implementations
5. Experimental Configuration
6. Performance Benchmarks
7. Performance Analysis
8. Visualizations
9. Source Code and Execution
10. Repository Structure
11. Verification Results
12. Architecture Comparison
13. Reproducibility
14. Conclusion

---

## 1. Executive Summary

This experiment implements matrix multiplication for a 4000 × 4000 matrix using four different programming models.

| Implementation | Execution Time | Speedup | GFLOPS |
|---|---:|---:|---:|
| Sequential C | 348.02 s | 1.00× | 0.37 |
| OpenMP | 132.46 s | 2.63× | 0.97 |
| MPI | 92.98 s | 3.74× | 1.38 |
| CUDA | 0.165 s | 2109.18× | 775.74 |

The same computational problem is evaluated using sequential execution, shared-memory parallelism, distributed-memory parallelism and GPU acceleration.

---

## 2. Project Objectives

The main objectives are:

- Implement matrix multiplication using Sequential C.
- Parallelize computation using OpenMP.
- Distribute computation using MPI.
- Accelerate matrix multiplication using CUDA.
- Measure execution time for each implementation.
- Calculate speedup relative to sequential execution.
- Compare computational throughput in GFLOPS.
- Verify the correctness of the results.
- Present experimental results using graphs and screenshots.

---

## 3. Problem Definition

Matrix multiplication is a computationally intensive operation.

For two matrices:

**C = A × B**

Each element is calculated as:

**C[i][j] = Σ A[i][k] × B[k][j]**

For N = 4000, the computation requires approximately:

**2N³ = 128 × 10⁹ floating-point operations.**

The experiment investigates how different execution architectures affect the time required to perform this computation.

---

## 4. Architectural Implementations

### 4.1 Sequential C

The sequential implementation performs matrix multiplication using a single CPU execution path.

**Characteristics:**
- Baseline implementation.
- No parallel processing.
- Used as the reference for speedup calculations.
- Compiled using GCC.

**Compilation:**

```bash
gcc -O2 src/sequential/matrix_sequential.c -o sequential
```

**Execution:**

```bash
./sequential
```

### 4.2 OpenMP

OpenMP uses shared-memory parallelism to distribute matrix multiplication across multiple CPU threads.

The experiment uses 8 threads.

**Configuration:**

```bash
export OMP_NUM_THREADS=8
```

**Compilation:**

```bash
gcc -O2 -fopenmp src/openmp/matrix_openmp.c -o openmp
```

**Execution:**

```bash
./openmp
```

### 4.3 MPI

MPI uses distributed-memory parallelism. The matrix computation is divided between multiple MPI processes.

**Compilation:**

```bash
mpicc -O2 src/mpi/matrix_mpi.c -o mpi_matrix_mul
```

**Execution:**

```bash
mpirun -np 4 ./mpi_matrix_mul
```

For a configured host file:

```bash
mpirun --hostfile hostfile -np 4 ./mpi_matrix_mul
```

### 4.4 CUDA

CUDA executes matrix multiplication on an NVIDIA GPU.

**Compilation:**

```bash
nvcc -O2 src/cuda/matrix_cuda.cu -o cuda_matrix_mul
```

**Execution:**

```bash
./cuda_matrix_mul
```

CUDA provides massive parallelism because many matrix elements can be calculated concurrently on the GPU.

---

## 5. Experimental Configuration

| Parameter | Value |
|---|---|
| Matrix Size | 4000 × 4000 |
| Operation | Matrix Multiplication |
| Sequential Implementation | C |
| Shared Memory Parallelism | OpenMP |
| Distributed Memory Parallelism | MPI |
| GPU Acceleration | CUDA |
| OpenMP Threads | 8 |
| MPI Processes | 4 |
| Verification Value | C[0][0] = 4000.00 |

---

## 6. Performance Benchmarks

### Overall Performance

| Implementation | Time (s) | Speedup | GFLOPS |
|---|---:|---:|---:|
| Sequential | 348.02 | 1.00× | 0.37 |
| OpenMP | 132.46 | 2.63× | 0.97 |
| MPI | 92.98 | 3.74× | 1.38 |
| CUDA | 0.165 | 2109.18× | 775.74 |

### Execution Time

The execution time comparison shows how long each implementation takes to perform matrix multiplication.

### Speedup

Speedup is calculated relative to the sequential implementation:

**Speedup = Sequential Execution Time / Parallel Execution Time**

### GFLOPS

GFLOPS represents billions of floating-point operations performed per second.

Measured throughput:

- Sequential: 0.37 GFLOPS
- OpenMP: 0.97 GFLOPS
- MPI: 1.38 GFLOPS
- CUDA: 775.74 GFLOPS

---

## 7. Performance Analysis

### Execution Time

The measured execution times are:

- Sequential: 348.02 seconds
- OpenMP: 132.46 seconds
- MPI: 92.98 seconds
- CUDA: 0.165 seconds

### Speedup Analysis

- OpenMP achieves a speedup of 2.63×.
- MPI achieves a speedup of 3.74×.
- CUDA achieves a speedup of 2109.18×.

### Computational Throughput

CUDA records the highest measured throughput in this experiment, followed by MPI, OpenMP and Sequential C.

These results demonstrate the performance differences between general-purpose CPU execution and GPU-based parallel computing for this workload.

---

## 8. Visualizations

The experiment includes the following performance visualizations:

1. Execution Time Comparison
2. Speedup Multiplier Chart
3. GFLOPS Throughput Chart
4. Matrix Scaling Chart
5. Combined Performance Comparison

The charts are generated using Python, Matplotlib and NumPy and stored in the `images/` directory.

### Execution Time Chart

![Execution Time Comparison](images/execution_time_chart.png)

### Speedup Chart

![Speedup Comparison](images/speedup_chart.png)

### GFLOPS Throughput Chart

![GFLOPS Throughput](images/gflops_throughput_chart.png)

### Matrix Scaling Chart

![Matrix Scaling](images/matrix_scaling_chart.png)

### Combined Performance Chart

![Combined Performance](images/performance_comparison_charts.png)

---

## 9. Source Code and Execution

### Sequential C

```bash
gcc -O2 src/sequential/matrix_sequential.c -o sequential
./sequential
```

### OpenMP

```bash
gcc -O2 -fopenmp src/openmp/matrix_openmp.c -o openmp
export OMP_NUM_THREADS=8
./openmp
```

### MPI

```bash
mp
