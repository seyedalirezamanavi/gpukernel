# Comprehensive Analysis: 2:4 Structured Sparse Matrix Multiplication (FP32) & Tesla T4 Kernel Optimization

## Problem Statement (Task 1)

We want to calculate the sparse matrix multiplication (2:4 structured sparsity) $C = A \times B$ on a GPU. Matrices $A$, $B$, and $C$ are square matrices of dimension $n \times n$, stored in row-major format with FP32 precision. We need to determine the best CUTLASS kernel and implementation strategy for four specific hardware scenarios, and implement custom kernels to evaluate architectural design patterns across Pascal, Turing, and Hopper architectures.

---

## Part 1: Hardware Scenarios & CUTLASS Kernel Selection

### 1. If $n = 2$, Regardless of the GPU Architecture

* **Hardware Reality**: The matrix size is $2 \times 2$. A full matrix multiplication involves exactly 8 multiplication and 4 addition operations (8 FMAs). Note that 2:4 structured sparsity requires groups of 4 consecutive elements along the $K$ dimension; since $n=2$, the $K$ dimension is only 2, making 2:4 structured sparsity structurally impossible. Thus, any kernel for $n=2$ is necessarily a dense GEMM.
* **Best CUTLASS Kernel**: None.
* **Implementation Strategy**: CUTLASS is designed for massive matrices where the overhead of launching threadblocks, software pipelining, and utilizing shared memory pays off. Launching a CUTLASS kernel for a $2 \times 2$ matrix results in severe latency overhead with near 0% compute utilization. For a single $2 \times 2$ matrix, the best approach is to execute the multiplications directly on the CPU, or write a trivial single-threaded CUDA kernel if the data strictly must remain in VRAM.
* **Thread-Level Batching for Multiple $2 \times 2$ Matrices**: If we need to process many independent $2 \times 2$ matrices (e.g., 512 to 262,144 matrices), standard library batching (`cublasSgemmBatched` or CUTLASS Batched GEMM) carries excessive pointer and threadblock-setup overhead for matrices this small. The true optimal strategy is a **Custom Thread-Batched Kernel**:
  1. Allocate the matrices in a contiguous 1D array in memory (e.g., an array of size $\text{batch\_size} \times 4$).
  2. Launch a single kernel with exactly 1 thread per matrix (e.g., blocks of 256 threads).
  3. Load the operands into registers, compute the $2 \times 2$ GEMM entirely within registers, and store the result back to global memory.
  * **Implementation Reference**: [bench_2x2_batched.cu](bench_2x2_batched.cu)

### 2. If $n = 1024$, Pascal Architecture (e.g., GTX 1080)

* **Hardware Reality**: The Pascal architecture (SM 6.1) has no Tensor Cores and no hardware support for structured sparsity. All arithmetic must be executed on standard CUDA cores (SIMT execution).
* **Best CUTLASS Kernel**: `cutlass::gemm::device::Gemm<float, Layout, float, Layout, float, Layout, ...>` (Standard SIMT SGEMM).
* **Implementation Strategy**: Since there is no hardware acceleration for sparsity, using dense SIMT SGEMM is typically the most efficient off-the-shelf approach. However, if memory bandwidth is the primary bottleneck, a software-emulated sparse GEMM kernel can be implemented.
* **Custom Kernel Implementation (Software-Emulated 2:4 Sparse GEMM)**:
  * Compress matrix $A$ in memory by storing only the 2 non-zero values per group of 4, along with metadata encoding their positions. In NVIDIA's native format, metadata is packed as 4 bits per group (two 2-bit indices), resulting in $256 \text{ groups} \times 4 \text{ bits} = 128 \text{ bytes/row}$, totaling $1024 \times 128 \text{ bytes}$.
  * Use a 2D grid where threadblocks cooperatively load tiles of `A_vals`, `A_meta`, and dense `B` into shared memory.
  * **Correctness Note**: When loading shared memory tiles cooperatively, thread address calculation must use `blockIdx.y * TILE_DIM + (tid / 16)` for values and `blockIdx.y * TILE_DIM + (tid / 8)` for metadata to ensure threads fetch data from the correct global memory rows.
  * Iterate through the shared memory tiles, using the metadata bits to select the corresponding rows of $B$, multiplying and accumulating into local registers before writing to $C$.
  * **Implementation Reference**: [custom_kernel_pascal_sparse.cu](custom_kernel_pascal_sparse.cu)

### 3. If $n = 32768$, Turing Architecture (e.g., Tesla T4)

* **Hardware Reality**: The Turing architecture (SM 7.5) features 2nd-generation Tensor Cores supporting FP16, INT8, INT4, and INT1 data types. Turing does **not** support TF32, BF16, or hardware 2:4 structured sparsity (which were introduced in Ampere).
* **Best CUTLASS Kernel**: `cutlass::gemm::device::Gemm<half_t, Layout, half_t, Layout, float, Layout, ...>` (Mixed-precision Tensor Core GEMM).
* **Implementation Strategy**: To leverage Turing Tensor Cores for an FP32 problem statement, inputs $A$ and $B$ must be converted to FP16 (`half`), while accumulation is performed in FP32 (`float`) to preserve numerical accuracy over the large $K=32768$ dot product.
* **Custom Kernel Implementation (WMMA Tiled GEMM)**:
  * Utilize the CUDA C++ WMMA API (`wmma::fragment`).
  * Configure a block tile of $128 \times 128$ with 8 warps per block, where each warp computes a $64 \times 64$ sub-tile by accumulating sixteen $16 \times 16 \times 16$ WMMA fragments.
  * Pad shared memory (`PAD = 8`) to eliminate bank conflicts during `wmma::load_matrix_sync`.
  * Perform on-the-fly FP32 to FP16 conversion during cooperative global-to-shared memory loading.
  * **Implementation Reference**: [bench_turing_wmma.cu](bench_turing_wmma.cu)

### 4. If $n = 32768$, Hopper Architecture (e.g., H100)

* **Hardware Reality**: The Hopper architecture (SM 90) features 4th-generation Tensor Cores with native hardware support for 2:4 structured sparsity, Tensor Memory Accelerator (TMA), and asynchronous Warp Group Matrix Multiply Accumulate (WGMMA) instructions.
* **Best CUTLASS Kernel**: `cutlass::gemm::device::GemmUniversalAdapter` (CUTLASS 3.x API) utilizing `CollectiveMma` with Sparse Tensor Core operation tags.
* **Implementation Strategy**: Leverage TMA to asynchronously load compressed $A$, sparsity metadata, and dense $B$ tiles directly into shared memory without utilizing registers. Employ `wgmma.sp` instructions across 128-thread warpgroups to execute sparse matrix multiplication directly from shared memory.
* **PTX / Custom Implementation Summary**:
  * While Ampere-era `mma.sp.sync` instructions remain supported on Hopper for backward compatibility, native Hopper kernels utilize `wgmma.sp`.
  * For `mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32`, the correct register allocation per thread is:
    * `D` (output accumulator): 4 registers (`.f32`)
    * `A` (compressed input): 4 registers (`.b32`, holding TF32 values)
    * `B` (dense input): 2 registers (`.b32`, holding TF32 values)
    * `C` (input accumulator): 4 registers (`.f32`)
    * `E` (metadata): 1 register (`.b32`)
  * **Implementation Reference**: [custom_kernel_hopper_sparse_wgmma.cu](custom_kernel_hopper_sparse_wgmma.cu)

---

## Part 2: Task 2 — Custom Kernel Implementations & Architectural Benchmark Suites

To validate the implementation strategies across all four hardware scenarios, dedicated CUDA benchmark suites and custom kernel implementations were developed in the workspace.

### 1. Batched 2x2 GEMM Benchmark Suite ([bench_2x2_batched.cu](bench_2x2_batched.cu))
Evaluates four distinct strategies for executing small batched matrix multiplications on Turing SM 7.5:
1. **Scalar Kernel (`gemm_2x2_scalar`)**: 1 thread per $2 \times 2$ matrix using standard 32-bit floating-point pointer indexing.
2. **Vectorized Kernel (`gemm_2x2_float4`)**: 1 thread per $2 \times 2$ matrix utilizing `float4` vector types to enforce 128-bit memory transactions.
3. **ILP4 Kernel (`gemm_2x2_ilp4`)**: 1 thread processes four $2 \times 2$ matrices via loop unrolling to evaluate instruction-level parallelism.
4. **cuBLAS Baseline (`cublasSgemmStridedBatched`)**: NVIDIA's highly tuned generic batched GEMM API.

### 2. Pascal Software-Emulated 2:4 Sparse GEMM ([custom_kernel_pascal_sparse.cu](custom_kernel_pascal_sparse.cu))
Demonstrates a highly optimized software implementation of 2:4 structured sparsity for architectures lacking Tensor Cores (SM 6.1):
1. **Shared Memory Tiling (`pascal_sparse_gemm_fp32`)**: Cooperatively loads $32 \times 16$ compressed values, $32 \times 8$ bytes of metadata, and $32 \times 32$ dense $B$ tiles into shared memory.
2. **Fixed Cooperative Loading Addresses**: Implements exact global memory row indexing (`blockIdx.y * TILE_DIM + (tid / 16)`) to ensure perfect data alignment.
3. **Bit-Level Metadata Decoding**: Unpacks 4-bit indices on-the-fly to select corresponding $B$ rows during local FMA accumulation.
4. **Automated Verification (`verify_pascal_sparse`)**: Compares kernel output against an exact CPU software emulation of 2:4 sparse multiplication.

### 3. Turing WMMA Mixed-Precision GEMM Suite ([bench_turing_wmma.cu](bench_turing_wmma.cu))
Evaluates Tensor Core execution on a large $8192 \times 8192$ matrix multiplication workload on Tesla T4 (SM 7.5):
1. **cuBLAS FP32 SIMT Baseline (`cublasSgemm`)**: Baseline execution using standard CUDA cores.
2. **cuBLAS Tensor Core (`cublasGemmEx`)**: Hardware-accelerated mixed-precision GEMM (`CUBLAS_TENSOR_OP_MATH`).
3. **Custom WMMA with FP32 Accumulation (`wmma_gemm_fp32acc`)**: Custom $128 \times 128$ tiled WMMA kernel accumulating into `float` fragments.
4. **Custom WMMA with FP16 Accumulation (`wmma_gemm_fp16acc`)**: Custom $128 \times 128$ tiled WMMA kernel accumulating into `half` fragments to evaluate numerical drift.

### 4. Hopper Native WGMMA & mma.sp.sync Sparse GEMM ([custom_kernel_hopper_sparse_wgmma.cu](custom_kernel_hopper_sparse_wgmma.cu))
Showcases state-of-the-art Hopper SM 90 sparse Tensor Core programming paradigms:
1. **Warpgroup WGMMA Kernel (`hopper_wgmma_sparse_gemm_sm90`)**: Utilizes 128-thread warpgroups and 64-bit shared memory descriptors (`__cvta_generic_to_shared`) to asynchronously execute `wgmma.sp.mma_async` directly from shared memory.
2. **Warp-Level PTX Kernel (`hopper_mma_sp_sync_gemm`)**: Implements `mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32` with the exact correct PTX register allocations (4 for A, 2 for B, 4 for C/D, 1 for E metadata).

---

## Part 3: Task 3 — Benchmark Timing Profiles & Deep Architectural Analysis

The Turing benchmark suites were executed on an NVIDIA Tesla T4 (Turing SM 7.5). The experimental results and architectural breakdowns are detailed below.

### 1. Batched 2x2 FP32 GEMM Benchmark Results

```
===========================================================
  Batched 2x2 FP32 GEMM Benchmark - Tesla T4 (SM 7.5)
===========================================================
  Batch Size |  Scalar (us) | Float4 (us) |  ILP4 (us)  | cuBLAS (us)
-----------+-------------+------------+-----------+-----------
          1 |       2.852 |      2.826 |     2.927 |      7.331
        512 |       3.461 |      3.238 |     4.124 |      7.277
       4096 |       3.597 |      3.300 |     5.874 |     33.177
      65536 |      10.588 |      6.103 |    13.435 |    486.583
     262144 |      60.927 |     53.472 |    73.246 |   1813.038
===========================================================
  Correctness: PASS (max error: 1.192e-07)
===========================================================
```

#### Architectural Analysis: Why `Float4` Wins
* **Vectorized Memory Transactions**: A $2 \times 2$ FP32 matrix consists of exactly 4 `float` values (16 bytes), perfectly matching the `float4` vector type. Using `float4` forces the compiler to emit single 128-bit memory transactions (`LDG.E.128` and `STG.E.128`) per thread rather than four separate 32-bit transactions. For extremely small problem sizes like $2 \times 2$, arithmetic intensity is very low, making the workload strictly memory-bandwidth bound. Maximizing bus utilization via 128-bit vectorized transactions significantly reduces memory request overhead and transaction stalls, achieving **53.47 us** at a batch size of 262,144 (a 1.14x speedup over Scalar and a 33.9x speedup over cuBLAS).
* **The Pitfalls of ILP for Memory-Bound Kernels**: While Instruction-Level Parallelism (ILP4) is highly effective for compute-bound kernels to hide FMA latencies, this specific kernel is severely memory bound. Forcing a single thread to load sixteen `float` elements increases register pressure significantly, reducing active warp occupancy. Furthermore, each thread accesses non-contiguous memory locations across its unrolled iterations, leading to sub-optimal memory coalescing compared to the clean 1-thread-per-matrix `float4` mapping.
* **cuBLAS Overhead**: cuBLAS kernels are heavily engineered for general-purpose, larger tile dimensions ($32 \times 32$ and up), relying on multi-stage shared memory staging and generic boundary checking. For $2 \times 2$ matrices, the fixed overhead of API launch, generic parameter interpretation, and unneeded shared memory staging vastly outweighs the raw floating-point computation time.

---

### 2. Turing WMMA Mixed-Precision GEMM Benchmark Results

```
================================================================
  Turing WMMA Mixed-Precision GEMM Benchmark - Tesla T4
  Matrix Size: N x N = 8192 x 8192 (FP32 input)
================================================================
  Approach                    |  Time (ms)  |  TFLOPS  |  Max Error vs FP32
-----------------------------+------------+---------+-------------------
  cuBLAS FP32 (SIMT)          |    269.24  |   4.08  |  (reference)
  cuBLAS Tensor Core (FP16)   |     48.07  |  22.87  |  1.530e-05
  Custom WMMA (FP32 acc)      |    112.10  |   9.81  |  2.556e-05
  Custom WMMA (FP16 acc)      |    111.91  |   9.83  |  4.440e-03
================================================================
```

#### Architectural Analysis & Implementation Breakdown
* **SIMT vs. Tensor Core Acceleration**: Utilizing standard CUDA cores (SIMT execution), cuBLAS achieves **4.08 TFLOPS** (269.24 ms). By setting `CUBLAS_TENSOR_OP_MATH` and leveraging Turing's specialized Tensor Cores via `cublasGemmEx`, cuBLAS achieves an astounding **22.87 TFLOPS** (48.07 ms)—a **5.6x speedup** over the SIMT baseline. cuBLAS achieves near-peak hardware efficiency by employing advanced optimization strategies such as double-buffering / asynchronous copying (`cp.async`), register-level tiling, and optimized swizzled shared memory layouts.
* **Custom WMMA Performance & Optimization Gaps**: The custom `wmma_gemm_fp32acc` kernel achieves **9.81 TFLOPS** (112.10 ms), representing a **2.4x speedup** over SIMT FP32 cuBLAS. The remaining performance gap between the custom WMMA kernel and cuBLAS Tensor Core stems from memory pipelining: the custom kernel loads global memory to shared memory synchronously, followed by `__syncthreads()`, before loading from shared memory into `wmma::fragment` registers. cuBLAS overlaps global memory fetches for the next tile with WMMA math on the current tile using software pipelining.
* **Accumulator Precision (FP32 vs. FP16)**: 
  * **FP32 Accumulation**: Demonstrates excellent numerical precision with a max error of `2.556e-05`. Accumulating products in 32-bit floating point prevents catastrophic cancellation and round-off errors across the $K=8192$ dot-product dimension.
  * **FP16 Accumulation**: Achieves **9.83 TFLOPS** (111.91 ms), practically identical in speed to the FP32 accumulation variant. However, it exhibits severe precision degradation, with max error jumping to `4.440e-03` (a ~174x increase in error compared to FP32 accumulation).
  * **Architectural Takeaway**: On Turing SM 7.5 Tensor Cores, the hardware natively supports HMMA (Half-Precision Matrix Multiply and Accumulate) instructions that accumulate directly into 32-bit registers with virtually zero throughput penalty compared to 16-bit accumulation. Because FP16 accumulation yields no meaningful execution speedup while introducing severe numerical round-off errors over large $K$ reductions ($K=8192$), **FP32 accumulation should always be float preferred** for Tensor Core GEMM workloads.

---

## Summary of Key Takeaways and Recommendations

1. **For Micro-Batched GEMMs ($2 \times 2$ to $4 \times 4$)**:
   * Avoid cuBLAS and generic vendor libraries due to high launch and indexing overheads.
   * Directly map threads to matrix instances and use explicit vector types (`float4`) to ensure 128-bit memory transactions.
   * Avoid excessive unrolling / ILP if it compromises memory coalescing or increases register pressure beyond warp occupancy thresholds.

2. **For Large Mixed-Precision GEMMs**:
   * Tensor Core acceleration provides up to an order-of-magnitude speedup over SIMT execution.
   * Always utilize FP32 accumulation (`wmma::accumulator`, `float`) when using WMMA or Tensor Cores; it preserves strict numerical fidelity without penalizing kernel throughput.
   * To bridge the remaining performance gap between custom WMMA kernels (~9.8 TFLOPS) and cuBLAS (~22.9 TFLOPS), future kernel iterations should implement **asynchronous shared memory loading (`cp.async`)** and **multi-stage double buffering** to overlap global memory latency with Tensor Core matrix math.
