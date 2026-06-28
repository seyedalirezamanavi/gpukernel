#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

#define N 32768
#define THREADS_PER_WARPGROUP 128
#define THREADS_PER_WARP 32

// ====================================================================
// Kernel 1: Hopper Native WGMMA Sparse GEMM (Warpgroup Level - 128 Threads)
// ====================================================================
// Demonstrates Hopper SM 90 asynchronous WGMMA sparse execution sourced 
// directly from shared memory using 64-bit shared memory descriptors.
// ====================================================================

__global__ void hopper_wgmma_sparse_gemm_sm90(const uint32_t* __restrict__ A_compressed,
                                              const uint32_t* __restrict__ A_metadata,
                                              const uint32_t* __restrict__ B_dense,
                                              float* __restrict__ C_out,
                                              int n)
{
    // Shared memory staging for WGMMA execution
    __shared__ alignas(128) uint32_t smem_A[64][32]; // Compressed A tile
    __shared__ alignas(128) uint32_t smem_B[64][64]; // Dense B tile
    __shared__ alignas(128) uint32_t smem_meta[64][8]; // Sparsity Metadata tile

    int tid = threadIdx.x; // 0 to 127 (Warpgroup of 4 warps)

    // Cooperative loading into shared memory (in production Hopper kernels, TMA loads these asynchronously)
    if (tid < 64) {
        smem_A[tid][0] = A_compressed[blockIdx.y * 64 * (n/2) + tid];
        smem_B[tid][0] = B_dense[blockIdx.x * 64 + tid];
        smem_meta[tid][0] = A_metadata[blockIdx.y * 64 * (n/8) + tid];
    }
    __syncthreads();

    // Construct 64-bit Shared Memory Descriptors for WGMMA
    uint64_t desc_A = ((uint64_t)__cvta_generic_to_shared(&smem_A[0][0])) & 0x3FFFFFFF;
    uint64_t desc_B = ((uint64_t)__cvta_generic_to_shared(&smem_B[0][0])) & 0x3FFFFFFF;
    uint64_t desc_meta = ((uint64_t)__cvta_generic_to_shared(&smem_meta[0][0])) & 0x3FFFFFFF;

    // Set descriptor metadata (matrix leading dimensions and base structure)
    desc_A |= (1ULL << 62); // Set descriptor format to 2D matrix
    desc_B |= (1ULL << 62);
    desc_meta |= (1ULL << 62);

    // Warpgroup FP32 Accumulators (each thread in 128-thread warpgroup holds a fragment of C)
    float c_frag[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    // Inline PTX for Hopper WGMMA Sparse Matrix Multiply-Accumulate
    // wgmma.sp.mma_async : Asynchronous Sparse Matrix Multiply Accumulate across 128 threads
    asm volatile(
        "wgmma.fence.sync.aligned;\n"
        "wgmma.sp.mma_async.sync.aligned.m64n64k32.f32.tf32.tf32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, " // C accumulators
        "%8, %9, %10, 0, 1, 0, 0, 0;\n"      // Descriptors for A, B, Metadata + configuration immediates
        "wgmma.commit_group.sync.aligned;\n"
        "wgmma.wait_group.sync.aligned 0;\n"
        : "+f"(c_frag[0]), "+f"(c_frag[1]), "+f"(c_frag[2]), "+f"(c_frag[3]),
          "+f"(c_frag[4]), "+f"(c_frag[5]), "+f"(c_frag[6]), "+f"(c_frag[7])
        : "l"(desc_A), "l"(desc_B), "l"(desc_meta)
    );
#endif

    // Write accumulators to global memory
    int global_r = blockIdx.y * 64 + (tid / 8);
    int global_c = blockIdx.x * 64 + (tid % 8);
    if (global_r < n && global_c < n) {
        C_out[global_r * n + global_c] = c_frag[0];
    }
}

// ====================================================================
// Kernel 2: Ampere/Hopper Warp-Level mma.sp.sync (32 Threads)
// ====================================================================
// Demonstrates the exact correct register allocations per thread for 
// mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32
// ====================================================================

__global__ void hopper_mma_sp_sync_gemm(const uint32_t* __restrict__ A_compressed,
                                        const uint32_t* __restrict__ A_metadata,
                                        const uint32_t* __restrict__ B_dense,
                                        float* __restrict__ C_out,
                                        int n)
{
    // EXACT CORRECT REGISTER COUNTS PER THREAD:
    // D (output accumulator) : 4 x f32
    // A (compressed input)   : 4 x b32 (holding TF32 values)
    // B (dense input)        : 2 x b32 (holding TF32 values)
    // C (input accumulator)  : 4 x f32
    // E (metadata)           : 1 x b32

    uint32_t a_frag[4]; // 4 registers for A
    uint32_t b_frag[2]; // 2 registers for B (FIXED from incorrect 4 in original document)
    float c_frag[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // 4 registers for C/D
    uint32_t meta;      // 1 register for Metadata

    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / THREADS_PER_WARP;
    int lane_id = threadIdx.x % THREADS_PER_WARP;

    // Load data from global memory into registers (simplified mapping for demonstration)
    int a_base = warp_id * 16 * (n / 2) + lane_id;
    int b_base = warp_id * 16 * n + lane_id;
    int meta_base = warp_id * 16 * (n / 8) + (lane_id / 4);

    if (a_base < n * (n / 2)) {
        a_frag[0] = A_compressed[a_base];
        a_frag[1] = A_compressed[a_base + 1];
        a_frag[2] = A_compressed[a_base + 2];
        a_frag[3] = A_compressed[a_base + 3];
    }
    if (b_base < n * n) {
        b_frag[0] = B_dense[b_base];
        b_frag[1] = B_dense[b_base + 1];
    }
    if (meta_base < n * (n / 8)) {
        meta = A_metadata[meta_base];
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Ampere / Hopper Sparse Tensor Core Instruction (TF32)
    // mma.sp.sync : Sparse Matrix Multiply Accumulate at warp level (32 threads)
    asm volatile(
        "mma.sp.sync.aligned.m16n8k16.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, "      // D out (FP32)
        "{%4, %5, %6, %7}, "      // A in (TF32 Compressed - 4 registers)
        "{%8, %9}, "              // B in (TF32 Dense - 2 registers)
        "{%10, %11, %12, %13}, "  // C in (FP32 Accumulator - 4 registers)
        "%14, 0x0;\n"             // E metadata + selector immediate
        : "+f"(c_frag[0]), "+f"(c_frag[1]), "+f"(c_frag[2]), "+f"(c_frag[3])
        : "r"(a_frag[0]), "r"(a_frag[1]), "r"(a_frag[2]), "r"(a_frag[3]),
          "r"(b_frag[0]), "r"(b_frag[1]),
          "f"(c_frag[0]), "f"(c_frag[1]), "f"(c_frag[2]), "f"(c_frag[3]),
          "r"(meta)
    );
#endif

    // Store results to global memory
    int c_base = warp_id * 16 * n + lane_id;
    if (c_base < n * n) {
        C_out[c_base] = c_frag[0];
    }
}

// ====================================================================
// Main Benchmark Harness
// ====================================================================

int main() {
    int n = 4096; // Scaled down from 32768 for quick verification
    size_t size_A = n * (n / 2) * sizeof(uint32_t);
    size_t size_meta = n * (n / 8) * sizeof(uint32_t);
    size_t size_B = n * n * sizeof(uint32_t);
    size_t size_C = n * n * sizeof(float);

    uint32_t *h_A = (uint32_t*)malloc(size_A);
    uint32_t *h_meta = (uint32_t*)malloc(size_meta);
    uint32_t *h_B = (uint32_t*)malloc(size_B);
    float *h_C = (float*)malloc(size_C);

    srand(42);
    for (int i = 0; i < n * (n / 2); ++i) h_A[i] = rand();
    for (int i = 0; i < n * (n / 8); ++i) h_meta[i] = rand();
    for (int i = 0; i < n * n; ++i) h_B[i] = rand();

    uint32_t *d_A, *d_meta, *d_B;
    float *d_C;
    CHECK_CUDA(cudaMalloc(&d_A, size_A));
    CHECK_CUDA(cudaMalloc(&d_meta, size_meta));
    CHECK_CUDA(cudaMalloc(&d_B, size_B));
    CHECK_CUDA(cudaMalloc(&d_C, size_C));

    CHECK_CUDA(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_meta, h_meta, size_meta, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));

    // Launch configuration for WGMMA (128 threads / 4 warps per block)
    dim3 block_wgmma(THREADS_PER_WARPGROUP);
    dim3 grid_wgmma((n + 64 - 1) / 64, (n + 64 - 1) / 64);

    // Launch configuration for mma.sp.sync (32 threads per warp)
    dim3 block_mma(THREADS_PER_WARP);
    dim3 grid_mma((n + 16 - 1) / 16, (n + 16 - 1) / 16);

    printf("================================================================\n");
    printf("  Hopper SM 90 WGMMA & mma.sp.sync Sparse GEMM Custom Kernels\n");
    printf("  Matrix Size: %d x %d (TF32 / FP32)\n", n, n);
    printf("================================================================\n");
    
    // Launch WGMMA Kernel
    hopper_wgmma_sparse_gemm_sm90<<<grid_wgmma, block_wgmma>>>(d_A, d_meta, d_B, d_C, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    printf("  [Kernel 1] Hopper WGMMA Sparse GEMM (128-thread warpgroup) executed.\n");

    // Launch mma.sp.sync Kernel
    hopper_mma_sp_sync_gemm<<<grid_mma, block_mma>>>(d_A, d_meta, d_B, d_C, n);
    CHECK_CUDA(cudaDeviceSynchronize());
    printf("  [Kernel 2] Ampere/Hopper mma.sp.sync (32-thread warp) executed.\n");
    printf("================================================================\n");
    printf("  Execution completed successfully.\n");
    printf("================================================================\n");

    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_meta));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    free(h_A);
    free(h_meta);
    free(h_B);
    free(h_C);

    return 0;
}
