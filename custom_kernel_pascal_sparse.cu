#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

#define N 1024
#define TILE_DIM 32
#define THREADS_PER_BLOCK 256

// ==========================================================
// Custom Kernel: Software-Emulated 2:4 Sparse GEMM (Pascal SM 6.1)
// ==========================================================

__global__ void pascal_sparse_gemm_fp32(const float* __restrict__ A_vals, 
                                        const uint8_t* __restrict__ A_meta, 
                                        const float* __restrict__ B, 
                                        float* __restrict__ C, 
                                        int n) 
{
    // A_vals is compressed N x (N/2)
    // A_meta is packed 4-bits per group of 4. Two groups (8 original elements) per byte.
    // TILE_DIM = 32. 
    // For a 32x32 tile of C, we need a 32x32 tile of A (compressed to 32x16 values, 32x8 bytes meta)
    // and a 32x32 tile of B.

    __shared__ float smem_A_vals[TILE_DIM][TILE_DIM / 2]; // 32 x 16 floats
    __shared__ uint8_t smem_A_meta[TILE_DIM][TILE_DIM / 4]; // 32 x 8 bytes (each byte has 2 groups of metadata)
    __shared__ float smem_B[TILE_DIM][TILE_DIM]; // 32 x 32 floats

    int tid = threadIdx.y * blockDim.x + threadIdx.x; // 0 to 255

    // We configure block as dim3(16, 16). Each thread computes a 2x2 sub-tile of C.
    int row_c = blockIdx.y * TILE_DIM + threadIdx.y * 2;
    int col_c = blockIdx.x * TILE_DIM + threadIdx.x * 2;

    float c00 = 0.0f;
    float c01 = 0.0f;
    float c10 = 0.0f;
    float c11 = 0.0f;

    int num_tiles = n / TILE_DIM;

    for (int t = 0; t < num_tiles; ++t) {
        // ----------------------------------------------------
        // Cooperative load of A_vals into shared memory (32x16 = 512 elements)
        // 256 threads load 2 elements each.
        // FIXED ADDRESS CALCULATION: ensure threads fetch from correct global rows
        // ----------------------------------------------------
        int a_vals_row_0 = blockIdx.y * TILE_DIM + (tid / 16);
        int a_vals_col_0 = t * (TILE_DIM / 2) + (tid % 16);
        int a_vals_row_1 = blockIdx.y * TILE_DIM + ((tid + 256) / 16);
        int a_vals_col_1 = t * (TILE_DIM / 2) + ((tid + 256) % 16);

        smem_A_vals[tid / 16][tid % 16] = A_vals[a_vals_row_0 * (n / 2) + a_vals_col_0];
        smem_A_vals[(tid + 256) / 16][(tid + 256) % 16] = A_vals[a_vals_row_1 * (n / 2) + a_vals_col_1];

        // ----------------------------------------------------
        // Cooperative load of A_meta into shared memory (32x8 = 256 bytes)
        // 256 threads load exactly 1 byte each.
        // FIXED ADDRESS CALCULATION:
        // ----------------------------------------------------
        int a_meta_row = blockIdx.y * TILE_DIM + (tid / 8);
        int a_meta_col = t * (TILE_DIM / 8) + (tid % 8);
        smem_A_meta[tid / 8][tid % 8] = A_meta[a_meta_row * (n / 8) + a_meta_col];

        // ----------------------------------------------------
        // Cooperative load of B into shared memory (32x32 = 1024 elements)
        // 256 threads load 4 elements each.
        // ----------------------------------------------------
        int b_row_base = t * TILE_DIM;
        int b_col_base = blockIdx.x * TILE_DIM;
        
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int load_idx = tid + i * 256; // 0 to 1023
            int b_r = load_idx / TILE_DIM;
            int b_c = load_idx % TILE_DIM;
            smem_B[b_r][b_c] = B[(b_row_base + b_r) * n + (b_col_base + b_c)];
        }

        __syncthreads();

        // ----------------------------------------------------
        // Compute 2x2 sub-tile using metadata decoding
        // Each tile traverses K dimension in steps of 4 (8 groups per tile)
        // ----------------------------------------------------
        int local_r0 = threadIdx.y * 2;
        int local_r1 = threadIdx.y * 2 + 1;
        int local_c0 = threadIdx.x * 2;
        int local_c1 = threadIdx.x * 2 + 1;

        #pragma unroll
        for (int g = 0; g < TILE_DIM / 4; ++g) { // 8 groups of 4
            // Decode metadata for row 0
            uint8_t meta_byte_r0 = smem_A_meta[local_r0][g / 2];
            int shift_r0 = (g % 2) * 4;
            int m0_r0 = (meta_byte_r0 >> shift_r0) & 0x3;
            int m1_r0 = (meta_byte_r0 >> (shift_r0 + 2)) & 0x3;

            float val0_r0 = smem_A_vals[local_r0][g * 2 + 0];
            float val1_r0 = smem_A_vals[local_r0][g * 2 + 1];

            int k0_r0 = g * 4 + m0_r0;
            int k1_r0 = g * 4 + m1_r0;

            c00 += val0_r0 * smem_B[k0_r0][local_c0] + val1_r0 * smem_B[k1_r0][local_c0];
            c01 += val0_r0 * smem_B[k0_r0][local_c1] + val1_r0 * smem_B[k1_r0][local_c1];

            // Decode metadata for row 1
            uint8_t meta_byte_r1 = smem_A_meta[local_r1][g / 2];
            int shift_r1 = (g % 2) * 4;
            int m0_r1 = (meta_byte_r1 >> shift_r1) & 0x3;
            int m1_r1 = (meta_byte_r1 >> (shift_r1 + 2)) & 0x3;

            float val0_r1 = smem_A_vals[local_r1][g * 2 + 0];
            float val1_r1 = smem_A_vals[local_r1][g * 2 + 1];

            int k0_r1 = g * 4 + m0_r1;
            int k1_r1 = g * 4 + m1_r1;

            c10 += val0_r1 * smem_B[k0_r1][local_c0] + val1_r1 * smem_B[k1_r1][local_c0];
            c11 += val0_r1 * smem_B[k0_r1][local_c1] + val1_r1 * smem_B[k1_r1][local_c1];
        }

        __syncthreads();
    }

    if (row_c < n && col_c < n) {
        C[row_c * n + col_c] = c00;
        C[row_c * n + col_c + 1] = c01;
        C[(row_c + 1) * n + col_c] = c10;
        C[(row_c + 1) * n + col_c + 1] = c11;
    }
}

// ==========================================================
// CPU Verification & Main Harness
// ==========================================================

void verify_pascal_sparse(const float* A_vals, const uint8_t* A_meta, const float* B, const float* C_gpu, int n) {
    float max_err = 0.0f;
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            float c_val = 0.0f;
            for (int g = 0; g < n / 4; ++g) {
                uint8_t meta_byte = A_meta[r * (n / 8) + (g / 2)];
                int shift = (g % 2) * 4;
                int m0 = (meta_byte >> shift) & 0x3;
                int m1 = (meta_byte >> (shift + 2)) & 0x3;

                float val0 = A_vals[r * (n / 2) + g * 2 + 0];
                float val1 = A_vals[r * (n / 2) + g * 2 + 1];

                int k0 = g * 4 + m0;
                int k1 = g * 4 + m1;

                c_val += val0 * B[k0 * n + c] + val1 * B[k1 * n + c];
            }
            float err = fabs(C_gpu[r * n + c] - c_val);
            if (err > max_err) max_err = err;
        }
    }
    printf("Pascal Software Sparse GEMM Verification - Max Error: %.3e\n", max_err);
    if (max_err < 1e-4) {
        printf("Correctness: PASS\n");
    } else {
        printf("Correctness: FAIL\n");
    }
}

int main() {
    int n = N;
    size_t size_A_vals = n * (n / 2) * sizeof(float);
    size_t size_A_meta = n * (n / 8) * sizeof(uint8_t);
    size_t size_B = n * n * sizeof(float);
    size_t size_C = n * n * sizeof(float);

    float *h_A_vals = (float*)malloc(size_A_vals);
    uint8_t *h_A_meta = (uint8_t*)malloc(size_A_meta);
    float *h_B = (float*)malloc(size_B);
    float *h_C = (float*)malloc(size_C);

    srand(42);
    for (int i = 0; i < n * (n / 2); ++i) h_A_vals[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    for (int i = 0; i < n * n; ++i) h_B[i] = ((float)rand() / RAND_MAX) * 2.0f - 1.0f;
    
    // Generate valid 2:4 metadata (indices 0..3)
    for (int i = 0; i < n * (n / 8); ++i) {
        int m0_g0 = 0, m1_g0 = 1; // group 0 indices
        int m0_g1 = 1, m1_g1 = 2; // group 1 indices
        h_A_meta[i] = (m0_g0) | (m1_g0 << 2) | (m0_g1 << 4) | (m1_g1 << 6);
    }

    float *d_A_vals, *d_B, *d_C;
    uint8_t *d_A_meta;
    CHECK_CUDA(cudaMalloc(&d_A_vals, size_A_vals));
    CHECK_CUDA(cudaMalloc(&d_A_meta, size_A_meta));
    CHECK_CUDA(cudaMalloc(&d_B, size_B));
    CHECK_CUDA(cudaMalloc(&d_C, size_C));

    CHECK_CUDA(cudaMemcpy(d_A_vals, h_A_vals, size_A_vals, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A_meta, h_A_meta, size_A_meta, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid((n + TILE_DIM - 1) / TILE_DIM, (n + TILE_DIM - 1) / TILE_DIM);

    // Warmup
    pascal_sparse_gemm_fp32<<<grid, block>>>(d_A_vals, d_A_meta, d_B, d_C, n);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Benchmark
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    
    CHECK_CUDA(cudaEventRecord(start));
    int iters = 20;
    for (int i = 0; i < iters; ++i) {
        pascal_sparse_gemm_fp32<<<grid, block>>>(d_A_vals, d_A_meta, d_B, d_C, n);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    float avg_ms = ms / iters;
    double flop = 2.0 * (double)n * (double)n * (double)(n / 2); // 2:4 sparsity halves MACs
    double gflops = (flop / (avg_ms * 1e-3)) / 1e9;

    printf("================================================================\n");
    printf("  Pascal SM 6.1 Software-Emulated 2:4 Sparse GEMM Benchmark\n");
    printf("  Matrix Size: %d x %d (FP32)\n", n, n);
    printf("================================================================\n");
    printf("  Avg Time: %.2f ms | Performance: %.2f GFLOPS\n", avg_ms, gflops);
    printf("================================================================\n");

    CHECK_CUDA(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));
    verify_pascal_sparse(h_A_vals, h_A_meta, h_B, h_C, n);

    CHECK_CUDA(cudaFree(d_A_vals));
    CHECK_CUDA(cudaFree(d_A_meta));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    free(h_A_vals);
    free(h_A_meta);
    free(h_B);
    free(h_C);

    return 0;
}
