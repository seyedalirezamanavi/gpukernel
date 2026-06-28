#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

#define BLOCK_M 128
#define BLOCK_N 128
#define BLOCK_K 32

#define WARP_M 64
#define WARP_N 32

#define WARPS_PER_BLOCK 8
#define THREADS_PER_BLOCK 256
#define PAD 8

#define WARMUP_ITERS 10
#define BENCH_ITERS 50
#define N_DEFAULT 8192

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

#define CHECK_CUBLAS(call) { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error in %s:%d: %d\n", __FILE__, __LINE__, status); \
        exit(EXIT_FAILURE); \
    } \
}

// ==========================================================
// Conversion Kernels
// ==========================================================

__global__ void convert_fp32_to_fp16(const float* __restrict__ input, half* __restrict__ output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = __float2half(input[idx]);
    }
}

__global__ void convert_fp16_to_fp32(const half* __restrict__ input, float* __restrict__ output, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        output[idx] = __half2float(input[idx]);
    }
}

// ==========================================================
// WMMA Kernels
// ==========================================================

// Kernel 1: WMMA with FP32 Accumulator
__global__ void wmma_gemm_fp32acc(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ half smem_A[BLOCK_M][BLOCK_K + PAD];
    __shared__ half smem_B[BLOCK_K][BLOCK_N + PAD];

    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / 4; // 0 or 1
    int warp_col = warp_id % 4; // 0..3

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag[WARP_M / WMMA_M][WARP_N / WMMA_N];

    #pragma unroll
    for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
            wmma::fill_fragment(c_frag[mi][nj], 0.0f);
        }
    }

    int total_elements_A = BLOCK_M * BLOCK_K;
    int total_elements_B = BLOCK_K * BLOCK_N;

    for (int k_step = 0; k_step < K; k_step += BLOCK_K) {
        // Cooperative load A into shared memory
        for (int i = threadIdx.x; i < total_elements_A; i += THREADS_PER_BLOCK) {
            int row = i / BLOCK_K;
            int col = i % BLOCK_K;
            int global_row = blockIdx.y * BLOCK_M + row;
            int global_col = k_step + col;
            smem_A[row][col] = (global_row < M && global_col < K) ? A[global_row * K + global_col] : __float2half(0.0f);
        }

        // Cooperative load B into shared memory
        for (int i = threadIdx.x; i < total_elements_B; i += THREADS_PER_BLOCK) {
            int row = i / BLOCK_N;
            int col = i % BLOCK_N;
            int global_row = k_step + row;
            int global_col = blockIdx.x * BLOCK_N + col;
            smem_B[row][col] = (global_row < K && global_col < N) ? B[global_row * N + global_col] : __float2half(0.0f);
        }

        __syncthreads();

        // WMMA compute from shared memory
        #pragma unroll
        for (int kk = 0; kk < BLOCK_K / WMMA_K; ++kk) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_M / WMMA_M];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_N / WMMA_N];

            #pragma unroll
            for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
                int a_row = warp_row * WARP_M + mi * WMMA_M;
                wmma::load_matrix_sync(a_frag[mi], &smem_A[a_row][kk * WMMA_K], BLOCK_K + PAD);
            }

            #pragma unroll
            for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
                int b_col = warp_col * WARP_N + nj * WMMA_N;
                wmma::load_matrix_sync(b_frag[nj], &smem_B[kk * WMMA_K][b_col], BLOCK_N + PAD);
            }

            #pragma unroll
            for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
                    wmma::mma_sync(c_frag[mi][nj], a_frag[mi], b_frag[nj], c_frag[mi][nj]);
                }
            }
        }

        __syncthreads();
    }

    // Store results to global memory
    #pragma unroll
    for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
            int c_row = blockIdx.y * BLOCK_M + warp_row * WARP_M + mi * WMMA_M;
            int c_col = blockIdx.x * BLOCK_N + warp_col * WARP_N + nj * WMMA_N;
            if (c_row < M && c_col < N) {
                wmma::store_matrix_sync(&C[c_row * N + c_col], c_frag[mi][nj], N, wmma::mem_row_major);
            }
        }
    }
}

// Kernel 2: WMMA with FP16 Accumulator
__global__ void wmma_gemm_fp16acc(const half* __restrict__ A, const half* __restrict__ B, half* __restrict__ C, int M, int N, int K) {
    __shared__ half smem_A[BLOCK_M][BLOCK_K + PAD];
    __shared__ half smem_B[BLOCK_K][BLOCK_N + PAD];

    int warp_id = threadIdx.x / 32;
    int warp_row = warp_id / 4; // 0 or 1
    int warp_col = warp_id % 4; // 0..3

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag[WARP_M / WMMA_M][WARP_N / WMMA_N];

    #pragma unroll
    for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
            wmma::fill_fragment(c_frag[mi][nj], __float2half(0.0f));
        }
    }

    int total_elements_A = BLOCK_M * BLOCK_K;
    int total_elements_B = BLOCK_K * BLOCK_N;

    for (int k_step = 0; k_step < K; k_step += BLOCK_K) {
        // Cooperative load A into shared memory
        for (int i = threadIdx.x; i < total_elements_A; i += THREADS_PER_BLOCK) {
            int row = i / BLOCK_K;
            int col = i % BLOCK_K;
            int global_row = blockIdx.y * BLOCK_M + row;
            int global_col = k_step + col;
            smem_A[row][col] = (global_row < M && global_col < K) ? A[global_row * K + global_col] : __float2half(0.0f);
        }

        // Cooperative load B into shared memory
        for (int i = threadIdx.x; i < total_elements_B; i += THREADS_PER_BLOCK) {
            int row = i / BLOCK_N;
            int col = i % BLOCK_N;
            int global_row = k_step + row;
            int global_col = blockIdx.x * BLOCK_N + col;
            smem_B[row][col] = (global_row < K && global_col < N) ? B[global_row * N + global_col] : __float2half(0.0f);
        }

        __syncthreads();

        // WMMA compute from shared memory
        #pragma unroll
        for (int kk = 0; kk < BLOCK_K / WMMA_K; ++kk) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag[WARP_M / WMMA_M];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[WARP_N / WMMA_N];

            #pragma unroll
            for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
                int a_row = warp_row * WARP_M + mi * WMMA_M;
                wmma::load_matrix_sync(a_frag[mi], &smem_A[a_row][kk * WMMA_K], BLOCK_K + PAD);
            }

            #pragma unroll
            for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
                int b_col = warp_col * WARP_N + nj * WMMA_N;
                wmma::load_matrix_sync(b_frag[nj], &smem_B[kk * WMMA_K][b_col], BLOCK_N + PAD);
            }

            #pragma unroll
            for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
                #pragma unroll
                for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
                    wmma::mma_sync(c_frag[mi][nj], a_frag[mi], b_frag[nj], c_frag[mi][nj]);
                }
            }
        }

        __syncthreads();
    }

    // Store results to global memory
    #pragma unroll
    for (int mi = 0; mi < WARP_M / WMMA_M; ++mi) {
        #pragma unroll
        for (int nj = 0; nj < WARP_N / WMMA_N; ++nj) {
            int c_row = blockIdx.y * BLOCK_M + warp_row * WARP_M + mi * WMMA_M;
            int c_col = blockIdx.x * BLOCK_N + warp_col * WARP_N + nj * WMMA_N;
            if (c_row < M && c_col < N) {
                wmma::store_matrix_sync(&C[c_row * N + c_col], c_frag[mi][nj], N, wmma::mem_row_major);
            }
        }
    }
}

// ==========================================================
// Timing Infrastructure & Verification
// ==========================================================

template <typename Func>
float benchmark_kernel(Func kernel_launcher) {
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Warmup
    for (int i = 0; i < WARMUP_ITERS; ++i) {
        kernel_launcher();
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    // Benchmark
    CHECK_CUDA(cudaEventRecord(start));
    for (int i = 0; i < BENCH_ITERS; ++i) {
        kernel_launcher();
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return total_ms / BENCH_ITERS; // Return average milliseconds
}

float verify_results(const float* C_test, const float* C_ref, int total_elements) {
    float max_err = 0.0f;
    for (int i = 0; i < total_elements; ++i) {
        float err = fabs(C_test[i] - C_ref[i]);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

// ==========================================================
// Main Benchmark
// ==========================================================

int main(int argc, char** argv) {
    int N = N_DEFAULT;
    if (argc > 1) {
        N = atoi(argv[1]);
    }
    if (N % 128 != 0) {
        fprintf(stderr, "Error: N must be a multiple of 128.\n");
        return EXIT_FAILURE;
    }

    int M = N;
    int K = N;
    int total_elements = N * N;
    size_t mem_size_fp32 = total_elements * sizeof(float);
    size_t mem_size_fp16 = total_elements * sizeof(half);

    int device = 0;
    CHECK_CUDA(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    printf("================================================================\n");
    printf("  Turing WMMA Mixed-Precision GEMM Benchmark - %s\n", prop.name);
    printf("  Matrix Size: N x N = %d x %d (FP32 input)\n", N, N);
    printf("================================================================\n\n");
    printf("  Approach                    |  Time (ms)  |  TFLOPS  |  Max Error vs FP32\n");
    printf("-----------------------------+------------+---------+-------------------\n");

    // Allocate host memory
    float *h_A = (float*)malloc(mem_size_fp32);
    float *h_B = (float*)malloc(mem_size_fp32);
    float *h_C_ref = (float*)malloc(mem_size_fp32);
    float *h_C_wmma_fp32 = (float*)malloc(mem_size_fp32);
    float *h_C_cublas_tc = (float*)malloc(mem_size_fp32);
    float *h_C_wmma_fp16_as_fp32 = (float*)malloc(mem_size_fp32);

    srand(42);
    for (int i = 0; i < total_elements; ++i) {
        h_A[i] = ((float)rand() / RAND_MAX) * 0.01f;
        h_B[i] = ((float)rand() / RAND_MAX) * 0.01f;
    }

    // Allocate device memory
    float *d_A_fp32, *d_B_fp32, *d_C_ref, *d_C_wmma_fp32, *d_C_cublas_tc, *d_C_wmma_fp16_as_fp32;
    half *d_A_fp16, *d_B_fp16, *d_C_wmma_fp16;

    CHECK_CUDA(cudaMalloc(&d_A_fp32, mem_size_fp32));
    CHECK_CUDA(cudaMalloc(&d_B_fp32, mem_size_fp32));
    CHECK_CUDA(cudaMalloc(&d_C_ref, mem_size_fp32));
    CHECK_CUDA(cudaMalloc(&d_C_wmma_fp32, mem_size_fp32));
    CHECK_CUDA(cudaMalloc(&d_C_cublas_tc, mem_size_fp32));
    CHECK_CUDA(cudaMalloc(&d_C_wmma_fp16_as_fp32, mem_size_fp32));

    CHECK_CUDA(cudaMalloc(&d_A_fp16, mem_size_fp16));
    CHECK_CUDA(cudaMalloc(&d_B_fp16, mem_size_fp16));
    CHECK_CUDA(cudaMalloc(&d_C_wmma_fp16, mem_size_fp16));

    CHECK_CUDA(cudaMemcpy(d_A_fp32, h_A, mem_size_fp32, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B_fp32, h_B, mem_size_fp32, cudaMemcpyHostToDevice));

    // Convert FP32 to FP16 on device
    int conv_threads = 256;
    int conv_grid = (total_elements + conv_threads - 1) / conv_threads;
    convert_fp32_to_fp16<<<conv_grid, conv_threads>>>(d_A_fp32, d_A_fp16, total_elements);
    convert_fp32_to_fp16<<<conv_grid, conv_threads>>>(d_B_fp32, d_B_fp16, total_elements);
    CHECK_CUDA(cudaDeviceSynchronize());

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    const float alpha = 1.0f;
    const float beta = 0.0f;

    double flop = 2.0 * (double)M * (double)N * (double)K;

    // 1. cuBLAS FP32 (SIMT baseline)
    float time_cublas_fp32 = benchmark_kernel([&]() {
        cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B_fp32, N, d_A_fp32, K, &beta, d_C_ref, N);
    });
    double tflops_cublas_fp32 = (flop / (time_cublas_fp32 * 1e-3)) / 1e12;
    CHECK_CUDA(cudaMemcpy(h_C_ref, d_C_ref, mem_size_fp32, cudaMemcpyDeviceToHost));
    printf("  cuBLAS FP32 (SIMT)          | %9.2f  | %6.2f  |  (reference)\n", time_cublas_fp32, tflops_cublas_fp32);

    // 2. cuBLAS Tensor Core mixed precision
    CHECK_CUBLAS(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));
    float time_cublas_tc = benchmark_kernel([&]() {
        cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, 
                     d_B_fp16, CUDA_R_16F, N, 
                     d_A_fp16, CUDA_R_16F, K, 
                     &beta, 
                     d_C_cublas_tc, CUDA_R_32F, N, 
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    });
    double tflops_cublas_tc = (flop / (time_cublas_tc * 1e-3)) / 1e12;
    CHECK_CUDA(cudaMemcpy(h_C_cublas_tc, d_C_cublas_tc, mem_size_fp32, cudaMemcpyDeviceToHost));
    float err_cublas_tc = verify_results(h_C_cublas_tc, h_C_ref, total_elements);
    printf("  cuBLAS Tensor Core (FP16)   | %9.2f  | %6.2f  |  %.3e\n", time_cublas_tc, tflops_cublas_tc, err_cublas_tc);

    // 3. Custom WMMA FP32 acc
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N, (M + BLOCK_M - 1) / BLOCK_M);
    dim3 block(THREADS_PER_BLOCK);
    float time_wmma_fp32 = benchmark_kernel([&]() {
        wmma_gemm_fp32acc<<<grid, block>>>(d_A_fp16, d_B_fp16, d_C_wmma_fp32, M, N, K);
    });
    double tflops_wmma_fp32 = (flop / (time_wmma_fp32 * 1e-3)) / 1e12;
    CHECK_CUDA(cudaMemcpy(h_C_wmma_fp32, d_C_wmma_fp32, mem_size_fp32, cudaMemcpyDeviceToHost));
    float err_wmma_fp32 = verify_results(h_C_wmma_fp32, h_C_ref, total_elements);
    printf("  Custom WMMA (FP32 acc)      | %9.2f  | %6.2f  |  %.3e\n", time_wmma_fp32, tflops_wmma_fp32, err_wmma_fp32);

    // 4. Custom WMMA FP16 acc
    float time_wmma_fp16 = benchmark_kernel([&]() {
        wmma_gemm_fp16acc<<<grid, block>>>(d_A_fp16, d_B_fp16, d_C_wmma_fp16, M, N, K);
    });
    double tflops_wmma_fp16 = (flop / (time_wmma_fp16 * 1e-3)) / 1e12;
    convert_fp16_to_fp32<<<conv_grid, conv_threads>>>(d_C_wmma_fp16, d_C_wmma_fp16_as_fp32, total_elements);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_C_wmma_fp16_as_fp32, d_C_wmma_fp16_as_fp32, mem_size_fp32, cudaMemcpyDeviceToHost));
    float err_wmma_fp16 = verify_results(h_C_wmma_fp16_as_fp32, h_C_ref, total_elements);
    printf("  Custom WMMA (FP16 acc)      | %9.2f  | %6.2f  |  %.3e\n", time_wmma_fp16, tflops_wmma_fp16, err_wmma_fp16);

    printf("================================================================\n");

    // Clean up
    CHECK_CUBLAS(cublasDestroy(handle));

    CHECK_CUDA(cudaFree(d_A_fp32));
    CHECK_CUDA(cudaFree(d_B_fp32));
    CHECK_CUDA(cudaFree(d_C_ref));
    CHECK_CUDA(cudaFree(d_C_wmma_fp32));
    CHECK_CUDA(cudaFree(d_C_cublas_tc));
    CHECK_CUDA(cudaFree(d_C_wmma_fp16_as_fp32));
    CHECK_CUDA(cudaFree(d_A_fp16));
    CHECK_CUDA(cudaFree(d_B_fp16));
    CHECK_CUDA(cudaFree(d_C_wmma_fp16));

    free(h_A);
    free(h_B);
    free(h_C_ref);
    free(h_C_wmma_fp32);
    free(h_C_cublas_tc);
    free(h_C_wmma_fp16_as_fp32);

    return 0;
}
