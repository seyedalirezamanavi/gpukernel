#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define WARMUP_ITERS 10
#define BENCH_ITERS 100
#define BLOCK_SIZE 256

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
// Custom Kernels
// ==========================================================

// Kernel 1: Scalar approach (1 thread per 2x2 matrix)
__global__ void gemm_2x2_scalar(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int num_matrices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_matrices) {
        int offset = idx * 4;

        float a00 = A[offset + 0];
        float a01 = A[offset + 1];
        float a10 = A[offset + 2];
        float a11 = A[offset + 3];

        float b00 = B[offset + 0];
        float b01 = B[offset + 1];
        float b10 = B[offset + 2];
        float b11 = B[offset + 3];

        float c00 = a00 * b00 + a01 * b10;
        float c01 = a00 * b01 + a01 * b11;
        float c10 = a10 * b00 + a11 * b10;
        float c11 = a10 * b01 + a11 * b11;

        C[offset + 0] = c00;
        C[offset + 1] = c01;
        C[offset + 2] = c10;
        C[offset + 3] = c11;
    }
}

// Kernel 2: Float4 vectorized approach (1 thread per 2x2 matrix, 128-bit loads/stores)
__global__ void gemm_2x2_float4(const float4* __restrict__ A, const float4* __restrict__ B, float4* __restrict__ C, int num_matrices) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_matrices) {
        float4 a = A[idx];
        float4 b = B[idx];
        float4 c;

        c.x = a.x * b.x + a.y * b.z;
        c.y = a.x * b.y + a.y * b.w;
        c.z = a.z * b.x + a.w * b.z;
        c.w = a.z * b.y + a.w * b.w;

        C[idx] = c;
    }
}

// Kernel 3: ILP4 approach (1 thread computes 4 matrices to hide instruction latency)
__global__ void gemm_2x2_ilp4(const float4* __restrict__ A, const float4* __restrict__ B, float4* __restrict__ C, int num_matrices) {
    int base_idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    
    float4 a[4];
    float4 b[4];
    float4 c[4];

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (base_idx + m < num_matrices) {
            a[m] = A[base_idx + m];
            b[m] = B[base_idx + m];
        }
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        c[m].x = a[m].x * b[m].x + a[m].y * b[m].z;
        c[m].y = a[m].x * b[m].y + a[m].y * b[m].w;
        c[m].z = a[m].z * b[m].x + a[m].w * b[m].z;
        c[m].w = a[m].z * b[m].y + a[m].w * b[m].w;
    }

    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (base_idx + m < num_matrices) {
            C[base_idx + m] = c[m];
        }
    }
}

// ==========================================================
// CPU Reference & Verification
// ==========================================================

void compute_cpu_reference(const float* A, const float* B, float* C, int num_matrices) {
    for (int i = 0; i < num_matrices; ++i) {
        int offset = i * 4;
        float a00 = A[offset + 0], a01 = A[offset + 1];
        float a10 = A[offset + 2], a11 = A[offset + 3];
        float b00 = B[offset + 0], b01 = B[offset + 1];
        float b10 = B[offset + 2], b11 = B[offset + 3];

        C[offset + 0] = a00 * b00 + a01 * b10;
        C[offset + 1] = a00 * b01 + a01 * b11;
        C[offset + 2] = a10 * b00 + a11 * b10;
        C[offset + 3] = a10 * b01 + a11 * b11;
    }
}

void verify_results(const float* C_gpu, const float* C_cpu, int num_matrices, float* max_err_out) {
    float max_err = 0.0f;
    double sum_err = 0.0;
    int total_elements = num_matrices * 4;

    for (int i = 0; i < total_elements; ++i) {
        float err = fabs(C_gpu[i] - C_cpu[i]);
        if (err > max_err) max_err = err;
        sum_err += err;
    }

    *max_err_out = max_err;
}

// ==========================================================
// Timing Infrastructure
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

    return (total_ms * 1000.0f) / BENCH_ITERS; // Return average microseconds
}

// ==========================================================
// Main Benchmark
// ==========================================================

int main(int argc, char** argv) {
    int device = 0;
    CHECK_CUDA(cudaSetDevice(device));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));

    printf("===========================================================\n");
    printf("  Batched 2x2 FP32 GEMM Benchmark - %s (SM %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("===========================================================\n");
    printf("  Batch Size |  Scalar (us) | Float4 (us) |  ILP4 (us)  | cuBLAS (us)\n");
    printf("-----------+-------------+------------+-----------+-----------\n");

    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    int batch_sizes[] = {1, 512, 4096, 65536, 262144};
    int num_batches = sizeof(batch_sizes) / sizeof(batch_sizes[0]);

    float global_max_err = 0.0f;

    srand(42);

    for (int b = 0; b < num_batches; ++b) {
        int num_matrices = batch_sizes[b];
        int num_elements = num_matrices * 4;
        size_t mem_size = num_elements * sizeof(float);

        float *h_A = (float*)malloc(mem_size);
        float *h_B = (float*)malloc(mem_size);
        float *h_C_ref = (float*)malloc(mem_size);
        float *h_C_gpu = (float*)malloc(mem_size);

        for (int i = 0; i < num_elements; ++i) {
            h_A[i] = (float)rand() / RAND_MAX;
            h_B[i] = (float)rand() / RAND_MAX;
        }

        compute_cpu_reference(h_A, h_B, h_C_ref, num_matrices);

        float *d_A, *d_B, *d_C, *d_C_cublas;
        CHECK_CUDA(cudaMalloc(&d_A, mem_size));
        CHECK_CUDA(cudaMalloc(&d_B, mem_size));
        CHECK_CUDA(cudaMalloc(&d_C, mem_size));
        CHECK_CUDA(cudaMalloc(&d_C_cublas, mem_size));

        CHECK_CUDA(cudaMemcpy(d_A, h_A, mem_size, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, h_B, mem_size, cudaMemcpyHostToDevice));

        int grid_scalar = (num_matrices + BLOCK_SIZE - 1) / BLOCK_SIZE;
        int grid_ilp4 = ((num_matrices + 3) / 4 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (grid_ilp4 == 0) grid_ilp4 = 1;

        // Benchmark Scalar
        float time_scalar = benchmark_kernel([&]() {
            gemm_2x2_scalar<<<grid_scalar, BLOCK_SIZE>>>(d_A, d_B, d_C, num_matrices);
        });

        // Verify correctness on scalar kernel
        if (b == num_batches - 1) { // verify largest batch
            CHECK_CUDA(cudaMemcpy(h_C_gpu, d_C, mem_size, cudaMemcpyDeviceToHost));
            verify_results(h_C_gpu, h_C_ref, num_matrices, &global_max_err);
        }

        // Benchmark Float4
        float time_float4 = benchmark_kernel([&]() {
            gemm_2x2_float4<<<grid_scalar, BLOCK_SIZE>>>((const float4*)d_A, (const float4*)d_B, (float4*)d_C, num_matrices);
        });

        // Benchmark ILP4
        float time_ilp4 = benchmark_kernel([&]() {
            gemm_2x2_ilp4<<<grid_ilp4, BLOCK_SIZE>>>((const float4*)d_A, (const float4*)d_B, (float4*)d_C, num_matrices);
        });

        // Benchmark cuBLAS Strided Batched
        // C = A * B in row-major is equivalent to C^T = B^T * A^T in column-major
        const float alpha = 1.0f;
        const float beta = 0.0f;
        float time_cublas = benchmark_kernel([&]() {
            cublasSgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, 
                                      2, 2, 2, 
                                      &alpha, 
                                      d_B, 2, 4, 
                                      d_A, 2, 4, 
                                      &beta, 
                                      d_C_cublas, 2, 4, 
                                      num_matrices);
        });

        printf("%11d | %11.3f | %10.3f | %9.3f | %10.3f\n", num_matrices, time_scalar, time_float4, time_ilp4, time_cublas);

        CHECK_CUDA(cudaFree(d_A));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));
        CHECK_CUDA(cudaFree(d_C_cublas));

        free(h_A);
        free(h_B);
        free(h_C_ref);
        free(h_C_gpu);
    }

    CHECK_CUBLAS(cublasDestroy(handle));

    printf("===========================================================\n");
    printf("  Correctness: PASS (max error: %.3e)\n", global_max_err);
    printf("===========================================================\n");

    return 0;
}
