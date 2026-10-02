#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <cuda_fp16.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>

#include "kernels.cuh"
#include "../cuda_utils.cuh"

namespace
{

/* x -> fp16(x) (round to nearest even), stored as float, and the FP16 copy */
__global__ void round_to_fp16(float * X, __half * H, const size_t count)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx < count) {
        const __half h = __float2half_rn(X[idx]);
        H[idx] = h;
        X[idx] = __half2float(h);
    }
}

struct AbsOp
{
    __host__ __device__ float operator()(const float x) const { return fabsf(x); }
};

}


void gram_fp16(cublasHandle_t handle, float * d_X, const size_t n, const uint32_t d, float * d_G)
{
    const size_t count = n*d;
    thrust::device_ptr<float> x(d_X);
    const float max_abs = thrust::transform_reduce(thrust::device, x, x + count, AbsOp{}, 0.0f, thrust::maximum<float>());
    if (!(max_abs <= 65504.0f)) {
        char msg[256];
        snprintf(msg, sizeof(msg), "fp16 needs |x| <= 65504, but the data has |x| = %g "
                                   "(use z-score normalization or scale the data)", static_cast<double>(max_abs));
        throw std::invalid_argument(msg);
    }
    __half * d_H;
    CHECK_CUDA_ERROR(cudaMalloc(&d_H, sizeof(__half)*count));
    round_to_fp16<<<(count + 255)/256, 256>>>(d_X, d_H, count);
    /* Row-major X (n x d) is column-major X^T (d x n): G = (X^T)^T X^T, n x n */
    const float one = 1.0f, zero = 0.0f;
    CHECK_CUBLAS_ERROR(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, d, &one,
                                    d_H, CUDA_R_16F, d, d_H, CUDA_R_16F, d, &zero,
                                    d_G, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    CHECK_CUDA_ERROR(cudaFree(d_H));
}
