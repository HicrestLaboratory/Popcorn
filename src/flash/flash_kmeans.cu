#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>

#include <cuda_fp16.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/transform_reduce.h>

#include "../cuda_utils.cuh"
#include "../include/colors.h"
#include "../kernels/kernels.cuh"
#include "flash_kmeans.cuh"

namespace
{

int round_up(const size_t x, const int m)
{
    return static_cast<int>(((x + m - 1) / m) * m);
}


/* kappa(x, x) from ||x||^2, for the constant term of the objective */
struct KernelDiagOp
{
    const float * sqnorms;
    const FlashKernelParams params;

    __host__ __device__
    double operator()(const flash_index_t p) const
    {
        const float s = sqnorms[p];
        switch (params.type) {
            case FlashKernelType::linear:     return s;
            case FlashKernelType::polynomial: return powf(params.gamma*s + params.coef0, params.degree);
            case FlashKernelType::sigmoid:    return tanhf(params.gamma*s + params.coef0);
            default:                          return 1.0;
        }
    }
};

/* Square of a stored point value (float or half) */
struct SquareOp
{
    const void * P;
    const bool half;

    __device__
    float operator()(const flash_index_t idx) const
    {
        const float x = half ? __half2float(static_cast<const __half*>(P)[idx])
                             : static_cast<const float*>(P)[idx];
        return x*x;
    }
};



struct RowOffsetOp
{
    const flash_index_t ld;

    __host__ __device__
    flash_index_t operator()(const flash_index_t row) const
    {
        return row*ld;
    }
};

struct RowEndOp
{
    const flash_index_t ld;
    const flash_index_t len;

    __host__ __device__
    flash_index_t operator()(const flash_index_t row) const
    {
        return row*ld + len;
    }
};

/* D(p, c) = -2 E(p, c) + c~_c; empty clusters are never selected */
struct DistanceOp
{
    const float * E;
    const float * ctilde;
    const uint32_t * clusters_len;
    const flash_index_t k_pad;

    __host__ __device__
    float operator()(const flash_index_t idx) const
    {
        const int c = idx % k_pad;
        return (clusters_len[c] == 0) ? INFINITY : -2.0f*E[idx] + ctilde[c];
    }
};

struct ArgminValueOp
{
    __host__ __device__
    double operator()(const cub::KeyValuePair<int, float>& kv) const
    {
        return kv.value;
    }
};


/* Round to TF32 (round to nearest, ties away from zero), kept as float bits */
__global__ void round_to_tf32(float * P, const size_t count)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx < count) {
        uint32_t u;
        asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(u) : "f"(P[idx]));
        P[idx] = __uint_as_float(u);
    }
}

/* Convert to FP16 (round to nearest even) */
__global__ void convert_to_fp16(const float * P, __half * H, const size_t count)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx < count) {
        H[idx] = __float2half_rn(P[idx]);
    }
}

__global__ void iota(int32_t * x, const size_t n)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx < n) {
        x[idx] = static_cast<int32_t>(idx);
    }
}

/* perm_next[s] = perm[order[s]]; clusters[s] = sorted_keys[s]; gather sorted
 * rows (row_vecs 16-byte vectors per row) and norms */
__global__ void gather_sorted(const int32_t * order, const int32_t * perm, const int32_t * sorted_keys,
                              int32_t * perm_next, int32_t * clusters,
                              const uint4 * P0, uint4 * P, const float * sqnorms0, float * sqnorms,
                              const size_t n, const int row_vecs)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    const size_t s = idx / row_vecs;
    const int f = idx % row_vecs;
    if (s < n) {
        const int32_t src = perm[order[s]];
        P[s*row_vecs + f] = P0[static_cast<size_t>(src)*row_vecs + f];
        if (f == 0) {
            perm_next[s] = src;
            clusters[s] = sorted_keys[s];
            sqnorms[s] = sqnorms0[src];
        }
    }
}

/* First and last cluster of each block of FLASH_B sorted points */
__global__ void block_cluster_range(const int32_t * clusters, int32_t * cfirst, int32_t * clast,
                                    const size_t n, const int n_blocks)
{
    const int b = threadIdx.x + blockIdx.x*blockDim.x;
    if (b < n_blocks) {
        const size_t first = static_cast<size_t>(b)*FLASH_B;
        const size_t last = std::min(first + FLASH_B - 1, n - 1);
        cfirst[b] = clusters[first];
        clast[b] = clusters[last];
    }
}

__global__ void compute_inv_len(const uint32_t * clusters_len, float * inv_len,
                                const uint32_t k, const int k_pad)
{
    const int c = threadIdx.x + blockIdx.x*blockDim.x;
    if (c < k_pad) {
        inv_len[c] = (c < k && clusters_len[c] > 0) ? 1.0f / static_cast<float>(clusters_len[c]) : 0.0f;
    }
}

/* c~_c = (1/|c|) sum_{p in c} E(p, c) */
__global__ void accumulate_ctilde(const float * E, const int32_t * clusters, const float * inv_len,
                                  float * ctilde, const size_t n, const int k_pad)
{
    const size_t p = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (p < n) {
        const int c = clusters[p];
        atomicAdd(ctilde + c, E[p*k_pad + c]*inv_len[c]);
    }
}

__global__ void fill_value(float * x, const float value, const int count)
{
    const int i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i < count) {
        x[i] = value;
    }
}

/* F(perm[s], c) = E(s, c): rows from sorted to input order */
__global__ void unsort_rows(const float * E, const int32_t * perm, float * F,
                            const size_t n, const uint32_t k, const int k_pad)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    const size_t s = idx / k;
    const uint32_t c = idx % k;
    if (s < n) {
        F[static_cast<size_t>(perm[s])*k + c] = E[s*k_pad + c];
    }
}

__global__ void update_clusters(const cub::KeyValuePair<int, float> * argmin, int32_t * labels,
                                uint32_t * clusters_len, const size_t n)
{
    const size_t p = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (p < n) {
        const int c = argmin[p].key;
        labels[p] = c;
        atomicAdd(clusters_len + c, 1u);
    }
}

/* Sort keys for the first instance of a group: labels in input order, -1 -> R */
__global__ void stacked_sort_keys(const int32_t * labels, int32_t * keys, const size_t n, const int32_t R)
{
    const size_t a = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (a < n) {
        const int32_t c = labels[a];
        keys[a] = (c >= 0) ? c : R;
    }
}

/* rows(p, g) = row in the group of the cluster of sorted point p in instance
 * inst[g] (-1: no cluster, or padding); one bit per window of each block */
__global__ void stacked_rows(const int32_t * labels, const int32_t * perm, const uint32_t * inst,
                             const uint32_t * koff, const int32_t * lrow, const uint32_t sg, const size_t n,
                             const int n_pad, int32_t * rows, uint32_t * mask, const int words)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx >= static_cast<size_t>(n_pad)*sg) {
        return;
    }
    const size_t p = idx / sg;
    const uint32_t g = idx % sg;
    int32_t r = -1;
    if (p < n) {
        const uint32_t t = inst[g];
        const int32_t c = labels[static_cast<size_t>(t)*n + perm[p]];
        if (c >= 0) {
            r = lrow[koff[t] + c];
        }
    }
    rows[idx] = r;
    if (r >= 0) {
        const int w = r / FLASH_WINDOW;
        atomicOr(mask + (p / FLASH_B)*words + w / 32, 1u << (w % 32));
    }
}

__global__ void window_counts(const uint32_t * mask, const int words, const int n_blocks, int32_t * count)
{
    const int b = threadIdx.x + blockIdx.x*blockDim.x;
    if (b < n_blocks) {
        int c = 0;
        for (int w = 0; w < words; ++w) {
            c += __popc(mask[b*words + w]);
        }
        count[b] = c;
    }
}

__global__ void window_lists(const uint32_t * mask, const int words, const int n_blocks, const int32_t * wptr,
                             int32_t * win)
{
    const int b = threadIdx.x + blockIdx.x*blockDim.x;
    if (b < n_blocks) {
        int pos = wptr[b];
        for (int w = 0; w < words; ++w) {
            uint32_t m = mask[b*words + w];
            while (m != 0) {
                const int bit = __ffs(m) - 1;
                win[pos++] = (w*32 + bit)*FLASH_WINDOW;
                m &= m - 1;
            }
        }
    }
}

/* F(perm[p], grow[r]) = E(p, r) for the rows r < rg of the group */
__global__ void stacked_scatter(const float * E, const int32_t * perm, const int32_t * grow, float * F,
                                const size_t n, const uint32_t rg, const int r_pad, const uint32_t R)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx < n*rg) {
        const size_t p = idx / rg;
        const uint32_t r = idx % rg;
        F[static_cast<size_t>(perm[p])*R + grow[r]] = E[p*r_pad + r];
    }
}

/* ---- delta-V mode ---- */

/* Sorted position p changed cluster */
struct FlashMovedOp
{
    const int32_t * a;
    const int32_t * b;

    __host__ __device__
    bool operator()(const int32_t p) const
    {
        return a[p] != b[p];
    }
};

/* D(p, c) = -2 F(p, c)/|c| + c~_c; empty clusters are never selected */
struct DeltaDistanceOp
{
    const float * F;
    const float * inv_len;
    const float * ctilde;
    const uint32_t * clusters_len;
    const flash_index_t k_pad;

    __host__ __device__
    float operator()(const flash_index_t idx) const
    {
        const int c = idx % k_pad;
        return (clusters_len[c] == 0) ? INFINITY : -2.0f*F[idx]*inv_len[c] + ctilde[c];
    }
};

struct FlashAbsDiffOp
{
    const float * a;
    const float * b;

    __host__ __device__
    double operator()(const size_t idx) const
    {
        return fabs(static_cast<double>(a[idx]) - static_cast<double>(b[idx]));
    }
};

struct FlashAbsOp
{
    const float * a;

    __host__ __device__
    double operator()(const size_t idx) const
    {
        return fabs(static_cast<double>(a[idx]));
    }
};

/* keys[e] = labels[moved[e]] */
__global__ void delta_gather_keys(const int32_t * moved, const int32_t * labels, int32_t * keys, const int m)
{
    const int e = threadIdx.x + blockIdx.x*blockDim.x;
    if (e < m) {
        keys[e] = labels[moved[e]];
    }
}

/* Rows of the moved points, sorted by key: Pd(s) = P(pos[s]), with norms and
 * clusters; clusters -1 for the padding s >= m (row_vecs 16-byte vectors per row) */
__global__ void delta_gather_points(const int32_t * pos, const int32_t * sorted_keys,
                                    const uint4 * P, uint4 * Pd, const float * sqnorms, float * sqnorms_d,
                                    int32_t * clusters_d, const int m, const int m_pad, const int row_vecs)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    const size_t s = idx / row_vecs;
    const int f = idx % row_vecs;
    if (s < static_cast<size_t>(m)) {
        const int32_t src = pos[s];
        Pd[s*row_vecs + f] = P[static_cast<size_t>(src)*row_vecs + f];
        if (f == 0) {
            sqnorms_d[s] = sqnorms[src];
            clusters_d[s] = sorted_keys[s];
        }
    } else if (s < static_cast<size_t>(m_pad) && f == 0) {
        clusters_d[s] = -1;
    }
}

/* c~_c += F(p, c(p))/|c|^2 */
__global__ void delta_accumulate_ctilde(const float * F, const int32_t * clusters, const float * inv_len,
                                        float * ctilde, const size_t n, const int k_pad)
{
    const size_t p = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (p < n) {
        const int c = clusters[p];
        atomicAdd(ctilde + c, F[p*k_pad + c]*inv_len[c]*inv_len[c]);
    }
}

/* Fin(perm[s], c) = F(s, c) for all k_pad columns */
__global__ void delta_unsort(const float * F, const int32_t * perm, float * Fin, const size_t n, const int k_pad)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    const size_t s = idx / k_pad;
    const int c = idx % k_pad;
    if (s < n) {
        Fin[static_cast<size_t>(perm[s])*k_pad + c] = F[idx];
    }
}

/* All pairs of blocks i <= j, in items of at most FLASH_PAIRS column blocks */
std::vector<FlashWorkItem> make_work(const int n_blocks)
{
    std::vector<FlashWorkItem> work;
    for (int j = n_blocks - 1; j >= 0; --j) {
        for (int i = 0; i <= j; i += FLASH_PAIRS) {
            work.push_back(FlashWorkItem{j, i, std::min(i + FLASH_PAIRS, j + 1)});
        }
    }
    return work;
}

}


/* Row-major n x d copy of the points */
static std::vector<float> flatten_points(Point<DATA_TYPE>** points, const size_t n, const uint32_t d)
{
    std::vector<float> flat(n*d);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) {
            flat[i*d + j] = points[i]->get(j);
        }
    }
    return flat;
}


FlashKmeans::FlashKmeans(const size_t _n, const uint32_t _d, const uint32_t _k, const float _tol,
                         Point<DATA_TYPE>** _points, const FlashKernelParams _params, const bool _zscore,
                         const FlashPrecision _precision)
    : FlashKmeans(_n, _d, _k, _tol, flatten_points(_points, _n, _d).data(), _params, _zscore, _precision)
{
    points = _points;
}


FlashKmeans::FlashKmeans(const size_t _n, const uint32_t _d, const uint32_t _k, const float _tol,
                         const DATA_TYPE * h_points, const FlashKernelParams _params, const bool _zscore,
                         const FlashPrecision _precision)
    : n(_n), d(_d), k(_k), tol(_tol),
      n_pad(round_up(_n, FLASH_B)),
      d_pad(round_up(_d, flash_bk(_precision))),
      k_pad(round_up(_k, FLASH_WINDOW)),
      n_blocks(round_up(_n, FLASH_B) / FLASH_B),
      params(_params),
      precision(_precision),
      elem_bytes(_precision == FlashPrecision::fp16 ? 2 : 4),
      points(nullptr),
      h_labels(_n),
      zscore(_zscore), d_zmean(nullptr), d_zstd(nullptr),
      score(0), cost(0), last_cost(0), kernel_diag_sum(0)
{
    /* Offsets into the n x d and n x k matrices use flash_index_t; the CUB
     * segment counts and the sort use int (one segment/item per point) */
    const size_t index_max = static_cast<size_t>(std::numeric_limits<flash_index_t>::max());
    if (static_cast<size_t>(n_pad) * static_cast<size_t>(k_pad) >= index_max ||
        static_cast<size_t>(n_pad) * static_cast<size_t>(d_pad) >= index_max ||
        static_cast<size_t>(n_pad) >= static_cast<size_t>(std::numeric_limits<int>::max())) {
        char msg[256];
        snprintf(msg, sizeof(msg), "FlashKmeans: n*k and n*d must be less than %zu with %zu-byte indices "
                                   "(configure with -DPOPCORN_FLASH_INDEX64=ON for 64-bit indices)",
                 index_max, sizeof(flash_index_t));
        throw std::invalid_argument(msg);
    }

    /* FP16 range check, before any GPU memory is allocated. With z-score
     * normalization |x| <= sqrt(n - 1), which is below 65504 for n < 4.29e9. */
    if (precision == FlashPrecision::fp16 && !_zscore) {
        float h_max = 0.0f;
        for (size_t i = 0; i < n*d; ++i) {
            h_max = std::max(h_max, std::fabs(h_points[i]));
        }
        if (!(h_max <= 65504.0f)) {
            char msg[256];
            snprintf(msg, sizeof(msg), "FlashKmeans: fp16 needs |x| <= 65504, but the data has |x| = %g "
                                       "(use z-score normalization or scale the data)", h_max);
            throw std::invalid_argument(msg);
        }
    }

    const size_t p_count = static_cast<size_t>(n_pad)*d_pad;
    float * d_Pf;   // float staging copy of the points
    CHECK_CUDA_ERROR(cudaMalloc(&d_Pf, sizeof(float)*p_count));
    CHECK_CUDA_ERROR(cudaMalloc(&d_sqnorms0, sizeof(float)*n_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_P, elem_bytes*p_count));
    CHECK_CUDA_ERROR(cudaMalloc(&d_sqnorms, sizeof(float)*n_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_clusters, sizeof(int32_t)*n_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_perm, sizeof(int32_t)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_perm_next, sizeof(int32_t)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_labels, sizeof(int32_t)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_sort_keys, sizeof(int32_t)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_iota, sizeof(int32_t)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_order, sizeof(int32_t)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_block_cfirst, sizeof(int32_t)*n_blocks));
    CHECK_CUDA_ERROR(cudaMalloc(&d_block_clast, sizeof(int32_t)*n_blocks));
    CHECK_CUDA_ERROR(cudaMalloc(&d_E, sizeof(float)*n_pad*k_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_inv_len, sizeof(float)*k_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ctilde, sizeof(float)*k_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_clusters_len, sizeof(uint32_t)*k_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_argmin, sizeof(cub::KeyValuePair<int, float>)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_cost, sizeof(double)));

    const std::vector<FlashWorkItem> work = make_work(n_blocks);
    n_work = static_cast<int>(work.size());
    CHECK_CUDA_ERROR(cudaMalloc(&d_work, sizeof(FlashWorkItem)*n_work));
    CHECK_CUDA_ERROR(cudaMemcpy(d_work, work.data(), sizeof(FlashWorkItem)*n_work, cudaMemcpyHostToDevice));

    /* Points: zero padded n_pad x d_pad matrix, rounded to TF32 or converted to FP16 */
    CHECK_CUDA_ERROR(cudaMemset(d_Pf, 0, sizeof(float)*p_count));
    CHECK_CUDA_ERROR(cudaMemset(d_P, 0, elem_bytes*p_count));
    CHECK_CUDA_ERROR(cudaMemset(d_sqnorms, 0, sizeof(float)*n_pad));
    if (_zscore) {
        float * d_tmp;
        CHECK_CUDA_ERROR(cudaMalloc(&d_tmp, sizeof(float)*n*d));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tmp, h_points, sizeof(float)*n*d, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMalloc(&d_zmean, sizeof(double)*d));
        CHECK_CUDA_ERROR(cudaMalloc(&d_zstd, sizeof(double)*d));
        zscore_normalize(d_tmp, n, d, d_zmean, d_zstd);
        CHECK_CUDA_ERROR(cudaMemcpy2D(d_Pf, sizeof(float)*d_pad, d_tmp, sizeof(float)*d,
                                      sizeof(float)*d, n, cudaMemcpyDeviceToDevice));
        CHECK_CUDA_ERROR(cudaFree(d_tmp));
    } else {
        CHECK_CUDA_ERROR(cudaMemcpy2D(d_Pf, sizeof(float)*d_pad, h_points, sizeof(float)*d,
                                      sizeof(float)*d, n, cudaMemcpyHostToDevice));
    }

    /* Temporary storage for all CUB calls, allocated once */
    thrust::counting_iterator<flash_index_t> first(0);
    auto p_begin = thrust::make_transform_iterator(first, RowOffsetOp{d_pad});
    auto e_begin = thrust::make_transform_iterator(first, RowOffsetOp{k_pad});
    auto e_end = thrust::make_transform_iterator(first, RowEndOp{k_pad, static_cast<flash_index_t>(k)});
    auto dists = thrust::make_transform_iterator(first, DistanceOp{d_E, d_ctilde, d_clusters_len, k_pad});
    auto diag = thrust::make_transform_iterator(first, KernelDiagOp{d_sqnorms0, params});
    auto mins = thrust::make_transform_iterator(d_argmin, ArgminValueOp{});

    sort_end_bit = 1;
    while ((1u << sort_end_bit) < k) {
        ++sort_end_bit;
    }

    if (precision == FlashPrecision::fp16) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_P0, sizeof(__half)*p_count));
        convert_to_fp16<<<(p_count + 255)/256, 256>>>(d_Pf, static_cast<__half*>(d_P0), p_count);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaFree(d_Pf));
    } else {
        round_to_tf32<<<(p_count + 255)/256, 256>>>(d_Pf, p_count);
        d_P0 = d_Pf;
    }

    /* Norms of the stored (rounded) values */
    auto squares = thrust::make_transform_iterator(first, SquareOp{d_P0, precision == FlashPrecision::fp16});

    size_t bytes[5] = {0, 0, 0, 0, 0};
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::Sum(nullptr, bytes[0], squares, d_sqnorms0,
                                                     n_pad, p_begin, p_begin + 1));
    CHECK_CUDA_ERROR(cub::DeviceReduce::Sum(nullptr, bytes[1], diag, d_cost, static_cast<int>(n)));
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::ArgMin(nullptr, bytes[2], dists, d_argmin,
                                                        static_cast<int>(n), e_begin, e_end));
    CHECK_CUDA_ERROR(cub::DeviceReduce::Sum(nullptr, bytes[3], mins, d_cost, static_cast<int>(n)));
    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(nullptr, bytes[4], d_labels, d_sort_keys, d_iota, d_order,
                                                     static_cast<int>(n), 0, sort_end_bit));
    temp_bytes = *std::max_element(bytes, bytes + 5);
    CHECK_CUDA_ERROR(cudaMalloc(&d_temp, temp_bytes));

    /* Squared row norms of the rounded points and sum_p kappa(x_p, x_p) */
    size_t b = temp_bytes;
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::Sum(d_temp, b, squares, d_sqnorms0,
                                                     n_pad, p_begin, p_begin + 1));
    b = temp_bytes;
    CHECK_CUDA_ERROR(cub::DeviceReduce::Sum(d_temp, b, diag, d_cost, static_cast<int>(n)));
    CHECK_CUDA_ERROR(cudaMemcpy(&kernel_diag_sum, d_cost, sizeof(double), cudaMemcpyDeviceToHost));

    /* Initial clusters: point i in cluster i mod k, the same as Kmeans */
    std::vector<int32_t> h_init(n);
    std::vector<uint32_t> h_len(k_pad, 0);
    for (size_t i = 0; i < n; ++i) {
        h_init[i] = i % k;
        h_len[i % k] += 1;
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_labels, h_init.data(), sizeof(int32_t)*n, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_clusters_len, h_len.data(), sizeof(uint32_t)*k_pad, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemset(d_clusters, 0xff, sizeof(int32_t)*n_pad));   // -1: padded points
    iota<<<(n + 255)/256, 256>>>(d_iota, n);
    iota<<<(n + 255)/256, 256>>>(d_perm, n);
    sort_by_labels();
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}


FlashKmeans::~FlashKmeans()
{
    /* No error checks: a destructor must not throw */
    cudaFree(d_sd_P);
    cudaFree(d_sd_sqnorms);
    cudaFree(d_sd_clusters);
    cudaFree(d_sd_cfirst);
    cudaFree(d_sd_clast);
    cudaFree(d_sd_work);
    cudaFree(d_sd_plus);
    cudaFree(d_sd_minus);
    cudaFree(d_st_rows);
    cudaFree(d_st_lrow);
    cudaFree(d_st_grow);
    cudaFree(d_st_inst);
    cudaFree(d_st_koff);
    cudaFree(d_st_mask);
    cudaFree(d_st_wcount);
    cudaFree(d_st_wptr);
    cudaFree(d_st_win);
    cudaFree(d_st_ones);
    cudaFree(d_st_E);
    cudaFree(d_st_temp);
    cudaFree(d_P0);
    cudaFree(d_sqnorms0);
    cudaFree(d_P);
    cudaFree(d_sqnorms);
    cudaFree(d_clusters);
    cudaFree(d_perm);
    cudaFree(d_perm_next);
    cudaFree(d_labels);
    cudaFree(d_sort_keys);
    cudaFree(d_iota);
    cudaFree(d_order);
    cudaFree(d_block_cfirst);
    cudaFree(d_block_clast);
    cudaFree(d_work);
    cudaFree(d_E);
    cudaFree(d_inv_len);
    cudaFree(d_ctilde);
    cudaFree(d_clusters_len);
    cudaFree(d_argmin);
    cudaFree(d_cost);
    cudaFree(d_temp);
    cudaFree(d_zmean);
    cudaFree(d_zstd);
}


void FlashKmeans::sort_by_labels()
{
    size_t b = temp_bytes;
    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(d_temp, b, d_labels, d_sort_keys, d_iota, d_order,
                                                     static_cast<int>(n), 0, sort_end_bit));
    const int row_vecs = static_cast<int>(d_pad*elem_bytes / sizeof(uint4));
    const size_t count = n*row_vecs;
    gather_sorted<<<(count + 255)/256, 256>>>(d_order, d_perm, d_sort_keys, d_perm_next, d_clusters,
                                              static_cast<const uint4*>(d_P0),
                                              static_cast<uint4*>(d_P),
                                              d_sqnorms0, d_sqnorms, n, row_vecs);
    std::swap(d_perm, d_perm_next);
    block_cluster_range<<<(n_blocks + 255)/256, 256>>>(d_clusters, d_block_cfirst, d_block_clast, n, n_blocks);
}


uint64_t FlashKmeans::run(uint64_t maxiter, bool check_converged)
{
    if (delta.enabled) {
        return run_delta(maxiter, check_converged);
    }
    iter_seconds.clear();
    auto iter_start = std::chrono::high_resolution_clock::now();

    uint64_t converged = maxiter;
    uint64_t iter = 0;

    thrust::counting_iterator<flash_index_t> first(0);
    auto e_begin = thrust::make_transform_iterator(first, RowOffsetOp{k_pad});
    auto e_end = thrust::make_transform_iterator(first, RowEndOp{k_pad, static_cast<flash_index_t>(k)});
    auto dists = thrust::make_transform_iterator(first, DistanceOp{d_E, d_ctilde, d_clusters_len, k_pad});
    auto mins = thrust::make_transform_iterator(d_argmin, ArgminValueOp{});

    const uint32_t threads = 256;
    const uint32_t blocks_n = (n + threads - 1) / threads;
    const uint32_t blocks_k = (k_pad + threads - 1) / threads;

    while (iter++ < maxiter) {

        compute_inv_len<<<blocks_k, threads>>>(d_clusters_len, d_inv_len, k, k_pad);
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_E, 0, sizeof(float)*n_pad*k_pad));
        flash_compute_E(d_P, precision, d_sqnorms, d_clusters, d_inv_len, d_block_cfirst, d_block_clast,
                        d_work, n_work, d_E, n_pad, d_pad, k_pad, params);

        CHECK_CUDA_ERROR(cudaMemsetAsync(d_ctilde, 0, sizeof(float)*k_pad));
        accumulate_ctilde<<<blocks_n, threads>>>(d_E, d_clusters, d_inv_len, d_ctilde, n, k_pad);

        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::ArgMin(d_temp, b, dists, d_argmin,
                                                            static_cast<int>(n), e_begin, e_end));

        CHECK_CUDA_ERROR(cudaMemsetAsync(d_clusters_len, 0, sizeof(uint32_t)*k_pad));
        update_clusters<<<blocks_n, threads>>>(d_argmin, d_labels, d_clusters_len, n);

        b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceReduce::Sum(d_temp, b, mins, d_cost, static_cast<int>(n)));
        double h_cost = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&h_cost, d_cost, sizeof(double), cudaMemcpyDeviceToHost));

        sort_by_labels();

        cost = static_cast<float>(h_cost);
        score = h_cost + kernel_diag_sum;

        if (record_times) {
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            const auto now = std::chrono::high_resolution_clock::now();
            iter_seconds.push_back(std::chrono::duration<double>(now - iter_start).count());
            iter_start = now;
        }

        if (iter == maxiter) {
            break;
        }

        if (check_converged && (iter > 1) && (std::abs(cost - last_cost) < tol)) {
            converged = iter;
            break;
        }

        last_cost = cost;
    }

    /* Labels in input order: point perm[s] has label clusters[s] */
    std::vector<int32_t> h_perm(n), h_clusters(n);
    CHECK_CUDA_ERROR(cudaMemcpy(h_perm.data(), d_perm, sizeof(int32_t)*n, cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR(cudaMemcpy(h_clusters.data(), d_clusters, sizeof(int32_t)*n, cudaMemcpyDeviceToHost));
    for (size_t s = 0; s < n; ++s) {
        h_labels[h_perm[s]] = static_cast<uint32_t>(h_clusters[s]);
    }
    if (points != nullptr) {
        for (size_t i = 0; i < n; ++i) {
            points[i]->setCluster(h_labels[i]);
        }
    }

    return converged;
}


uint64_t FlashKmeans::run_delta(uint64_t maxiter, bool check_converged)
{
    if (!(delta.threshold >= 0.0f && delta.threshold <= 0.5f)) {
        throw std::invalid_argument("delta threshold must be in [0, 0.5]");
    }
    iter_seconds.clear();
    iter_moved.clear();
    iter_delta.clear();
    auto iter_start = std::chrono::high_resolution_clock::now();

    uint64_t converged = maxiter;
    uint64_t iter = 0;

    float * const d_F = d_E;   // n_pad x k_pad, F = K Z^T, rows in the order of the last full pass

    /* ---- Buffers, all allocated here ---- */
    const int max_moved = static_cast<int>(static_cast<double>(delta.threshold)*n);
    const int cap_pad = std::max(round_up(static_cast<size_t>(max_moved), FLASH_B), FLASH_B);
    const int cap_blocks = cap_pad / FLASH_B;
    const size_t max_work = static_cast<size_t>(n_blocks)*((cap_blocks + FLASH_PAIRS - 1)/FLASH_PAIRS);
    int32_t * d_f_labels;      // n_pad: the labels that F holds (sorted order, -1 for padded points)
    int32_t * d_moved;         // n
    int32_t * d_num;           // 1
    int32_t * d_dkeys;         // cap_pad
    int32_t * d_dkeys_sorted;  // cap_pad
    int32_t * d_dpos;          // cap_pad
    void * d_Pd;               // cap_pad x d_pad: the moved points
    float * d_sqnorms_d;       // cap_pad
    int32_t * d_clusters_d;    // cap_pad
    int32_t * d_cfirst_d;      // cap_blocks
    int32_t * d_clast_d;       // cap_blocks
    FlashWorkItem * d_work_d;  // max_work
    float * d_plus;            // k_pad values +1
    float * d_minus;           // k_pad values -1
    CHECK_CUDA_ERROR(cudaMalloc(&d_f_labels, sizeof(int32_t)*n_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_moved, sizeof(int32_t)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_num, sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_dkeys, sizeof(int32_t)*cap_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_dkeys_sorted, sizeof(int32_t)*cap_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_dpos, sizeof(int32_t)*cap_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_Pd, elem_bytes*cap_pad*d_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_sqnorms_d, sizeof(float)*cap_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_clusters_d, sizeof(int32_t)*cap_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_cfirst_d, sizeof(int32_t)*cap_blocks));
    CHECK_CUDA_ERROR(cudaMalloc(&d_clast_d, sizeof(int32_t)*cap_blocks));
    CHECK_CUDA_ERROR(cudaMalloc(&d_work_d, sizeof(FlashWorkItem)*max_work));
    CHECK_CUDA_ERROR(cudaMalloc(&d_plus, sizeof(float)*k_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_minus, sizeof(float)*k_pad));
    /* Zero: the padding rows of the last block must hold finite values */
    CHECK_CUDA_ERROR(cudaMemset(d_Pd, 0, elem_bytes*cap_pad*d_pad));
    CHECK_CUDA_ERROR(cudaMemset(d_sqnorms_d, 0, sizeof(float)*cap_pad));
    std::vector<FlashWorkItem> h_work;
    h_work.reserve(max_work);

    const uint32_t threads = 256;
    const uint32_t blocks_n = (n + threads - 1) / threads;
    const uint32_t blocks_k = (k_pad + threads - 1) / threads;
    fill_value<<<blocks_k, threads>>>(d_plus, 1.0f, k_pad);
    fill_value<<<blocks_k, threads>>>(d_minus, -1.0f, k_pad);

    thrust::counting_iterator<flash_index_t> first(0);
    thrust::counting_iterator<int32_t> first32(0);
    auto e_begin = thrust::make_transform_iterator(first, RowOffsetOp{k_pad});
    auto e_end = thrust::make_transform_iterator(first, RowEndOp{k_pad, static_cast<flash_index_t>(k)});
    auto dists = thrust::make_transform_iterator(first, DeltaDistanceOp{d_F, d_inv_len, d_ctilde, d_clusters_len, k_pad});
    auto mins = thrust::make_transform_iterator(d_argmin, ArgminValueOp{});

    /* Temporary storage: the constructor's d_temp covers the argmin, the sums,
     * and a sort of n pairs; the select needs its own size check */
    size_t select_bytes = 0;
    CHECK_CUDA_ERROR(cub::DeviceSelect::If(nullptr, select_bytes, first32, d_moved, d_num, static_cast<int>(n),
                                           FlashMovedOp{d_labels, d_f_labels}));
    void * d_select_temp;
    CHECK_CUDA_ERROR(cudaMalloc(&d_select_temp, select_bytes));

    const int row_vecs = static_cast<int>(d_pad*elem_bytes / sizeof(uint4));

    /* F += sign * K(:, moved) Z^T for the labels (new: +1, old: -1) of the m moved points */
    auto delta_pass = [&](const int m, const int32_t * d_point_labels, const float * d_sign, const int n_work_d) {
        const int m_pad = round_up(static_cast<size_t>(m), FLASH_B);
        const int m_blocks = m_pad / FLASH_B;
        delta_gather_keys<<<(m + threads - 1)/threads, threads>>>(d_moved, d_point_labels, d_dkeys, m);
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(d_temp, b, d_dkeys, d_dkeys_sorted, d_moved, d_dpos,
                                                         m, 0, sort_end_bit));
        const size_t count = static_cast<size_t>(m_pad)*row_vecs;
        delta_gather_points<<<(count + 255)/256, 256>>>(d_dpos, d_dkeys_sorted,
                                                        static_cast<const uint4*>(d_P), static_cast<uint4*>(d_Pd),
                                                        d_sqnorms, d_sqnorms_d, d_clusters_d, m, m_pad, row_vecs);
        block_cluster_range<<<(m_blocks + 255)/256, 256>>>(d_clusters_d, d_cfirst_d, d_clast_d, m, m_blocks);
        flash_compute_E_cross(d_P, d_sqnorms, n_pad, d_Pd, precision, d_sqnorms_d, d_clusters_d, d_sign,
                              d_cfirst_d, d_clast_d, d_work_d, n_work_d, d_F, m_pad, d_pad, k_pad, params);
    };

    auto full_pass = [&]() {
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_F, 0, sizeof(float)*n_pad*k_pad));
        flash_compute_E(d_P, precision, d_sqnorms, d_clusters, d_plus, d_block_cfirst, d_block_clast,
                        d_work, n_work, d_F, n_pad, d_pad, k_pad, params);
        CHECK_CUDA_ERROR(cudaMemcpyAsync(d_f_labels, d_clusters, sizeof(int32_t)*n_pad, cudaMemcpyDeviceToDevice));
    };

    /* On entry the points are sorted by the initial labels (d_clusters) */
    bool have_F = false;
    int moved = 0;
    uint32_t since_full = 0;

    while (iter++ < maxiter) {

        /* threshold 0: a full product in every iteration, also when no point moved */
        const bool use_delta = have_F && delta.threshold > 0.0f && moved <= max_moved &&
                               !(delta.refresh > 0 && since_full >= delta.refresh);
        if (use_delta) {
            if (moved > 0) {
                const int m_blocks = round_up(static_cast<size_t>(moved), FLASH_B) / FLASH_B;
                h_work.clear();
                for (int j = 0; j < n_blocks; ++j) {
                    for (int i = 0; i < m_blocks; i += FLASH_PAIRS) {
                        h_work.push_back(FlashWorkItem{j, i, std::min(i + FLASH_PAIRS, m_blocks)});
                    }
                }
                CHECK_CUDA_ERROR(cudaMemcpy(d_work_d, h_work.data(), sizeof(FlashWorkItem)*h_work.size(),
                                            cudaMemcpyHostToDevice));
                delta_pass(moved, d_labels, d_plus, static_cast<int>(h_work.size()));
                delta_pass(moved, d_f_labels, d_minus, static_cast<int>(h_work.size()));
                CHECK_CUDA_ERROR(cudaMemcpyAsync(d_f_labels, d_labels, sizeof(int32_t)*n, cudaMemcpyDeviceToDevice));
            }
            ++since_full;
        } else {
            if (have_F) {
                sort_by_labels();
            }
            full_pass();
            since_full = 0;
            have_F = true;
        }

        compute_inv_len<<<blocks_k, threads>>>(d_clusters_len, d_inv_len, k, k_pad);
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_ctilde, 0, sizeof(float)*k_pad));
        delta_accumulate_ctilde<<<blocks_n, threads>>>(d_F, d_f_labels, d_inv_len, d_ctilde, n, k_pad);

        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::ArgMin(d_temp, b, dists, d_argmin,
                                                            static_cast<int>(n), e_begin, e_end));

        CHECK_CUDA_ERROR(cudaMemsetAsync(d_clusters_len, 0, sizeof(uint32_t)*k_pad));
        update_clusters<<<blocks_n, threads>>>(d_argmin, d_labels, d_clusters_len, n);

        b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceReduce::Sum(d_temp, b, mins, d_cost, static_cast<int>(n)));
        double h_cost = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&h_cost, d_cost, sizeof(double), cudaMemcpyDeviceToHost));

        /* Points that changed cluster */
        b = select_bytes;
        CHECK_CUDA_ERROR(cub::DeviceSelect::If(d_select_temp, b, first32, d_moved, d_num, static_cast<int>(n),
                                               FlashMovedOp{d_labels, d_f_labels}));
        int32_t h_num = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&h_num, d_num, sizeof(int32_t), cudaMemcpyDeviceToHost));
        moved = h_num;

        cost = static_cast<float>(h_cost);
        score = h_cost + kernel_diag_sum;

        {
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            const auto now = std::chrono::high_resolution_clock::now();
            iter_seconds.push_back(std::chrono::duration<double>(now - iter_start).count());
            iter_moved.push_back(static_cast<uint32_t>(moved));
            iter_delta.push_back(use_delta ? 1 : 0);
            iter_start = now;
        }

        if (iter == maxiter) {
            break;
        }

        if (check_converged && (iter > 1) && (std::abs(cost - last_cost) < tol)) {
            converged = iter;
            break;
        }

        last_cost = cost;
    }

    /* Labels in input order: point perm[s] has the new label labels[s] */
    std::vector<int32_t> h_perm(n), h_new(n);
    CHECK_CUDA_ERROR(cudaMemcpy(h_perm.data(), d_perm, sizeof(int32_t)*n, cudaMemcpyDeviceToHost));
    CHECK_CUDA_ERROR(cudaMemcpy(h_new.data(), d_labels, sizeof(int32_t)*n, cudaMemcpyDeviceToHost));
    for (size_t s = 0; s < n; ++s) {
        h_labels[h_perm[s]] = static_cast<uint32_t>(h_new[s]);
    }
    if (points != nullptr) {
        for (size_t i = 0; i < n; ++i) {
            points[i]->setCluster(h_labels[i]);
        }
    }

    /* Error of the updated F: compare, in input order, with a full pass for
     * the same labels (the labels that F holds) */
    if (delta.check) {
        const size_t count = static_cast<size_t>(n)*k_pad;
        float * d_Fa;
        float * d_Fb;
        CHECK_CUDA_ERROR(cudaMalloc(&d_Fa, sizeof(float)*count));
        CHECK_CUDA_ERROR(cudaMalloc(&d_Fb, sizeof(float)*count));
        delta_unsort<<<(count + 255)/256, 256>>>(d_F, d_perm, d_Fa, n, k_pad);
        CHECK_CUDA_ERROR(cudaMemcpy(d_labels, d_f_labels, sizeof(int32_t)*n, cudaMemcpyDeviceToDevice));
        sort_by_labels();
        full_pass();
        delta_unsort<<<(count + 255)/256, 256>>>(d_F, d_perm, d_Fb, n, k_pad);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        thrust::counting_iterator<size_t> idx(0);
        delta_error = thrust::transform_reduce(thrust::device, idx, idx + count, FlashAbsDiffOp{d_Fa, d_Fb}, 0.0,
                                               thrust::maximum<double>());
        delta_scale = thrust::transform_reduce(thrust::device, idx, idx + count, FlashAbsOp{d_Fb}, 0.0,
                                               thrust::maximum<double>());
        CHECK_CUDA_ERROR(cudaFree(d_Fa));
        CHECK_CUDA_ERROR(cudaFree(d_Fb));
    }

    CHECK_CUDA_ERROR(cudaFree(d_select_temp));
    CHECK_CUDA_ERROR(cudaFree(d_f_labels));
    CHECK_CUDA_ERROR(cudaFree(d_moved));
    CHECK_CUDA_ERROR(cudaFree(d_num));
    CHECK_CUDA_ERROR(cudaFree(d_dkeys));
    CHECK_CUDA_ERROR(cudaFree(d_dkeys_sorted));
    CHECK_CUDA_ERROR(cudaFree(d_dpos));
    CHECK_CUDA_ERROR(cudaFree(d_Pd));
    CHECK_CUDA_ERROR(cudaFree(d_sqnorms_d));
    CHECK_CUDA_ERROR(cudaFree(d_clusters_d));
    CHECK_CUDA_ERROR(cudaFree(d_cfirst_d));
    CHECK_CUDA_ERROR(cudaFree(d_clast_d));
    CHECK_CUDA_ERROR(cudaFree(d_work_d));
    CHECK_CUDA_ERROR(cudaFree(d_plus));
    CHECK_CUDA_ERROR(cudaFree(d_minus));

    return converged;
}


void FlashKmeans::set_labels(const int32_t * labels)
{
    std::vector<uint32_t> h_len(k_pad, 0);
    for (size_t i = 0; i < n; ++i) {
        if (labels[i] < 0 || static_cast<uint32_t>(labels[i]) >= k) {
            throw std::invalid_argument("labels must be in [0, n_clusters)");
        }
        h_len[labels[i]] += 1;
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_labels, labels, sizeof(int32_t)*n, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_clusters_len, h_len.data(), sizeof(uint32_t)*k_pad, cudaMemcpyHostToDevice));
    /* The labels are in input order: start from the identity permutation */
    iota<<<(n + 255)/256, 256>>>(d_perm, n);
    sort_by_labels();
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}


std::vector<float> FlashKmeans::cluster_norms()
{
    const uint32_t threads = 256;
    compute_inv_len<<<(k_pad + threads - 1)/threads, threads>>>(d_clusters_len, d_inv_len, k, k_pad);
    CHECK_CUDA_ERROR(cudaMemset(d_E, 0, sizeof(float)*n_pad*k_pad));
    flash_compute_E(d_P, precision, d_sqnorms, d_clusters, d_inv_len, d_block_cfirst, d_block_clast,
                    d_work, n_work, d_E, n_pad, d_pad, k_pad, params);
    CHECK_CUDA_ERROR(cudaMemset(d_ctilde, 0, sizeof(float)*k_pad));
    accumulate_ctilde<<<(n + threads - 1)/threads, threads>>>(d_E, d_clusters, d_inv_len, d_ctilde, n, k_pad);
    std::vector<float> ctilde(k);
    CHECK_CUDA_ERROR(cudaMemcpy(ctilde.data(), d_ctilde, sizeof(float)*k, cudaMemcpyDeviceToHost));
    return ctilde;
}


std::vector<int32_t> FlashKmeans::predict(const DATA_TYPE * h_Y, const size_t m, const std::vector<float>& ctilde)
{
    if (ctilde.size() != k) {
        throw std::invalid_argument("ctilde must have n_clusters values");
    }
    const int m_pad = round_up(m, FLASH_B);
    const int m_blocks = m_pad / FLASH_B;
    if (static_cast<size_t>(m_pad) * static_cast<size_t>(k_pad) >= static_cast<size_t>(std::numeric_limits<flash_index_t>::max()) ||
        static_cast<size_t>(m_pad) * static_cast<size_t>(d_pad) >= static_cast<size_t>(std::numeric_limits<flash_index_t>::max())) {
        throw std::invalid_argument("FlashKmeans::predict: m*k and m*d must be less than the index limit "
                                    "(configure with -DPOPCORN_FLASH_INDEX64=ON)");
    }
    if (precision == FlashPrecision::fp16 && !zscore) {
        float h_max = 0.0f;
        for (size_t i = 0; i < m*d; ++i) {
            h_max = std::max(h_max, std::fabs(h_Y[i]));
        }
        if (!(h_max <= 65504.0f)) {
            char msg[256];
            snprintf(msg, sizeof(msg), "FlashKmeans::predict: fp16 needs |x| <= 65504, but the data has |x| = %g", h_max);
            throw std::invalid_argument(msg);
        }
    }

    const size_t q_count = static_cast<size_t>(m_pad)*d_pad;
    float * d_Qf;
    void * d_Q;
    float * d_sqnorms_q;
    float * d_EQ;
    float * d_ct;
    cub::KeyValuePair<int, float> * d_amin;
    CHECK_CUDA_ERROR(cudaMalloc(&d_Qf, sizeof(float)*q_count));
    CHECK_CUDA_ERROR(cudaMalloc(&d_sqnorms_q, sizeof(float)*m_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_EQ, sizeof(float)*m_pad*k_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ct, sizeof(float)*k_pad));
    CHECK_CUDA_ERROR(cudaMalloc(&d_amin, sizeof(cub::KeyValuePair<int, float>)*m));
    CHECK_CUDA_ERROR(cudaMemset(d_Qf, 0, sizeof(float)*q_count));
    CHECK_CUDA_ERROR(cudaMemset(d_ct, 0, sizeof(float)*k_pad));
    CHECK_CUDA_ERROR(cudaMemcpy(d_ct, ctilde.data(), sizeof(float)*k, cudaMemcpyHostToDevice));

    /* New points: same normalization, padding, and rounding as the training points */
    if (zscore) {
        float * d_tmp;
        CHECK_CUDA_ERROR(cudaMalloc(&d_tmp, sizeof(float)*m*d));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tmp, h_Y, sizeof(float)*m*d, cudaMemcpyHostToDevice));
        zscore_apply(d_tmp, m, d, d_zmean, d_zstd);
        CHECK_CUDA_ERROR(cudaMemcpy2D(d_Qf, sizeof(float)*d_pad, d_tmp, sizeof(float)*d,
                                      sizeof(float)*d, m, cudaMemcpyDeviceToDevice));
        CHECK_CUDA_ERROR(cudaFree(d_tmp));
    } else {
        CHECK_CUDA_ERROR(cudaMemcpy2D(d_Qf, sizeof(float)*d_pad, h_Y, sizeof(float)*d,
                                      sizeof(float)*d, m, cudaMemcpyHostToDevice));
    }
    if (precision == FlashPrecision::fp16) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_Q, sizeof(__half)*q_count));
        convert_to_fp16<<<(q_count + 255)/256, 256>>>(d_Qf, static_cast<__half*>(d_Q), q_count);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        CHECK_CUDA_ERROR(cudaFree(d_Qf));
    } else {
        round_to_tf32<<<(q_count + 255)/256, 256>>>(d_Qf, q_count);
        d_Q = d_Qf;
    }

    thrust::counting_iterator<flash_index_t> first(0);
    auto squares = thrust::make_transform_iterator(first, SquareOp{d_Q, precision == FlashPrecision::fp16});
    auto q_begin = thrust::make_transform_iterator(first, RowOffsetOp{d_pad});
    auto e_begin = thrust::make_transform_iterator(first, RowOffsetOp{k_pad});
    auto e_end = thrust::make_transform_iterator(first, RowEndOp{k_pad, static_cast<flash_index_t>(k)});
    auto dists = thrust::make_transform_iterator(first, DistanceOp{d_EQ, d_ct, d_clusters_len, k_pad});
    size_t b_norms = 0, b_argmin = 0;
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::Sum(nullptr, b_norms, squares, d_sqnorms_q, m_pad, q_begin, q_begin + 1));
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::ArgMin(nullptr, b_argmin, dists, d_amin, static_cast<int>(m), e_begin, e_end));
    size_t tb = std::max(b_norms, b_argmin);
    void * d_tb;
    CHECK_CUDA_ERROR(cudaMalloc(&d_tb, tb));
    size_t bb = tb;
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::Sum(d_tb, bb, squares, d_sqnorms_q, m_pad, q_begin, q_begin + 1));

    /* All pairs (block j of Y, blocks of the points) */
    std::vector<FlashWorkItem> work;
    for (int j = 0; j < m_blocks; ++j) {
        for (int i = 0; i < n_blocks; i += FLASH_PAIRS) {
            work.push_back(FlashWorkItem{j, i, std::min(i + FLASH_PAIRS, n_blocks)});
        }
    }
    FlashWorkItem * d_cross_work;
    CHECK_CUDA_ERROR(cudaMalloc(&d_cross_work, sizeof(FlashWorkItem)*work.size()));
    CHECK_CUDA_ERROR(cudaMemcpy(d_cross_work, work.data(), sizeof(FlashWorkItem)*work.size(), cudaMemcpyHostToDevice));

    const uint32_t threads = 256;
    compute_inv_len<<<(k_pad + threads - 1)/threads, threads>>>(d_clusters_len, d_inv_len, k, k_pad);
    CHECK_CUDA_ERROR(cudaMemset(d_EQ, 0, sizeof(float)*m_pad*k_pad));
    flash_compute_E_cross(d_Q, d_sqnorms_q, m_pad, d_P, precision, d_sqnorms, d_clusters, d_inv_len,
                          d_block_cfirst, d_block_clast, d_cross_work, static_cast<int>(work.size()),
                          d_EQ, n_pad, d_pad, k_pad, params);

    bb = tb;
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::ArgMin(d_tb, bb, dists, d_amin, static_cast<int>(m), e_begin, e_end));
    std::vector<cub::KeyValuePair<int, float>> h_amin(m);
    CHECK_CUDA_ERROR(cudaMemcpy(h_amin.data(), d_amin, sizeof(cub::KeyValuePair<int, float>)*m, cudaMemcpyDeviceToHost));
    std::vector<int32_t> labels(m);
    for (size_t i = 0; i < m; ++i) {
        labels[i] = h_amin[i].key;
    }

    CHECK_CUDA_ERROR(cudaFree(d_tb));
    CHECK_CUDA_ERROR(cudaFree(d_cross_work));
    CHECK_CUDA_ERROR(cudaFree(d_Q));
    CHECK_CUDA_ERROR(cudaFree(d_sqnorms_q));
    CHECK_CUDA_ERROR(cudaFree(d_EQ));
    CHECK_CUDA_ERROR(cudaFree(d_ct));
    CHECK_CUDA_ERROR(cudaFree(d_amin));
    return labels;
}


void FlashKmeans::affinity_sums(float * d_F)
{
    /* One-hot tiles with value 1 (no 1/|c| scaling) */
    fill_value<<<(k_pad + 255)/256, 256>>>(d_inv_len, 1.0f, k_pad);
    CHECK_CUDA_ERROR(cudaMemset(d_E, 0, sizeof(float)*n_pad*k_pad));
    flash_compute_E(d_P, precision, d_sqnorms, d_clusters, d_inv_len, d_block_cfirst, d_block_clast,
                    d_work, n_work, d_E, n_pad, d_pad, k_pad, params);
    const size_t count = n*k;
    unsort_rows<<<(count + 255)/256, 256>>>(d_E, d_perm, d_F, n, k, k_pad);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
}


void FlashKmeans::stacked_delta(const int32_t * d_rows_sorted, const int32_t * d_points, const int M,
                                const bool plus, float * d_F, const uint32_t R, const size_t max_entries)
{
    if (M <= 0) {
        return;
    }
    if (d_sd_P == nullptr) {
        sd_cap_pad = std::max(round_up(max_entries, FLASH_B), FLASH_B);
        sd_R = R;
        const int cap_blocks = sd_cap_pad / FLASH_B;
        const size_t max_work = static_cast<size_t>(n_blocks)*((cap_blocks + FLASH_PAIRS - 1)/FLASH_PAIRS);
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_P, elem_bytes*sd_cap_pad*d_pad));
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_sqnorms, sizeof(float)*sd_cap_pad));
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_clusters, sizeof(int32_t)*sd_cap_pad));
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_cfirst, sizeof(int32_t)*cap_blocks));
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_clast, sizeof(int32_t)*cap_blocks));
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_work, sizeof(FlashWorkItem)*max_work));
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_plus, sizeof(float)*R));
        CHECK_CUDA_ERROR(cudaMalloc(&d_sd_minus, sizeof(float)*R));
        /* Zero: the padding rows of the last block must hold finite values */
        CHECK_CUDA_ERROR(cudaMemset(d_sd_P, 0, elem_bytes*sd_cap_pad*d_pad));
        CHECK_CUDA_ERROR(cudaMemset(d_sd_sqnorms, 0, sizeof(float)*sd_cap_pad));
        fill_value<<<(R + 255)/256, 256>>>(d_sd_plus, 1.0f, R);
        fill_value<<<(R + 255)/256, 256>>>(d_sd_minus, -1.0f, R);
    }
    if (M > sd_cap_pad || R != sd_R) {
        throw std::logic_error("FlashKmeans::stacked_delta: more entries or other R than in the first call");
    }
    const int m_pad = round_up(static_cast<size_t>(M), FLASH_B);
    const int m_blocks = m_pad / FLASH_B;
    const int row_vecs = static_cast<int>(d_pad*elem_bytes / sizeof(uint4));
    const size_t count = static_cast<size_t>(m_pad)*row_vecs;
    delta_gather_points<<<(count + 255)/256, 256>>>(d_points, d_rows_sorted,
                                                    static_cast<const uint4*>(d_P0), static_cast<uint4*>(d_sd_P),
                                                    d_sqnorms0, d_sd_sqnorms, d_sd_clusters, M, m_pad, row_vecs);
    block_cluster_range<<<(m_blocks + 255)/256, 256>>>(d_sd_clusters, d_sd_cfirst, d_sd_clast, M, m_blocks);
    std::vector<FlashWorkItem> work;
    for (int j = 0; j < n_blocks; ++j) {
        for (int i = 0; i < m_blocks; i += FLASH_PAIRS) {
            work.push_back(FlashWorkItem{j, i, std::min(i + FLASH_PAIRS, m_blocks)});
        }
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_sd_work, work.data(), sizeof(FlashWorkItem)*work.size(), cudaMemcpyHostToDevice));
    /* Rows: all points in input order (d_P0). The kernel's column count is R:
     * it writes only the columns of the rows of V in the list. */
    flash_compute_E_cross(d_P0, d_sqnorms0, n_pad, d_sd_P, precision, d_sd_sqnorms, d_sd_clusters,
                          plus ? d_sd_plus : d_sd_minus, d_sd_cfirst, d_sd_clast, d_sd_work,
                          static_cast<int>(work.size()), d_F, m_pad, d_pad, static_cast<int>(R), params);
}


std::vector<int64_t> FlashKmeans::stacked_sums(const std::vector<std::vector<uint32_t>>& groups, const uint32_t s,
                                               const uint32_t R, const int32_t * d_all_labels,
                                               const uint32_t * h_ks, const uint32_t * h_koff,
                                               const int32_t * h_row, float * d_F, const bool count_only)
{
    if (k < R + 1) {
        throw std::logic_error("FlashKmeans::stacked_sums needs k >= R + 1");
    }
    const int r_pad_max = round_up(R, FLASH_WINDOW);
    const int windows_max = r_pad_max / FLASH_WINDOW;
    if (d_st_rows == nullptr) {
        st_s = s;
        st_R = R;
        st_words = (windows_max + 31) / 32;
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_rows, sizeof(int32_t)*n_pad*s));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_lrow, sizeof(int32_t)*R));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_grow, sizeof(int32_t)*R));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_inst, sizeof(uint32_t)*s));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_koff, sizeof(uint32_t)*s));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_mask, sizeof(uint32_t)*n_blocks*st_words));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_wcount, sizeof(int32_t)*(n_blocks + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_wptr, sizeof(int32_t)*(n_blocks + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_win, sizeof(int32_t)*static_cast<size_t>(n_blocks)*windows_max));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_ones, sizeof(float)*r_pad_max));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_E, sizeof(float)*static_cast<size_t>(n_pad)*r_pad_max));
        fill_value<<<(r_pad_max + 255)/256, 256>>>(d_st_ones, 1.0f, r_pad_max);
        CHECK_CUDA_ERROR(cudaMemcpy(d_st_koff, h_koff, sizeof(uint32_t)*s, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cub::DeviceScan::ExclusiveSum(nullptr, st_temp_bytes, d_st_wcount, d_st_wptr,
                                                       n_blocks + 1));
        CHECK_CUDA_ERROR(cudaMalloc(&d_st_temp, std::max<size_t>(st_temp_bytes, 1)));
    } else if (s != st_s || R != st_R) {
        throw std::logic_error("FlashKmeans::stacked_sums: s and R must not change");
    }
    if (static_cast<size_t>(n_pad)*r_pad_max >= static_cast<size_t>(std::numeric_limits<flash_index_t>::max())) {
        throw std::invalid_argument("FlashKmeans: n*R (total clusters of the stacked runs) must be less than the "
                                    "index limit (configure with -DPOPCORN_FLASH_INDEX64=ON)");
    }

    std::vector<int64_t> windows(groups.size(), 0);
    std::vector<int32_t> lrow(R), grow(R);
    const unsigned threads = 256;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const std::vector<uint32_t>& G = groups[gi];
        const uint32_t sg = static_cast<uint32_t>(G.size());
        if (sg == 0) {
            continue;
        }
        /* Rows of the group: cluster-major among its instances */
        std::fill(lrow.begin(), lrow.end(), -1);
        uint32_t kmax = 0;
        for (const uint32_t t : G) {
            kmax = std::max(kmax, h_ks[t]);
        }
        uint32_t rg = 0;
        for (uint32_t c = 0; c < kmax; ++c) {
            for (const uint32_t t : G) {
                if (c < h_ks[t]) {
                    lrow[h_koff[t] + c] = static_cast<int32_t>(rg);
                    grow[rg] = h_row[h_koff[t] + c];
                    ++rg;
                }
            }
        }
        const int r_pad = round_up(rg, FLASH_WINDOW);
        CHECK_CUDA_ERROR(cudaMemcpy(d_st_lrow, lrow.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_st_grow, grow.data(), sizeof(int32_t)*rg, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_st_inst, G.data(), sizeof(uint32_t)*sg, cudaMemcpyHostToDevice));

        /* Sort the points by the labels of the first instance (from input order) */
        stacked_sort_keys<<<(n + threads - 1)/threads, threads>>>(d_all_labels + static_cast<size_t>(G[0])*n,
                                                                  d_labels, n, static_cast<int32_t>(R));
        iota<<<(n + threads - 1)/threads, threads>>>(d_perm, n);
        sort_by_labels();

        /* Rows of each sorted point and the windows of each block */
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_st_mask, 0, sizeof(uint32_t)*n_blocks*st_words));
        const size_t count = static_cast<size_t>(n_pad)*sg;
        stacked_rows<<<(count + threads - 1)/threads, threads>>>(d_all_labels, d_perm, d_st_inst, d_st_koff,
                                                                 d_st_lrow, sg, n, n_pad, d_st_rows, d_st_mask,
                                                                 st_words);
        window_counts<<<(n_blocks + threads - 1)/threads, threads>>>(d_st_mask, st_words, n_blocks, d_st_wcount);
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_st_wcount + n_blocks, 0, sizeof(int32_t)));
        size_t b = st_temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceScan::ExclusiveSum(d_st_temp, b, d_st_wcount, d_st_wptr, n_blocks + 1));
        window_lists<<<(n_blocks + threads - 1)/threads, threads>>>(d_st_mask, st_words, n_blocks, d_st_wptr,
                                                                    d_st_win);
        int32_t total = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&total, d_st_wptr + n_blocks, sizeof(int32_t), cudaMemcpyDeviceToHost));
        windows[gi] = total;
        if (count_only) {
            continue;
        }

        CHECK_CUDA_ERROR(cudaMemsetAsync(d_st_E, 0, sizeof(float)*static_cast<size_t>(n_pad)*r_pad));
        flash_compute_E_stacked(d_P, precision, d_sqnorms, d_st_rows, static_cast<int>(sg), d_st_ones,
                                d_st_wptr, d_st_win, d_work, n_work, d_st_E, n_pad, d_pad, r_pad, params);
        const size_t scount = n*rg;
        stacked_scatter<<<(scount + threads - 1)/threads, threads>>>(d_st_E, d_perm, d_st_grow, d_F, n, rg, r_pad, R);
    }
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    return windows;
}
