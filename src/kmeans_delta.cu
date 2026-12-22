/* Experimental delta-V mode of Kmeans (kernel k-means with a stored kernel
 * matrix).
 *
 * The standard iteration computes D^T = V B with V the k x n indicator with
 * values 1/|c| (n nonzeros) and B = -2 K. Here F = Z B is kept for the 0/1
 * indicator Z, and when few points changed cluster it is updated with
 *
 *   F += (Z_new - Z_old) B,
 *
 * a sparse product with two nonzeros (+1 in the new cluster, -1 in the old
 * one) per moved point. Then D(i, c) = F(i, c)/|c| + c~_c with
 * c~_c = -0.5 (1/|c|^2) sum_{i in c} F(i, c).
 *
 * A full product (n nonzeros) is used in the first iteration, when more than
 * threshold*n points moved, and after `refresh` delta updates in a row
 * (refresh = 0: never). All buffers are allocated before the loop. */

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <cub/cub.cuh>

#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/functional.h>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/cluster/kmeans.cuh>
#include <raft/cluster/kmeans_types.hpp>
#include <raft/linalg/coalesced_reduction.cuh>
#include <raft/linalg/reduce_cols_by_key.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>

#include "include/common.h"
#include "cuda_utils.cuh"
#include "kmeans.cuh"

namespace
{

/* Point i changed cluster */
struct MovedOp
{
    const int32_t * a;
    const int32_t * b;

    __host__ __device__
    bool operator()(const int32_t i) const
    {
        return a[i] != b[i];
    }
};

/* D(i, c) = F(i, c)/|c| + c~_c */
struct DeltaDistanceOp
{
    const DATA_TYPE * F;
    const DATA_TYPE * inv;
    const DATA_TYPE * ctilde;
    const uint32_t k;

    __host__ __device__
    DATA_TYPE operator()(const size_t idx) const
    {
        const uint32_t c = idx % k;
        return F[idx]*inv[c] + ctilde[c];
    }
};

struct AbsDiffOp
{
    const DATA_TYPE * a;
    const DATA_TYPE * b;

    __host__ __device__
    double operator()(const size_t idx) const
    {
        return fabs(static_cast<double>(a[idx]) - static_cast<double>(b[idx]));
    }
};

struct AbsOp
{
    const DATA_TYPE * a;

    __host__ __device__
    double operator()(const size_t idx) const
    {
        return fabs(static_cast<double>(a[idx]));
    }
};

/* Sort keys of the 2m entries of Z_new - Z_old: entry e < m is +1 in the new
 * cluster of point moved[e], entry m + e is -1 in its old cluster */
__global__ void delta_keys(const int32_t * moved, const int32_t * new_labels, const int32_t * old_labels,
                           int32_t * keys, const uint32_t m)
{
    const uint32_t e = threadIdx.x + blockIdx.x*blockDim.x;
    if (e < m) {
        const int32_t p = moved[e];
        keys[e] = new_labels[p];
        keys[m + e] = old_labels[p];
    }
}

/* Column and value of each sorted entry */
__global__ void delta_csr(const int32_t * sorted_ids, const int32_t * moved, int32_t * cols, DATA_TYPE * vals,
                          const uint32_t m)
{
    const uint32_t s = threadIdx.x + blockIdx.x*blockDim.x;
    if (s < 2*m) {
        const int32_t e = sorted_ids[s];
        const bool plus = static_cast<uint32_t>(e) < m;
        cols[s] = moved[plus ? e : e - m];
        vals[s] = plus ? 1.0f : -1.0f;
    }
}

__global__ void delta_iota(int32_t * x, const uint32_t n)
{
    const uint32_t i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i < n) {
        x[i] = static_cast<int32_t>(i);
    }
}

/* acc_c += F(i, c(i)), in double */
__global__ void delta_ctilde_sums(const DATA_TYPE * F, const int32_t * clusters, double * acc,
                                  const uint32_t n, const uint32_t k)
{
    const uint32_t i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i < n) {
        const int32_t c = clusters[i];
        atomicAdd(acc + c, static_cast<double>(F[static_cast<size_t>(i)*k + c]));
    }
}

/* inv_c = 1/|c|, c~_c = -0.5 acc_c/|c|^2; an empty cluster gets inv = 0 and
 * c~ = infinity, so it is never selected */
__global__ void delta_ctilde_final(const double * acc, const uint32_t * len, DATA_TYPE * inv, DATA_TYPE * ctilde,
                                   const uint32_t k)
{
    const uint32_t c = threadIdx.x + blockIdx.x*blockDim.x;
    if (c < k) {
        if (len[c] > 0) {
            const double l = static_cast<double>(len[c]);
            inv[c] = static_cast<DATA_TYPE>(1.0/l);
            ctilde[c] = static_cast<DATA_TYPE>(-0.5*acc[c]/(l*l));
        } else {
            inv[c] = 0.0f;
            ctilde[c] = INFINITY;
        }
    }
}

/* SpMM D = alpha V B + beta D (the same call as compute_distances_popcorn_spmv)
 * with a buffer that grows when needed */
void delta_spmm(const cusparseHandle_t handle, const DATA_TYPE beta, const cusparseSpMatDescr_t V,
                const cusparseDnMatDescr_t B, const cusparseDnMatDescr_t D, void *& d_buffer, size_t& buffer_bytes)
{
    const DATA_TYPE alpha = 1.0;
    size_t bytes = 0;
    CHECK_CUSPARSE_ERROR(cusparseSpMM_bufferSize(handle,
                                                 CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                 CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                 &alpha, V, B, &beta, D,
                                                 CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG2, &bytes));
    if (bytes > buffer_bytes) {
        if (d_buffer != nullptr) {
            CHECK_CUDA_ERROR(cudaFree(d_buffer));
        }
        CHECK_CUDA_ERROR(cudaMalloc(&d_buffer, bytes));
        buffer_bytes = bytes;
    }
    CHECK_CUSPARSE_ERROR(cusparseSpMM(handle,
                                      CUSPARSE_OPERATION_NON_TRANSPOSE,
                                      CUSPARSE_OPERATION_NON_TRANSPOSE,
                                      &alpha, V, B, &beta, D,
                                      CUDA_R_32F, CUSPARSE_SPMM_CSR_ALG2, d_buffer));
}

}


uint64_t Kmeans::run_delta(uint64_t maxiter, bool check_converged)
{
    if (!(delta.threshold >= 0.0f && delta.threshold <= 0.5f)) {
        throw std::invalid_argument("delta threshold must be in [0, 0.5]");
    }
    if (n >= (1ull << 31) || n*static_cast<size_t>(k) >= (1ull << 32)) {
        throw std::invalid_argument("delta mode: n and n*k are too large");
    }
    iter_seconds.clear();
    iter_moved.clear();
    iter_delta.clear();
    iter_labels.clear();
    auto iter_start = std::chrono::high_resolution_clock::now();

    uint64_t converged = maxiter;
    uint64_t iter = 0;
    const uint32_t n32 = static_cast<uint32_t>(n);
    const size_t nk = n*static_cast<size_t>(k);

    const raft::resources raft_handle;
    const cudaStream_t stream = raft::resource::get_cuda_stream(raft_handle);

    rmm::device_uvector<char> workspace(0, stream);
    auto one_vec = raft::make_device_vector<uint32_t>(raft_handle, n);
    thrust::fill(raft::resource::get_thrust_policy(raft_handle), one_vec.data_handle(), one_vec.data_handle() + n, 1);

    KeyValueIndexOp<uint32_t, DATA_TYPE> conversion_op;
    auto min_cluster_and_distance = raft::make_device_vector<raft::KeyValuePair<uint32_t, DATA_TYPE>, uint32_t>(raft_handle, n);
    cub::TransformInputIterator<uint32_t,
                                KeyValueIndexOp<uint32_t, DATA_TYPE>,
                                raft::KeyValuePair<uint32_t, DATA_TYPE>*>
    clusters(min_cluster_and_distance.data_handle(), conversion_op);
    raft::KeyValuePair<uint32_t, DATA_TYPE> initial_value(0, std::numeric_limits<DATA_TYPE>::max());

    /* ---- Buffers, all allocated here ---- */
    DATA_TYPE * d_F;           // n x k (row-major), F = Z B
    DATA_TYPE * d_distances;   // n x k
    int32_t * d_f_labels;      // n: the labels that F holds
    int32_t * d_moved;         // n: points that changed cluster
    int32_t * d_num;           // 1
    int32_t * d_keys;          // n
    int32_t * d_keys_sorted;   // n
    int32_t * d_ids;           // n: 0, 1, ..., n - 1
    int32_t * d_ids_sorted;    // n
    int32_t * d_cols;          // n: column indices of Z (n entries) or Z_new - Z_old (2m <= n entries)
    DATA_TYPE * d_vals;        // n
    DATA_TYPE * d_ones;        // n
    int32_t * d_rowptr;        // k + 1
    double * d_acc;            // k
    DATA_TYPE * d_inv;         // k
    DATA_TYPE * d_ctilde;      // k
    DATA_TYPE * d_points_row_norms;
    CHECK_CUDA_ERROR(cudaMalloc(&d_F, nk*sizeof(DATA_TYPE)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_distances, nk*sizeof(DATA_TYPE)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_f_labels, n*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_moved, n*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_num, sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_keys, n*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_keys_sorted, n*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ids, n*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ids_sorted, n*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_cols, n*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_vals, n*sizeof(DATA_TYPE)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ones, n*sizeof(DATA_TYPE)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_rowptr, (k + 1)*sizeof(int32_t)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_acc, k*sizeof(double)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_inv, k*sizeof(DATA_TYPE)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ctilde, k*sizeof(DATA_TYPE)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_points_row_norms, n*sizeof(DATA_TYPE)));

    const uint32_t threads = 256;
    const uint32_t blocks_n = (n32 + threads - 1)/threads;
    const uint32_t blocks_k = (k + threads - 1)/threads;
    delta_iota<<<blocks_n, threads>>>(d_ids, n32);
    thrust::fill(thrust::device, d_ones, d_ones + n, 1.0f);

    int sort_end_bit = 1;
    while ((1u << sort_end_bit) < k) {
        ++sort_end_bit;
    }
    thrust::counting_iterator<int32_t> first(0);
    size_t select_bytes = 0, sort_bytes = 0;
    CHECK_CUDA_ERROR(cub::DeviceSelect::If(nullptr, select_bytes, first, d_moved, d_num, static_cast<int>(n),
                                           MovedOp{d_clusters, d_f_labels}));
    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(nullptr, sort_bytes, d_keys, d_keys_sorted, d_ids, d_ids_sorted,
                                                     static_cast<int>(n), 0, sort_end_bit));
    const size_t temp_bytes = std::max(select_bytes, sort_bytes);
    void * d_temp;
    CHECK_CUDA_ERROR(cudaMalloc(&d_temp, temp_bytes));

    cusparseDnMatDescr_t F_descr, F2_descr;
    CHECK_CUSPARSE_ERROR(cusparseCreateDnMat(&F_descr, k, n, k, d_F, CUDA_R_32F, CUSPARSE_ORDER_COL));
    CHECK_CUSPARSE_ERROR(cusparseCreateDnMat(&F2_descr, k, n, k, d_distances, CUDA_R_32F, CUSPARSE_ORDER_COL));
    void * d_spmm_buffer = nullptr;
    size_t spmm_bytes = 0;

    /* F_out = Z B for the 0/1 indicator Z of the given labels */
    auto full_product = [&](const int32_t * d_labels, const cusparseDnMatDescr_t out) {
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(d_temp, b, d_labels, d_keys_sorted, d_ids, d_cols,
                                                         static_cast<int>(n), 0, sort_end_bit));
        thrust::lower_bound(thrust::device, d_keys_sorted, d_keys_sorted + n, first, first + (k + 1), d_rowptr);
        cusparseSpMatDescr_t Z;
        CHECK_CUSPARSE_ERROR(cusparseCreateCsr(&Z, k, n, n, d_rowptr, d_cols, d_ones,
                                               CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                               CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        delta_spmm(cusparseHandle, 0.0f, Z, B_descr, out, d_spmm_buffer, spmm_bytes);
        CHECK_CUSPARSE_ERROR(cusparseDestroySpMat(Z));
    };

    /* F += (Z_new - Z_old) B for the m points in d_moved */
    auto delta_product = [&](const uint32_t m) {
        const uint32_t blocks_m = (2*m + threads - 1)/threads;
        delta_keys<<<blocks_m, threads>>>(d_moved, d_clusters, d_f_labels, d_keys, m);
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(d_temp, b, d_keys, d_keys_sorted, d_ids, d_ids_sorted,
                                                         static_cast<int>(2*m), 0, sort_end_bit));
        delta_csr<<<blocks_m, threads>>>(d_ids_sorted, d_moved, d_cols, d_vals, m);
        thrust::lower_bound(thrust::device, d_keys_sorted, d_keys_sorted + 2*m, first, first + (k + 1), d_rowptr);
        cusparseSpMatDescr_t dZ;
        CHECK_CUSPARSE_ERROR(cusparseCreateCsr(&dZ, k, n, 2*m, d_rowptr, d_cols, d_vals,
                                               CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                               CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        delta_spmm(cusparseHandle, 1.0f, dZ, B_descr, F_descr, d_spmm_buffer, spmm_bytes);
        CHECK_CUSPARSE_ERROR(cusparseDestroySpMat(dZ));
    };

    const uint32_t diag_threads = std::min((size_t)deviceProps->maxThreadsPerBlock, n);
    const uint32_t diag_blocks = std::ceil(static_cast<float>(n) / static_cast<float>(diag_threads));
    copy_diag_scal<<<diag_blocks, diag_threads>>>(d_B, d_points_row_norms, n, n, -2.0);
    CHECK_CUDA_ERROR(cudaDeviceSynchronize());
    thrust::device_ptr<DATA_TYPE> d_points_row_norms_ptr(d_points_row_norms);
    const double kernel_diag_sum = thrust::reduce(d_points_row_norms_ptr, d_points_row_norms_ptr + n, 0.0);

    const uint32_t max_moved = static_cast<uint32_t>(std::min(static_cast<double>(delta.threshold)*n, 0.5*n));
    bool have_F = false;
    uint32_t moved = 0;
    uint32_t since_full = 0;

    /* MAIN LOOP */
    while (iter++ < maxiter) {

        /* threshold 0: a full product in every iteration, also when no point moved */
        const bool use_delta = have_F && delta.threshold > 0.0f && moved <= max_moved &&
                               !(delta.refresh > 0 && since_full >= delta.refresh);
        if (use_delta) {
            if (moved > 0) {
                delta_product(moved);
            }
            ++since_full;
        } else {
            full_product(d_clusters, F_descr);
            since_full = 0;
            have_F = true;
        }
        CHECK_CUDA_ERROR(cudaMemcpyAsync(d_f_labels, d_clusters, n*sizeof(int32_t), cudaMemcpyDeviceToDevice));

        /* c~ and the distances */
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_acc, 0, k*sizeof(double)));
        delta_ctilde_sums<<<blocks_n, threads>>>(d_F, d_f_labels, d_acc, n32, k);
        delta_ctilde_final<<<blocks_k, threads>>>(d_acc, d_clusters_len, d_inv, d_ctilde, k);
        thrust::transform(thrust::device, thrust::counting_iterator<size_t>(0), thrust::counting_iterator<size_t>(nk),
                          d_distances, DeltaDistanceOp{d_F, d_inv, d_ctilde, k});
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());

        /* New clusters (the same calls as Kmeans::run) */
        raft::linalg::coalescedReduction(
                min_cluster_and_distance.data_handle(),
                d_distances, (uint32_t)k, (uint32_t)n,
                initial_value,
                stream,
                false,
                [=] __device__(const DATA_TYPE val, const uint32_t i) {
                    raft::KeyValuePair<uint32_t, DATA_TYPE> pair;
                    pair.key   = i;
                    pair.value = val;
                    return pair;
                },
                raft::argmin_op{},
                raft::identity_op{});
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());

        raft::linalg::reduce_cols_by_key(one_vec.data_handle(), clusters, d_clusters_len,
                                         (uint32_t)1, (uint32_t)n, k, stream);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());

        thrust::device_ptr<int32_t> d_clusters_ptr(d_clusters);
        thrust::copy(clusters, clusters + n, d_clusters_ptr);

        /* Points that changed cluster */
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceSelect::If(d_temp, b, first, d_moved, d_num, static_cast<int>(n),
                                               MovedOp{d_clusters, d_f_labels}));
        int32_t h_num = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&h_num, d_num, sizeof(int32_t), cudaMemcpyDeviceToHost));
        moved = static_cast<uint32_t>(h_num);

        rmm::device_scalar<DATA_TYPE> d_score(stream);
        raft::cluster::detail::computeClusterCost(
                                                raft_handle,
                                                min_cluster_and_distance.view(),
                                                workspace,
                                                raft::make_device_scalar_view(d_score.data()),
                                                raft::value_op{},
                                                raft::add_op{});
        cost = d_score.value(stream);
        score = static_cast<double>(cost) + kernel_diag_sum;
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());

        {
            const auto now = std::chrono::high_resolution_clock::now();
            iter_seconds.push_back(std::chrono::duration<double>(now - iter_start).count());
            iter_moved.push_back(moved);
            iter_delta.push_back(use_delta ? 1 : 0);
            if (delta.record_labels) {
                const size_t old = iter_labels.size();
                iter_labels.resize(old + n);
                CHECK_CUDA_ERROR(cudaMemcpy(iter_labels.data() + old, d_clusters, n*sizeof(int32_t),
                                            cudaMemcpyDeviceToHost));
            }
            iter_start = std::chrono::high_resolution_clock::now();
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

    /* Error of the updated F: compare with a full product for the same labels */
    if (delta.check) {
        full_product(d_f_labels, F2_descr);
        CHECK_CUDA_ERROR(cudaDeviceSynchronize());
        thrust::counting_iterator<size_t> idx(0);
        delta_error = thrust::transform_reduce(thrust::device, idx, idx + nk, AbsDiffOp{d_F, d_distances}, 0.0,
                                               thrust::maximum<double>());
        delta_scale = thrust::transform_reduce(thrust::device, idx, idx + nk, AbsOp{d_distances}, 0.0,
                                               thrust::maximum<double>());
    }

    CHECK_CUDA_ERROR(cudaMemcpy(h_points_clusters.data(), d_clusters, sizeof(uint32_t)*n, cudaMemcpyDeviceToHost));
    if (points != nullptr) {
        for (size_t i = 0; i < n; i++) {
            points[i]->setCluster(h_points_clusters[i]);
        }
    }

    CHECK_CUSPARSE_ERROR(cusparseDestroyDnMat(F_descr));
    CHECK_CUSPARSE_ERROR(cusparseDestroyDnMat(F2_descr));
    if (d_spmm_buffer != nullptr) {
        CHECK_CUDA_ERROR(cudaFree(d_spmm_buffer));
    }
    CHECK_CUDA_ERROR(cudaFree(d_temp));
    CHECK_CUDA_ERROR(cudaFree(d_F));
    CHECK_CUDA_ERROR(cudaFree(d_distances));
    CHECK_CUDA_ERROR(cudaFree(d_f_labels));
    CHECK_CUDA_ERROR(cudaFree(d_moved));
    CHECK_CUDA_ERROR(cudaFree(d_num));
    CHECK_CUDA_ERROR(cudaFree(d_keys));
    CHECK_CUDA_ERROR(cudaFree(d_keys_sorted));
    CHECK_CUDA_ERROR(cudaFree(d_ids));
    CHECK_CUDA_ERROR(cudaFree(d_ids_sorted));
    CHECK_CUDA_ERROR(cudaFree(d_cols));
    CHECK_CUDA_ERROR(cudaFree(d_vals));
    CHECK_CUDA_ERROR(cudaFree(d_ones));
    CHECK_CUDA_ERROR(cudaFree(d_rowptr));
    CHECK_CUDA_ERROR(cudaFree(d_acc));
    CHECK_CUDA_ERROR(cudaFree(d_inv));
    CHECK_CUDA_ERROR(cudaFree(d_ctilde));
    CHECK_CUDA_ERROR(cudaFree(d_points_row_norms));
    CHECK_CUDA_ERROR(cudaFree(d_clusters_len));

    return converged;
}
