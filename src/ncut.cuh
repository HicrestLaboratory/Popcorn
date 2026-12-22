#ifndef __POPCORN_NCUT__
#define __POPCORN_NCUT__

/* Normalized cut as weighted kernel k-means (Dhillon, Guan, Kulis, "Kernel
 * k-means, spectral clustering and normalized cuts", KDD 2004): weights
 * w = D (the degrees, D(a, a) = sum_b A(a, b)) and kernel
 * K = sigma D^-1 + D^-1 A D^-1 for a symmetric affinity matrix A.
 *
 * With these weights and this kernel, the weighted distance of point a to
 * cluster c needs only F = A V^T (V: 0/1 cluster indicator, k x n):
 *   dist(a, c) = K(a, a) - 2 F(a, c) / (d_a s_c) + G_c / s_c^2
 *                + sigma / s_c - 2 sigma [c(a) = c] / s_c
 * with s_c = sum_{b in c} d_b and G_c = sum_{b in c} F(b, c). K is never formed. */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <cusparse.h>

#include "kmeans.cuh"
#include "flash/flash_kernel.cuh"

/* Stacked 0/1 cluster indicator of s k-means instances (stacked.cuh) */
struct StackedV
{
    cusparseSpMatDescr_t V;      // R x n CSR, values 1
    int64_t nnz;
    uint32_t R;
    uint32_t s;
    size_t n;
    const int32_t * d_labels;    // s x n, instance-major, in input order; -1: point not in V
    const int32_t * d_row;       // virtual index koff[t] + c -> row of V
    const uint32_t * h_ks;       // k_t
    const uint32_t * h_koff;     // sum_{u < t} k_u
    const int32_t * h_row;       // as d_row
    const char * h_in_v;         // instance t has rows in V
};

/* Experimental: difference of two stacked indicators (stacked.cuh, delta
 * mode). M moved (instance, point) pairs; entry e < M is +1 in the new row of
 * the pair, entry M + e is -1 in its old row. Each half is sorted by row. */
struct StackedDelta
{
    int32_t M;
    size_t max_entries;              // largest M of the run (buffer sizes)
    const int32_t * d_rows;          // 2M rows of V
    const int32_t * d_cols;          // 2M points
    const int32_t * d_rowptr_plus;   // R + 1 offsets into the first half
    const int32_t * d_rowptr_minus;  // R + 1 offsets into the second half
    const float * d_ones;            // at least M values 1
    uint32_t R;
    size_t n;
};

/* A symmetric matrix (an affinity A, or a kernel matrix K), used only through
 * these operations (device arrays) */
class AffinitySums
{
  public:
    virtual ~AffinitySums() = default;
    /* F(a, c) = sum_{b in c} A(a, b): n x k row-major, overwritten.
     * Labels in input order, on the device and on the host. */
    virtual void sums(const int32_t * d_labels, const int32_t * h_labels, float * d_F) = 0;
    /* d(a) = sum_b A(a, b) */
    virtual void degrees(float * d_deg) = 0;
    /* A(a, a) */
    virtual void diagonal(float * d_diag) = 0;
    /* F = A V^T for the stacked indicator: n x R row-major, overwritten. Only
     * the columns of the rows of the instances in V must be set. The object
     * must have been created with k = R. */
    virtual void sums_stacked(const StackedV& V, float * d_F) = 0;
    /* True if sums_stacked uses V only through a product linear in V (then V
     * may have values other than 1, for example the tree encoding) */
    virtual bool linear_in_v() const { return true; }
    /* Delta mode of the stacked runs. Largest number of moved (instance,
     * point) pairs for which the delta update is used, for `active` instances
     * in V (threshold < 0: the default of the class). 0: not supported. */
    virtual size_t delta_max_entries(size_t, uint32_t, float) const { return 0; }
    /* Largest number of pairs that sums_stacked_delta accepts for s instances (buffer sizes) */
    virtual size_t delta_capacity(size_t, uint32_t) const { return 0; }
    /* F += A (V_new - V_old)^T. d_F has at least n + 128 rows. */
    virtual void sums_stacked_delta(const StackedDelta&, float *)
    {
        throw std::logic_error("sums_stacked_delta is not supported by this affinity");
    }
};

/* A = kappa(X X^T) from points (row-major n x d, host; z-score normalized if
 * zscore). linear with low_rank_linear: low rank, F = X (X^T V^T), O(n d k)
 * per iteration, A never formed (low_rank_linear = false: linear is handled
 * like the other kernels). Other kernels: flash = false stores A (4 n^2 bytes,
 * FP32; the Gram matrix in FP32, or with FP16 inputs and FP32 accumulation if
 * precision is fp16)
 * and uses cuSPARSE SpMM; flash = true uses FlashKKM (A never stored). */
std::unique_ptr<AffinitySums> make_points_affinity(const float * X, size_t n, uint32_t d, uint32_t k,
                                                   Kmeans::Kernel kernel, const KernelParams& params,
                                                   bool zscore, bool flash, FlashPrecision precision,
                                                   bool low_rank_linear = true);

/* Dense symmetric n x n affinity (row-major, host), stored on the GPU */
std::unique_ptr<AffinitySums> make_dense_affinity(const float * A, size_t n, uint32_t k);

/* Sparse symmetric affinity in CSR (host arrays, column indices sorted within
 * each row, nnz < 2^31): F^T = V A with cuSPARSE SpGEMM in each iteration */
std::unique_ptr<AffinitySums> make_sparse_affinity(const int64_t * indptr, const int32_t * indices,
                                                   const float * values, size_t n, uint32_t k);

/* Sparse points P (n x d CSR, host arrays, column indices sorted within each
 * row, nnz < 2^31) and A = kappa(P P^T). The Gram matrix P P^T is computed
 * with cuSPARSE SpGEMM. If kappa(0) = 0 (linear; polynomial and sigmoid with
 * coef0 = 0), A keeps the sparsity of P P^T and each iteration computes V A
 * with SpGEMM. Otherwise (gaussian; polynomial and sigmoid with coef0 != 0)
 * A is dense (4 n^2 bytes) and each iteration uses SpMM.
 * linear with low_rank_linear: P P^T is not formed; F = P (P^T V^T), with
 * V P by SpGEMM and P C by SpMM, O(nnz(P) k) per iteration. */
std::unique_ptr<AffinitySums> make_sparse_points_affinity(const int64_t * indptr, const int32_t * indices,
                                                          const float * values, size_t n, uint32_t d, uint32_t k,
                                                          Kmeans::Kernel kernel, const KernelParams& params,
                                                          bool low_rank_linear);

struct NcutResult
{
    std::vector<int32_t> labels;
    double objective = 0.0;   // weighted kernel k-means objective of the final labels
    double ncut = 0.0;        // normalized cut of the final labels: sum_c links(c, V \ c) / deg(c)
    uint64_t n_iter = 0;
};

/* Weighted kernel k-means iterations (initial clusters: init_labels, n values
 * in [0, k), or point i in i mod k if init_labels is null).
 * The convergence test compares the objective (with the centroids of the
 * previous iteration) between iterations, as in Kmeans::run. One extra pass
 * at the end computes the exact objective and cut of the final labels. */
NcutResult run_ncut(AffinitySums& affinity, size_t n, uint32_t k, float sigma,
                    uint64_t max_iter, float tol, bool check_converged,
                    const int32_t * init_labels = nullptr);

/* Unweighted kernel k-means for a kernel matrix K that is available only
 * through AffinitySums (for example a sparse K): F = K V^T with a 0/1 V, and
 * D(a, c) = K(a, a) - 2 F(a, c) / |c| + G_c / |c|^2, G_c = sum_{b in c} F(b, c).
 * Same initialization, convergence test, and score as Kmeans::run: score is
 * sum_a K(a, a) + sum_a min_c (D(a, c) - K(a, a)) of the last iteration. */
struct KkmResult
{
    std::vector<int32_t> labels;
    double score = 0.0;
    uint64_t n_iter = 0;
};

KkmResult run_kkm(AffinitySums& kernel, size_t n, uint32_t k, uint64_t max_iter, float tol, bool check_converged,
                  const int32_t * init_labels = nullptr);

#endif
