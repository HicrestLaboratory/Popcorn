#ifndef __FLASH_KMEANS__
#define __FLASH_KMEANS__

#include <cstdint>
#include <vector>

#include <cub/cub.cuh>

#include "../include/common.h"
#include "../include/point.hpp"
#include "flash_kernel.cuh"

/**
 * FlashKKM (Version 1): kernel k-means without storing the n x n kernel matrix.
 *
 * The points are kept sorted by cluster. Each iteration:
 *  1. E = K V^T with the fused kernel (flash_compute_E). K is computed block
 *     by block from the points, once per pair of blocks (K is symmetric), and
 *     never stored.
 *  2. z_p = E(p, c(p)), c~_c = (1/|c|) sum_{p in c} z_p.
 *  3. D(p, c) = -2 E(p, c) + c~_c; new cluster of p = argmin_c D(p, c).
 *     D is computed on the fly inside a CUB segmented argmin and not stored.
 *  4. Sort the points by their new cluster (CUB radix sort) and gather them.
 *
 * Initialization, convergence test, and objective are the same as in Kmeans.
 * The first GEMM uses TF32 or FP16 tensor cores (FP32 accumulation): the
 * points are rounded to TF32, or converted to FP16, once.
 * Memory: O(n*d + n*k) on the GPU.
 */
class FlashKmeans
{
  public:
    /* Points as Point objects; run() also sets their clusters */
    FlashKmeans(const size_t n, const uint32_t d, const uint32_t k, const float tol,
                Point<DATA_TYPE>** points, const FlashKernelParams params, const bool zscore,
                const FlashPrecision precision = FlashPrecision::tf32);

    /* Points as a row-major n x d array in host memory (copied) */
    FlashKmeans(const size_t n, const uint32_t d, const uint32_t k, const float tol,
                const DATA_TYPE * h_points, const FlashKernelParams params, const bool zscore,
                const FlashPrecision precision = FlashPrecision::tf32);
    ~FlashKmeans();

    /* Same semantics as Kmeans::run */
    uint64_t run(uint64_t maxiter, bool check_converged);

    inline double get_score() const {return score;}
    inline const std::vector<uint32_t>& get_labels() const {return h_labels;}

    /* Replace the clusters (input order, values in [0, k)), for example the
     * labels of an earlier fit, instead of the initial point i -> i mod k */
    void set_labels(const int32_t * labels);

    /* c~_c = (1/|c|^2) sum_{p,q in c} K(p, q) for the current clusters
     * (k values), from one pass over all pairs of blocks */
    std::vector<float> cluster_norms();

    /* Cluster of each of m new points Y (row-major m x d, host): argmin_c
     * -2 (1/|c|) sum_{p in c} K(y, p) + c~_c. The points are normalized with
     * the z-score statistics of the training points (if zscore) and use the
     * same precision. K(Y, P) is computed in blocks and never stored. */
    std::vector<int32_t> predict(const DATA_TYPE * h_Y, const size_t m, const std::vector<float>& ctilde);

    /* F = K 1_c for all clusters c: F(a, c) = sum_{b in c} K(a, b), for the
     * current clusters (set_labels), without storing K. d_F: n x k row-major
     * device array in input order (overwritten). Used for normalized cuts. */
    void affinity_sums(float * d_F);

    /* Stacked instances (stacked.cuh). F = K V^T for the stacked indicator V
     * (n x R row-major, input order); only the columns of the instances in
     * groups are written. d_labels: s x n labels in input order (-1: point
     * not in V). groups: instances that share one pass; the points are sorted
     * by the labels of the first instance of a group, and each K tile is used
     * for all instances of the group. row (host and device): virtual index
     * koff[t] + c -> row of V. Needs k >= R + 1 (constructor). Returns the
     * number of windows (block, window of FLASH_WINDOW rows) of each group.
     * count_only: only the windows (no product). */
    std::vector<int64_t> stacked_sums(const std::vector<std::vector<uint32_t>>& groups, uint32_t s, uint32_t R,
                                      const int32_t * d_all_labels, const uint32_t * h_ks, const uint32_t * h_koff,
                                      const int32_t * h_row, float * d_F, bool count_only = false);

    /* Stacked runs, delta mode: d_F(a, row) += sign * K(a, p) for the M pairs
     * (row, point p) sorted by row (cross mode of the fused kernel: all points
     * in input order x the listed points). d_F: n_pad x R row-major, input
     * order. max_entries: largest M (buffers, allocated on the first call). */
    void stacked_delta(const int32_t * d_rows_sorted, const int32_t * d_points, int M, bool plus, float * d_F,
                       uint32_t R, size_t max_entries);

    int blocks() const { return n_blocks; }
    int padded_features() const { return d_pad; }

    /* Experimental delta-V mode. run() keeps F = K Z^T for the 0/1 indicator
     * Z (unnormalized, in d_E). When at most threshold*n points changed
     * cluster, only the columns of K of these points are computed (cross
     * mode of the fused kernel: all points x moved points) and
     * F += K (Z_new - Z_old)^T; the points are not sorted again. Otherwise
     * the points are sorted and F comes from a full pass. refresh > 0: a full
     * pass after refresh delta updates in a row. check: after the last
     * iteration, compare F to a full pass (delta_error, delta_scale). */
    struct DeltaOptions
    {
        bool enabled = false;
        float threshold = 0.25f;
        uint32_t refresh = 0;
        bool check = false;
    };
    void set_delta(const DeltaOptions& options) { delta = options; }
    void set_record_times(const bool record) { record_times = record; }

    /* Per iteration (run() with record_times or delta mode): seconds (with a
     * device synchronization at the end), points that changed cluster, and
     * 1 if the iteration used a delta update */
    std::vector<double> iter_seconds;
    std::vector<uint32_t> iter_moved;
    std::vector<uint8_t> iter_delta;
    double delta_error = 0.0;            // check: max |F - F_full|
    double delta_scale = 0.0;            // check: max |F_full|

  private:
    DeltaOptions delta;
    bool record_times = false;
    uint64_t run_delta(uint64_t maxiter, bool check_converged);

    const size_t n;
    const uint32_t d, k;
    const float tol;
    const int n_pad, d_pad, k_pad, n_blocks;
    const FlashKernelParams params;
    const FlashPrecision precision;
    const size_t elem_bytes;     // 4 (tf32, stored as float) or 2 (fp16)
    Point<DATA_TYPE>** points;

    std::vector<uint32_t> h_labels;

    /* Points in input order (rounded to TF32 or converted to FP16, zero
     * padded) and their norms */
    void * d_P0;                 // n_pad x d_pad
    float * d_sqnorms0;          // n_pad
    /* Points sorted by cluster */
    void * d_P;                  // n_pad x d_pad
    float * d_sqnorms;           // n_pad
    int32_t * d_clusters;        // n_pad sorted labels, -1 for padded points
    int32_t * d_perm;            // n: sorted position -> input index
    int32_t * d_perm_next;       // n
    int32_t * d_labels;          // n: new label of each sorted position
    int32_t * d_sort_keys;       // n
    int32_t * d_iota;            // n: 0, 1, ..., n-1
    int32_t * d_order;           // n

    int32_t * d_block_cfirst;    // n_blocks
    int32_t * d_block_clast;     // n_blocks
    FlashWorkItem * d_work;
    int n_work;

    float * d_E;                 // n_pad x k_pad
    float * d_inv_len;           // k_pad
    float * d_ctilde;            // k_pad
    uint32_t * d_clusters_len;   // k_pad
    cub::KeyValuePair<int, float> * d_argmin;  // n
    double * d_cost;             // 1

    const bool zscore;
    double * d_zmean;            // d, z-score statistics of the points (if zscore)
    double * d_zstd;             // d

    void * d_temp;
    size_t temp_bytes;
    int sort_end_bit;

    double score;
    float cost;
    float last_cost;
    double kernel_diag_sum;

    /* Sort the points by d_labels (labels of the current sorted order) */
    void sort_by_labels();

    /* stacked_delta buffers (allocated on the first call) */
    int sd_cap_pad = 0;
    uint32_t sd_R = 0;
    void * d_sd_P = nullptr;           // sd_cap_pad x d_pad
    float * d_sd_sqnorms = nullptr;    // sd_cap_pad
    int32_t * d_sd_clusters = nullptr; // sd_cap_pad
    int32_t * d_sd_cfirst = nullptr;
    int32_t * d_sd_clast = nullptr;
    FlashWorkItem * d_sd_work = nullptr;
    float * d_sd_plus = nullptr;       // R values +1
    float * d_sd_minus = nullptr;      // R values -1

    /* stacked_sums buffers (allocated on the first call) */
    uint32_t st_s = 0, st_R = 0;
    int st_words = 0;
    int32_t * d_st_rows = nullptr;     // n_pad x s
    int32_t * d_st_lrow = nullptr;     // R: virtual index -> row of the group (-1: not in the group)
    int32_t * d_st_grow = nullptr;     // R: row of the group -> row of V
    uint32_t * d_st_inst = nullptr;    // s: instances of the group
    uint32_t * d_st_koff = nullptr;    // s
    uint32_t * d_st_mask = nullptr;    // n_blocks x words
    int32_t * d_st_wcount = nullptr;   // n_blocks + 1
    int32_t * d_st_wptr = nullptr;     // n_blocks + 1
    int32_t * d_st_win = nullptr;      // n_blocks x (R_pad / FLASH_WINDOW)
    float * d_st_ones = nullptr;       // R_pad
    float * d_st_E = nullptr;          // n_pad x R_pad
    void * d_st_temp = nullptr;
    size_t st_temp_bytes = 0;
};

#endif
