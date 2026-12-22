#ifndef __POPCORN_STACKED__
#define __POPCORN_STACKED__

/* Several kernel k-means instances (different initial clusters, or different
 * numbers of clusters k_t) that share one kernel or affinity matrix.
 *
 * The 0/1 cluster indicators of the s instances are stacked into one sparse
 * matrix V with R = sum_t k_t rows, so that each iteration needs one product
 * F = A V^T (n x R) for all instances: one SpMM, SpGEMM, or FlashKKM pass
 * instead of s. The rows are cluster-major: the rows of cluster c of all
 * instances with k_t > c are next to each other (row of (t, c) =
 * sum_{c' < c} |{u : k_u > c'}| + |{u < t : k_u > c}|; for equal k this is
 * c s + t).
 *
 * Cluster ids of different instances are arbitrary. With matching, each
 * iteration renumbers the clusters of every active instance to overlap most
 * with the clusters of a reference instance, so that neighboring rows of V
 * have similar points. Renumbering does not change the iteration of an
 * instance.
 *
 * Each instance stops on its own (same convergence test as run_kkm and
 * run_ncut). A stopped instance has no rows in V, so it costs nothing in
 * the product. */

#include <cstddef>
#include <cstdint>
#include <vector>

#include "ncut.cuh"

/* Cluster-major row layout of the stacked indicator */
struct StackedLayout
{
    uint32_t s = 0;
    uint32_t R = 0;
    std::vector<uint32_t> ks;     // k_t
    std::vector<uint32_t> koff;   // sum_{u < t} k_u: instance-major ("virtual") index of (t, 0)
    std::vector<int32_t> row;     // virtual index koff[t] + c -> row of V
};

StackedLayout make_stacked_layout(const std::vector<uint32_t>& ks);

struct StackedOptions
{
    bool ncut = false;            // false: kernel k-means (run_kkm), true: normalized cut (run_ncut)
    float sigma = 0.0f;           // ncut only
    uint64_t max_iter = 300;
    float tol = 1e-4f;
    bool check_converged = true;
    bool match = true;            // renumber clusters to match the reference instance
    /* Tree (delta) encoding of V: a row is stored as the difference to a parent
     * row (minimum spanning tree over the rows, built in each iteration), and
     * the parent results are added after the product. Only for affinities that
     * are linear in V (not FlashKKM), and R^2 <= 2^26. An iteration uses it
     * only if the encoded V has fewer than 0.9 times the nonzeros. */
    bool tree = false;
    /* Experimental delta mode: F is kept between iterations and updated with
     * the (instance, point) pairs that changed cluster, F += A (V_new -
     * V_old)^T, when their number is at most the limit of the affinity
     * (AffinitySums::delta_max_entries; delta_threshold < 0: its default).
     * Otherwise a full product. The clusters are then renumbered (match) only
     * before the first iteration. Affinities without sums_stacked_delta use
     * full products. */
    bool delta = false;
    float delta_threshold = -1.0f;
    /* If not null: per iteration, the seconds (with a device synchronization),
     * the moved pairs of the update, and 1 if it was a delta update */
    std::vector<double> * iter_seconds = nullptr;
    std::vector<uint32_t> * iter_moved = nullptr;
    std::vector<uint8_t> * iter_delta = nullptr;
};

/* Initial clusters: either labels (s x n, instance-major, values in [0, k_t)),
 * or seed points (for each instance k_t distinct point indices): cluster c
 * starts as the single point seeds[t][c], and one pass assigns every point to
 * the nearest seed in feature space (for ncut: in the feature space of the
 * weighted kernel K = sigma D^-1 + D^-1 A D^-1, with weights D). The seed pass
 * is not counted in n_iter. */
struct StackedInit
{
    std::vector<int32_t> labels;
    std::vector<std::vector<int32_t>> seeds;
};

/* k_t random distinct points per instance (std::mt19937_64 with this seed) */
std::vector<std::vector<int32_t>> random_seed_points(size_t n, const std::vector<uint32_t>& ks, uint64_t seed);

struct StackedRunResult
{
    std::vector<int32_t> labels;
    double score = 0.0;      // kkm: as KkmResult::score; ncut: as NcutResult::objective
    double ncut = 0.0;       // ncut only
    uint64_t n_iter = 0;
};

/* affinity: created with k = layout.R (buffers for R rows) */
std::vector<StackedRunResult> run_stacked(AffinitySums& affinity, size_t n, const StackedLayout& layout,
                                          const StackedInit& init, const StackedOptions& options);

#endif
