#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include <cub/cub.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include "stacked.cuh"
#include "cuda_utils.cuh"

namespace
{

/* Sort keys of the entries of V: entry i = t*n + a (point a of instance t)
 * has key row(t, label) if instance t is in V and the point has a label,
 * else R (after all rows). Value: the column a. */
__global__ void stacked_keys(const int32_t * labels, const char * in_v, const int32_t * row, const uint32_t * koff,
                             const uint32_t s, const size_t n, const uint32_t R, int32_t * keys, int32_t * cols)
{
    const size_t i = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (i < s*n) {
        const uint32_t t = i / n;
        const int32_t c = labels[i];
        keys[i] = (in_v[t] && c >= 0) ? row[koff[t] + c] : static_cast<int32_t>(R);
        cols[i] = static_cast<int32_t>(i % n);
    }
}

/* rowptr[r] = number of sorted keys < r, for r = 0..R */
__global__ void row_pointers(const int32_t * sorted_keys, const size_t count, int32_t * rowptr, const uint32_t R)
{
    const uint32_t r = threadIdx.x + blockIdx.x*blockDim.x;
    if (r <= R) {
        size_t lo = 0, hi = count;
        while (lo < hi) {
            const size_t mid = (lo + hi) / 2;
            if (sorted_keys[mid] < static_cast<int32_t>(r)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        rowptr[r] = static_cast<int32_t>(lo);
    }
}

/* Per row of V: w_r = sum of the weights of its points (1, or the degrees for
 * ncut) and G_r = sum_{a in r} F(a, r). Only instances in V. */
__global__ void stacked_stats(const float * F, const uint32_t R, const int32_t * labels, const char * in_v,
                              const int32_t * row, const uint32_t * koff, const uint32_t s, const size_t n,
                              const float * deg, double * w, double * G)
{
    const size_t i = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (i < s*n) {
        const uint32_t t = i / n;
        const size_t a = i % n;
        const int32_t c = labels[i];
        if (in_v[t] && c >= 0) {
            const int32_t r = row[koff[t] + c];
            atomicAdd(w + r, (deg != nullptr) ? static_cast<double>(deg[a]) : 1.0);
            atomicAdd(G + r, static_cast<double>(F[a*R + r]));
        }
    }
}

/* New cluster of point a in each active instance t (thread a*s + t):
 * argmin over the k_t clusters of the distance without the constant K(a, a)
 * (the expressions of KkmDistanceOp and NcutDistanceOp in ncut.cu; the first
 * minimum wins). The distances are compared in double, not rounded to float
 * as in run_kkm and run_ncut: in the seed pass, a point far from all seeds
 * has K(a, s) ~ 1e-7 for every seed s, and -2 K(a, s) + K(s, s) rounded to
 * float makes all seeds tie. Writes the label and the minimum (times the
 * degree for ncut) to mins[t*n + a]. */
__global__ void stacked_argmin(const float * F, const uint32_t R, int32_t * labels, const char * active,
                               const int32_t * row, const uint32_t * koff, const uint32_t * ks, const uint32_t s,
                               const size_t n, const double * w, const double * G, const float * deg,
                               const float sigma, double * mins)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx >= s*n) {
        return;
    }
    const size_t a = idx / s;
    const uint32_t t = idx % s;
    if (!active[t]) {
        return;
    }
    const size_t li = static_cast<size_t>(t)*n + a;
    const int32_t own = labels[li];
    const float * Fa = F + a*R;
    const int32_t * rt = row + koff[t];
    double best = INFINITY;
    int32_t best_c = 0;
    if (deg == nullptr) {
        for (uint32_t c = 0; c < ks[t]; ++c) {
            const int32_t r = rt[c];
            const double lc = w[r];
            const double v = (lc == 0.0) ? INFINITY : -2.0*Fa[r]/lc + G[r]/(lc*lc);
            if (v < best) {
                best = v;
                best_c = c;
            }
        }
        mins[li] = best;
    } else {
        const double da = deg[a];
        for (uint32_t c = 0; c < ks[t]; ++c) {
            const int32_t r = rt[c];
            const double sc = w[r];
            double v = INFINITY;
            if (sc != 0.0) {
                const double self = (own == static_cast<int32_t>(c)) ? 2.0*sigma/sc : 0.0;
                v = -2.0*Fa[r]/(da*sc) + G[r]/(sc*sc) + sigma/sc - self;
            }
            if (v < best) {
                best = v;
                best_c = c;
            }
        }
        mins[li] = da*best;
    }
    labels[li] = best_c;
}

/* O_t(c, c0) = |{a : label_t(a) = c, label_ref(a) = c0}| for active t != ref */
__global__ void overlap_counts(const int32_t * labels, const char * active, const size_t * ooff, const uint32_t s,
                               const size_t n, const uint32_t ref, const uint32_t k_ref, int32_t * O)
{
    const size_t i = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (i < s*n) {
        const uint32_t t = i / n;
        if (t != ref && active[t]) {
            const size_t a = i % n;
            atomicAdd(O + ooff[t] + static_cast<size_t>(labels[i])*k_ref + labels[static_cast<size_t>(ref)*n + a], 1);
        }
    }
}

/* For each cluster (t, c) of an active t != ref: the cluster c0 < min(k_t, k_ref)
 * of the reference with the largest overlap (virtual index v = koff[t] + c) */
__global__ void best_overlap(const int32_t * O, const size_t * ooff, const char * active, const uint32_t * koff,
                             const uint32_t * ks, const uint32_t s, const uint32_t ref, const uint32_t k_ref,
                             int32_t * best, int32_t * count)
{
    const uint32_t v = threadIdx.x + blockIdx.x*blockDim.x;
    uint32_t t = 0;
    while (t + 1 < s && koff[t + 1] <= v) {
        ++t;
    }
    if (t >= s || v >= koff[t] + ks[t] || t == ref || !active[t]) {
        return;
    }
    const uint32_t c = v - koff[t];
    const int32_t * Oc = O + ooff[t] + static_cast<size_t>(c)*k_ref;
    const uint32_t m = min(ks[t], k_ref);
    int32_t bc = 0, bn = -1;
    for (uint32_t c0 = 0; c0 < m; ++c0) {
        if (Oc[c0] > bn) {
            bn = Oc[c0];
            bc = c0;
        }
    }
    best[v] = bc;
    count[v] = bn;
}

__global__ void relabel(int32_t * labels, const int32_t * map, const size_t n)
{
    const size_t a = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (a < n) {
        labels[a] = map[labels[a]];
    }
}

/* ---- tree (delta) encoding of V ----
 * A row r of V is stored either in full or as Delta_r = V_r - V_p for a parent
 * row p; then F_r = F_p + (A Delta_r^T), and the parents are added level by
 * level after the product. The parents form a minimum spanning tree of the rows
 * of the active runs plus a root (edge weight nnz(V_r - V_p) between rows, |V_r|
 * to the root). */

/* O(v1, v2) = |cluster v1 intersect cluster v2| for virtual indices v1 < v2 of
 * different active runs (thread: point a) */
__global__ void pair_overlaps(const int32_t * labels, const char * in_v, const uint32_t * koff, const uint32_t s,
                              const size_t n, const uint32_t R, int32_t * O)
{
    const size_t a = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (a >= n) {
        return;
    }
    for (uint32_t t = 0; t < s; ++t) {
        const int32_t c = labels[static_cast<size_t>(t)*n + a];
        if (!in_v[t] || c < 0) {
            continue;
        }
        const size_t v1 = koff[t] + c;
        for (uint32_t u = t + 1; u < s; ++u) {
            const int32_t d = labels[static_cast<size_t>(u)*n + a];
            if (in_v[u] && d >= 0) {
                atomicAdd(O + v1*R + koff[u] + d, 1);
            }
        }
    }
}

/* Entries of the encoded V. Thread (a, u): r = the row of point a in run u. A
 * +1 entry (r, a) if r has no parent or a is not in the parent; a -1 entry
 * (ch, a) for each child ch of r that does not contain a. COUNT: number of
 * entries per thread; else write them at offset[idx] (key: row, payload:
 * column << 1 | (value < 0)). */
template <bool COUNT>
__global__ void tree_entries(const int32_t * labels, const char * in_v, const int32_t * row, const uint32_t * koff,
                             const uint32_t s, const size_t n, const int32_t * parent, const int32_t * child_ptr,
                             const int32_t * child, const int32_t * row_run, const int32_t * row_clus,
                             int32_t * count, const int32_t * offset, int32_t * keys, int64_t * pay)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx >= s*n) {
        return;
    }
    const size_t a = idx / s;
    const uint32_t u = idx % s;
    const int32_t c = labels[static_cast<size_t>(u)*n + a];
    if (!in_v[u] || c < 0) {
        if (COUNT) {
            count[idx] = 0;
        }
        return;
    }
    const int32_t r = row[koff[u] + c];
    int32_t m = 0;
    const int32_t pos = COUNT ? 0 : offset[idx];
    const int32_t p = parent[r];
    if (p < 0 || labels[static_cast<size_t>(row_run[p])*n + a] != row_clus[p]) {
        if (!COUNT) {
            keys[pos + m] = r;
            pay[pos + m] = static_cast<int64_t>(a) << 1;
        }
        ++m;
    }
    for (int32_t e = child_ptr[r]; e < child_ptr[r + 1]; ++e) {
        const int32_t ch = child[e];
        if (labels[static_cast<size_t>(row_run[ch])*n + a] != row_clus[ch]) {
            if (!COUNT) {
                keys[pos + m] = ch;
                pay[pos + m] = (static_cast<int64_t>(a) << 1) | 1;
            }
            ++m;
        }
    }
    if (COUNT) {
        count[idx] = m;
    }
}

__global__ void unpack_entries(const int64_t * pay, int32_t * cols, float * vals, const size_t count)
{
    const size_t i = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (i < count) {
        cols[i] = static_cast<int32_t>(pay[i] >> 1);
        vals[i] = (pay[i] & 1) ? -1.0f : 1.0f;
    }
}

/* F(a, rows[i]) += F(a, parents[i]) for the rows of one tree level */
__global__ void add_parent_rows(float * F, const uint32_t R, const int32_t * rows, const int32_t * parents,
                                const int nr, const size_t n)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    if (idx < static_cast<size_t>(nr)*n) {
        const int i = idx % nr;
        const size_t a = idx / nr;
        F[a*R + rows[i]] += F[a*R + parents[i]];
    }
}

struct InstanceOffsetOp
{
    const size_t n;
    __host__ __device__ size_t operator()(const size_t t) const { return t*n; }
};

int bits_for(const uint32_t x)
{
    int b = 1;
    while ((1ull << b) <= x) {
        ++b;
    }
    return b;
}

}


StackedLayout make_stacked_layout(const std::vector<uint32_t>& ks)
{
    StackedLayout L;
    L.s = static_cast<uint32_t>(ks.size());
    L.ks = ks;
    L.koff.resize(L.s);
    uint32_t kmax = 0;
    uint64_t total = 0;
    for (uint32_t t = 0; t < L.s; ++t) {
        if (ks[t] == 0) {
            throw std::invalid_argument("every number of clusters must be at least 1");
        }
        L.koff[t] = static_cast<uint32_t>(total);
        total += ks[t];
        kmax = std::max(kmax, ks[t]);
    }
    if (total >= (1ull << 30)) {
        throw std::invalid_argument("the total number of clusters of all instances must be less than 2^30");
    }
    L.R = static_cast<uint32_t>(total);
    L.row.resize(L.R);
    int32_t next = 0;
    for (uint32_t c = 0; c < kmax; ++c) {
        for (uint32_t t = 0; t < L.s; ++t) {
            if (c < ks[t]) {
                L.row[L.koff[t] + c] = next++;
            }
        }
    }
    return L;
}


std::vector<std::vector<int32_t>> random_seed_points(const size_t n, const std::vector<uint32_t>& ks,
                                                     const uint64_t seed)
{
    std::mt19937_64 rng(seed);
    std::vector<int32_t> idx(n);
    std::vector<std::vector<int32_t>> seeds(ks.size());
    for (size_t t = 0; t < ks.size(); ++t) {
        if (ks[t] > n) {
            throw std::invalid_argument("n_clusters must be in [1, n]");
        }
        std::iota(idx.begin(), idx.end(), 0);
        /* partial Fisher-Yates: the first k_t entries are a uniform random subset */
        for (uint32_t c = 0; c < ks[t]; ++c) {
            std::uniform_int_distribution<size_t> pick(c, n - 1);
            std::swap(idx[c], idx[pick(rng)]);
        }
        seeds[t].assign(idx.begin(), idx.begin() + ks[t]);
    }
    return seeds;
}


std::vector<StackedRunResult> run_stacked(AffinitySums& affinity, const size_t n, const StackedLayout& L,
                                          const StackedInit& init, const StackedOptions& o)
{
    const uint32_t s = L.s;
    const uint32_t R = L.R;
    const size_t sn = static_cast<size_t>(s)*n;
    if (sn >= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        throw std::invalid_argument("stacked runs: (number of instances) * n must be less than 2^31");
    }

    /* Initial labels (host) */
    std::vector<int32_t> h_labels(sn, -1);
    const bool seeded = init.labels.empty();
    if (seeded) {
        if (init.seeds.size() != s) {
            throw std::invalid_argument("one list of seed points per instance is needed");
        }
        for (uint32_t t = 0; t < s; ++t) {
            if (init.seeds[t].size() != L.ks[t]) {
                throw std::invalid_argument("each instance needs n_clusters seed points");
            }
            for (uint32_t c = 0; c < L.ks[t]; ++c) {
                const int32_t a = init.seeds[t][c];
                if (a < 0 || static_cast<size_t>(a) >= n || h_labels[t*n + a] >= 0) {
                    throw std::invalid_argument("seed points must be distinct point indices");
                }
                h_labels[t*n + a] = static_cast<int32_t>(c);
            }
        }
    } else {
        if (init.labels.size() != sn) {
            throw std::invalid_argument("init_labels must have n values per instance");
        }
        for (size_t i = 0; i < sn; ++i) {
            const int32_t c = init.labels[i];
            if (c < 0 || static_cast<uint32_t>(c) >= L.ks[i / n]) {
                throw std::invalid_argument("initial labels must be in [0, n_clusters)");
            }
        }
        h_labels = init.labels;
    }

    /* Reference instance for matching: the one with the most clusters (first if equal) */
    const uint32_t ref = static_cast<uint32_t>(std::max_element(L.ks.begin(), L.ks.end()) - L.ks.begin());
    const uint32_t k_ref = L.ks[ref];
    std::vector<size_t> h_ooff(s, 0);
    size_t o_total = 0;
    for (uint32_t t = 0; t < s; ++t) {
        h_ooff[t] = o_total;
        if (t != ref) {
            o_total += static_cast<size_t>(L.ks[t])*k_ref;
        }
    }
    /* Overlap counts larger than 1 GB: no matching */
    const bool match = o.match && s > 1 && o_total <= (size_t(1) << 28);

    /* ---- Device buffers, all allocated here ---- */
    int32_t * d_labels;
    int32_t * d_keys;
    int32_t * d_cols;
    int32_t * d_keys_sorted;
    int32_t * d_colind;
    float * d_ones;
    int32_t * d_rowptr;
    float * d_F;
    double * d_w;          // R
    double * d_G;          // R
    double * d_mins;       // s x n
    double * d_cost;       // s
    float * d_deg = nullptr;
    float * d_diag;
    char * d_in_v;
    char * d_active;
    int32_t * d_row;
    uint32_t * d_koff;
    uint32_t * d_ks;
    size_t * d_ooff = nullptr;
    int32_t * d_O = nullptr;
    int32_t * d_best = nullptr;
    int32_t * d_best_count = nullptr;
    int32_t * d_map = nullptr;
    CHECK_CUDA_ERROR(cudaMalloc(&d_labels, sizeof(int32_t)*sn));
    CHECK_CUDA_ERROR(cudaMalloc(&d_keys, sizeof(int32_t)*sn));
    CHECK_CUDA_ERROR(cudaMalloc(&d_cols, sizeof(int32_t)*sn));
    CHECK_CUDA_ERROR(cudaMalloc(&d_keys_sorted, sizeof(int32_t)*sn));
    CHECK_CUDA_ERROR(cudaMalloc(&d_colind, sizeof(int32_t)*sn));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ones, sizeof(float)*sn));
    CHECK_CUDA_ERROR(cudaMalloc(&d_rowptr, sizeof(int32_t)*(R + 1)));
    CHECK_CUDA_ERROR(cudaMalloc(&d_F, sizeof(float)*n*R));
    CHECK_CUDA_ERROR(cudaMalloc(&d_w, sizeof(double)*R));
    CHECK_CUDA_ERROR(cudaMalloc(&d_G, sizeof(double)*R));
    CHECK_CUDA_ERROR(cudaMalloc(&d_mins, sizeof(double)*sn));
    CHECK_CUDA_ERROR(cudaMalloc(&d_cost, sizeof(double)*s));
    CHECK_CUDA_ERROR(cudaMalloc(&d_diag, sizeof(float)*n));
    CHECK_CUDA_ERROR(cudaMalloc(&d_in_v, s));
    CHECK_CUDA_ERROR(cudaMalloc(&d_active, s));
    CHECK_CUDA_ERROR(cudaMalloc(&d_row, sizeof(int32_t)*R));
    CHECK_CUDA_ERROR(cudaMalloc(&d_koff, sizeof(uint32_t)*s));
    CHECK_CUDA_ERROR(cudaMalloc(&d_ks, sizeof(uint32_t)*s));
    if (o.ncut) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_deg, sizeof(float)*n));
    }
    if (match) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_ooff, sizeof(size_t)*s));
        CHECK_CUDA_ERROR(cudaMalloc(&d_O, sizeof(int32_t)*std::max<size_t>(o_total, 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_best, sizeof(int32_t)*R));
        CHECK_CUDA_ERROR(cudaMalloc(&d_best_count, sizeof(int32_t)*R));
        CHECK_CUDA_ERROR(cudaMalloc(&d_map, sizeof(int32_t)*R));
        CHECK_CUDA_ERROR(cudaMemcpy(d_ooff, h_ooff.data(), sizeof(size_t)*s, cudaMemcpyHostToDevice));
    }
    {
        const std::vector<float> ones(sn, 1.0f);
        CHECK_CUDA_ERROR(cudaMemcpy(d_ones, ones.data(), sizeof(float)*sn, cudaMemcpyHostToDevice));
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_labels, h_labels.data(), sizeof(int32_t)*sn, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_row, L.row.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_koff, L.koff.data(), sizeof(uint32_t)*s, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_ks, L.ks.data(), sizeof(uint32_t)*s, cudaMemcpyHostToDevice));

    /* Tree encoding buffers (all allocated here) */
    const bool tree = o.tree && s > 1 && affinity.linear_in_v() &&
                      static_cast<uint64_t>(R)*R <= (uint64_t(1) << 26);
    int32_t * d_PO = nullptr;            // R x R overlap counts (virtual indices)
    int32_t * h_PO = nullptr;            // pinned host copy
    int32_t * d_tcount = nullptr;       // s n + 1
    int32_t * d_toff = nullptr;         // s n + 1
    int32_t * d_tkeys = nullptr;        // s n
    int32_t * d_tkeys_sorted = nullptr;
    int64_t * d_tpay = nullptr;         // s n
    int64_t * d_tpay_sorted = nullptr;
    int32_t * d_tcols = nullptr;        // s n
    float * d_tvals = nullptr;          // s n
    int32_t * d_trowptr = nullptr;      // R + 1
    int32_t * d_tree = nullptr;         // parent (R), child_ptr (R + 1), child (R), row_run (R), row_clus (R),
                                        // level rows (R), level parents (R)
    std::vector<int32_t> h_row_run(R), h_row_clus(R), h_row_virt(R);
    for (uint32_t t = 0; t < s; ++t) {
        for (uint32_t c = 0; c < L.ks[t]; ++c) {
            const int32_t r = L.row[L.koff[t] + c];
            h_row_run[r] = static_cast<int32_t>(t);
            h_row_clus[r] = static_cast<int32_t>(c);
            h_row_virt[r] = static_cast<int32_t>(L.koff[t] + c);
        }
    }
    if (tree) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_PO, sizeof(int32_t)*R*R));
        CHECK_CUDA_ERROR(cudaMallocHost(&h_PO, sizeof(int32_t)*R*R));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tcount, sizeof(int32_t)*(sn + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_toff, sizeof(int32_t)*(sn + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tkeys, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tkeys_sorted, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tpay, sizeof(int64_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tpay_sorted, sizeof(int64_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tcols, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tvals, sizeof(float)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_trowptr, sizeof(int32_t)*(R + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tree, sizeof(int32_t)*(7*R + 1)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tree + 3*R + 1, h_row_run.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tree + 4*R + 1, h_row_clus.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
    }

    /* CUB temporary storage: radix sort of the V entries, per-instance sums
     * (tree encoding: scan of the entry counts, sort of the entries) */
    const int end_bit = bits_for(R);
    thrust::counting_iterator<size_t> first(0);
    auto inst_begin = thrust::make_transform_iterator(first, InstanceOffsetOp{n});
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(nullptr, b1, d_keys, d_keys_sorted, d_cols, d_colind,
                                                     static_cast<int>(sn), 0, end_bit));
    CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::Sum(nullptr, b2, d_mins, d_cost, static_cast<int>(s),
                                                     inst_begin, inst_begin + 1));
    if (tree) {
        CHECK_CUDA_ERROR(cub::DeviceScan::ExclusiveSum(nullptr, b3, d_tcount, d_toff, static_cast<int>(sn + 1)));
        CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(nullptr, b4, d_tkeys, d_tkeys_sorted, d_tpay,
                                                         d_tpay_sorted, static_cast<int>(sn), 0, end_bit));
    }
    const size_t temp_bytes = std::max(std::max(b1, b2), std::max(b3, b4));
    void * d_temp;
    CHECK_CUDA_ERROR(cudaMalloc(&d_temp, temp_bytes));

    const unsigned threads = 256;
    const unsigned blocks_sn = static_cast<unsigned>((sn + threads - 1) / threads);

    /* ---- Constant terms ---- */
    affinity.diagonal(d_diag);
    std::vector<float> h_diag(n);
    CHECK_CUDA_ERROR(cudaMemcpy(h_diag.data(), d_diag, sizeof(float)*n, cudaMemcpyDeviceToHost));
    double constant = 0.0;   // kkm: sum_a K(a, a); ncut: sum_a (sigma + A(a, a) / d_a)
    if (o.ncut) {
        affinity.degrees(d_deg);
        std::vector<float> h_deg(n);
        CHECK_CUDA_ERROR(cudaMemcpy(h_deg.data(), d_deg, sizeof(float)*n, cudaMemcpyDeviceToHost));
        for (size_t a = 0; a < n; ++a) {
            if (!(h_deg[a] > 0.0f)) {
                char msg[256];
                snprintf(msg, sizeof(msg), "normalized cut needs positive degrees, but point %zu has degree %g "
                                           "(the affinity matrix must be nonnegative, with no empty rows)",
                         a, static_cast<double>(h_deg[a]));
                throw std::invalid_argument(msg);
            }
            constant += static_cast<double>(o.sigma) + static_cast<double>(h_diag[a]) / h_deg[a];
        }
    } else {
        for (size_t a = 0; a < n; ++a) {
            constant += h_diag[a];
        }
    }

    std::vector<char> in_v(s, 1);
    cusparseSpMatDescr_t V = nullptr;
    StackedV S;
    S.R = R;
    S.s = s;
    S.n = n;
    S.d_labels = d_labels;
    S.d_row = d_row;
    S.h_ks = L.ks.data();
    S.h_koff = L.koff.data();
    S.h_row = L.row.data();
    S.h_in_v = in_v.data();

    /* Tree encoding of V for the current labels (V with the plain row
     * pointers d_rowptr must be built first). Returns false if the encoding
     * has 0.9 or more times the nonzeros of V (then V is used). The minimum
     * spanning tree (Prim, O(R^2)) is computed on the host from the overlap
     * counts; everything else is on the GPU. */
    const bool tree_log = getenv("POPCORN_STACKED_LOG") != nullptr;
    std::vector<int32_t> h_rowptr(R + 1), h_parent(R), h_child_ptr(R + 1), h_child(R), h_lv(2*R);
    std::vector<int32_t> h_level_start;
    std::vector<int64_t> key(R);
    std::vector<char> done(R);
    int64_t enc_nnz_last = 0;
    auto tree_encode = [&](const int32_t nnz, cusparseSpMatDescr_t& Venc) -> bool {
        const unsigned blocks_n = static_cast<unsigned>((n + threads - 1) / threads);
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_PO, 0, sizeof(int32_t)*R*R));
        pair_overlaps<<<blocks_n, threads>>>(d_labels, d_in_v, d_koff, s, n, R, d_PO);
        CHECK_CUDA_ERROR(cudaMemcpy(h_PO, d_PO, sizeof(int32_t)*R*R, cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaMemcpy(h_rowptr.data(), d_rowptr, sizeof(int32_t)*(R + 1), cudaMemcpyDeviceToHost));
        /* Prim over the rows of the runs in V, with a root: key = cost to attach */
        std::vector<int32_t> active;
        for (uint32_t r = 0; r < R; ++r) {
            h_parent[r] = -1;
            if (in_v[h_row_run[r]]) {
                active.push_back(static_cast<int32_t>(r));
                key[r] = h_rowptr[r + 1] - h_rowptr[r];
                done[r] = 0;
            }
        }
        auto weight = [&](const int32_t r1, const int32_t r2) -> int64_t {
            const int64_t sz = static_cast<int64_t>(h_rowptr[r1 + 1] - h_rowptr[r1]) + (h_rowptr[r2 + 1] - h_rowptr[r2]);
            if (h_row_run[r1] == h_row_run[r2]) {
                return sz;     // clusters of one run are disjoint
            }
            const int32_t v1 = std::min(h_row_virt[r1], h_row_virt[r2]);
            const int32_t v2 = std::max(h_row_virt[r1], h_row_virt[r2]);
            return sz - 2*static_cast<int64_t>(h_PO[static_cast<size_t>(v1)*R + v2]);
        };
        std::vector<int32_t> order;   // rows in the order they join the tree (parents before children)
        order.reserve(active.size());
        for (size_t step = 0; step < active.size(); ++step) {
            int32_t v = -1;
            for (const int32_t r : active) {
                if (!done[r] && (v < 0 || key[r] < key[v])) {
                    v = r;
                }
            }
            done[v] = 1;
            order.push_back(v);
            for (const int32_t r : active) {
                if (!done[r]) {
                    const int64_t w = weight(r, v);
                    if (w < key[r]) {
                        key[r] = w;
                        h_parent[r] = v;
                    }
                }
            }
        }
        int64_t enc_nnz = 0;
        for (const int32_t r : active) {
            enc_nnz += key[r];
        }
        enc_nnz_last = enc_nnz;
        if (enc_nnz >= 0.9*static_cast<double>(nnz)) {
            return false;
        }
        /* children (CSR) and levels by depth */
        std::fill(h_child_ptr.begin(), h_child_ptr.end(), 0);
        for (const int32_t r : active) {
            if (h_parent[r] >= 0) {
                h_child_ptr[h_parent[r] + 1] += 1;
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            h_child_ptr[r + 1] += h_child_ptr[r];
        }
        std::vector<int32_t> fill(h_child_ptr.begin(), h_child_ptr.end() - 1);
        std::vector<int32_t> depth(R, 0);
        int32_t max_depth = 0;
        for (const int32_t r : order) {
            if (h_parent[r] >= 0) {
                h_child[fill[h_parent[r]]++] = r;
                depth[r] = depth[h_parent[r]] + 1;
                max_depth = std::max(max_depth, depth[r]);
            }
        }
        h_level_start.assign(max_depth + 2, 0);
        for (const int32_t r : order) {
            if (depth[r] > 0) {
                h_level_start[depth[r] + 1] += 1;
            }
        }
        for (int32_t d = 1; d <= max_depth; ++d) {
            h_level_start[d + 1] += h_level_start[d];
        }
        std::vector<int32_t> lpos(h_level_start.begin(), h_level_start.end());
        const int32_t n_child = h_level_start[max_depth + 1];
        for (const int32_t r : order) {
            if (depth[r] > 0) {
                const int32_t i = lpos[depth[r]]++;
                h_lv[i] = r;
                h_lv[n_child + i] = h_parent[r];
            }
        }
        int32_t * d_parent = d_tree;
        int32_t * d_child_ptr = d_tree + R;
        int32_t * d_child = d_tree + 2*R + 1;
        CHECK_CUDA_ERROR(cudaMemcpy(d_parent, h_parent.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_child_ptr, h_child_ptr.data(), sizeof(int32_t)*(R + 1), cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_child, h_child.data(), sizeof(int32_t)*std::max(n_child, 1),
                                    cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tree + 5*R + 1, h_lv.data(), sizeof(int32_t)*std::max(n_child, 1),
                                    cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tree + 6*R + 1, h_lv.data() + n_child, sizeof(int32_t)*std::max(n_child, 1),
                                    cudaMemcpyHostToDevice));
        /* entries: count, scan, write, sort by row (stable: columns stay increasing) */
        const int32_t * d_row_run = d_tree + 3*R + 1;
        const int32_t * d_row_clus = d_tree + 4*R + 1;
        tree_entries<true><<<blocks_sn, threads>>>(d_labels, d_in_v, d_row, d_koff, s, n, d_parent, d_child_ptr,
                                                   d_child, d_row_run, d_row_clus, d_tcount, nullptr, nullptr,
                                                   nullptr);
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_tcount + sn, 0, sizeof(int32_t)));
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceScan::ExclusiveSum(d_temp, b, d_tcount, d_toff, static_cast<int>(sn + 1)));
        tree_entries<false><<<blocks_sn, threads>>>(d_labels, d_in_v, d_row, d_koff, s, n, d_parent, d_child_ptr,
                                                    d_child, d_row_run, d_row_clus, nullptr, d_toff, d_tkeys,
                                                    d_tpay);
        int32_t total = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&total, d_toff + sn, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (total != enc_nnz) {
            throw std::logic_error("tree encoding: entry count differs from the tree cost");
        }
        b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(d_temp, b, d_tkeys, d_tkeys_sorted, d_tpay, d_tpay_sorted,
                                                         total, 0, end_bit));
        unpack_entries<<<(total + threads - 1)/threads, threads>>>(d_tpay_sorted, d_tcols, d_tvals, total);
        row_pointers<<<(R + 1 + threads - 1)/threads, threads>>>(d_tkeys_sorted, total, d_trowptr, R);
        CHECK_CUSPARSE_ERROR(cusparseCreateCsr(&Venc, R, n, total, d_trowptr, d_tcols, d_tvals,
                                               CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                               CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        return true;
    };
    /* After the product with the encoded V: F_r += F_parent(r), by level */
    auto add_parents = [&]() {
        /* level rows at d_tree + 5R + 1, their parents at d_tree + 6R + 1 (same order) */
        for (size_t d = 1; d + 1 < h_level_start.size(); ++d) {
            const int nr = h_level_start[d + 1] - h_level_start[d];
            if (nr > 0) {
                const size_t count = static_cast<size_t>(nr)*n;
                add_parent_rows<<<(count + threads - 1)/threads, threads>>>(
                    d_F, R, d_tree + 5*R + 1 + h_level_start[d], d_tree + 6*R + 1 + h_level_start[d], nr, n);
            }
        }
    };

    /* V from the current labels of the instances in in_v, then F = A V^T and the row statistics */
    auto product_and_stats = [&](const bool allow_tree) {
        CHECK_CUDA_ERROR(cudaMemcpy(d_in_v, in_v.data(), s, cudaMemcpyHostToDevice));
        stacked_keys<<<blocks_sn, threads>>>(d_labels, d_in_v, d_row, d_koff, s, n, R, d_keys, d_cols);
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(d_temp, b, d_keys, d_keys_sorted, d_cols, d_colind,
                                                         static_cast<int>(sn), 0, end_bit));
        row_pointers<<<(R + 1 + threads - 1)/threads, threads>>>(d_keys_sorted, sn, d_rowptr, R);
        int32_t nnz = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&nnz, d_rowptr + R, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (V != nullptr) {
            CHECK_CUSPARSE_ERROR(cusparseDestroySpMat(V));
        }
        CHECK_CUSPARSE_ERROR(cusparseCreateCsr(&V, R, n, nnz, d_rowptr, d_colind, d_ones,
                                               CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                               CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
        S.V = V;
        S.nnz = nnz;
        cusparseSpMatDescr_t Venc = nullptr;
        bool encoded = false;
        if (tree && allow_tree) {
            const auto t0 = std::chrono::steady_clock::now();
            encoded = tree_encode(nnz, Venc);
            if (tree_log) {
                CHECK_CUDA_ERROR(cudaDeviceSynchronize());
                fprintf(stderr, "stacked tree: nnz %d, encoded %lld (%.3f), %s, depth %zu, build %.2f ms\n", nnz,
                        static_cast<long long>(enc_nnz_last), enc_nnz_last / std::max(1.0, static_cast<double>(nnz)),
                        encoded ? "used" : "not used", encoded ? h_level_start.size() - 2 : 0,
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            if (encoded) {
                S.V = Venc;
                S.nnz = enc_nnz_last;
            }
        }
        affinity.sums_stacked(S, d_F);
        if (encoded) {
            add_parents();
            CHECK_CUSPARSE_ERROR(cusparseDestroySpMat(Venc));
        }
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_w, 0, sizeof(double)*R));
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_G, 0, sizeof(double)*R));
        stacked_stats<<<blocks_sn, threads>>>(d_F, R, d_labels, d_in_v, d_row, d_koff, s, n, d_deg, d_w, d_G);
    };

    auto assign = [&]() {
        CHECK_CUDA_ERROR(cudaMemcpy(d_active, in_v.data(), s, cudaMemcpyHostToDevice));
        stacked_argmin<<<blocks_sn, threads>>>(d_F, R, d_labels, d_active, d_row, d_koff, d_ks, s, n, d_w, d_G,
                                               d_deg, o.sigma, d_mins);
    };

    /* Renumber the clusters of the active instances to match the reference */
    std::vector<int32_t> h_best(R), h_count(R), h_map(R);
    auto match_clusters = [&]() {
        if (!match) {
            return;
        }
        CHECK_CUDA_ERROR(cudaMemcpy(d_active, in_v.data(), s, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_O, 0, sizeof(int32_t)*o_total));
        overlap_counts<<<blocks_sn, threads>>>(d_labels, d_active, d_ooff, s, n, ref, k_ref, d_O);
        best_overlap<<<(R + threads - 1)/threads, threads>>>(d_O, d_ooff, d_active, d_koff, d_ks, s, ref, k_ref,
                                                              d_best, d_best_count);
        CHECK_CUDA_ERROR(cudaMemcpy(h_best.data(), d_best, sizeof(int32_t)*R, cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaMemcpy(h_count.data(), d_best_count, sizeof(int32_t)*R, cudaMemcpyDeviceToHost));
        for (uint32_t t = 0; t < s; ++t) {
            if (t == ref || !in_v[t]) {
                continue;
            }
            const uint32_t kt = L.ks[t];
            const uint32_t off = L.koff[t];
            /* Greedy: clusters with the largest overlap first take their best reference id */
            std::vector<uint32_t> order(kt);
            std::iota(order.begin(), order.end(), 0);
            std::stable_sort(order.begin(), order.end(),
                             [&](uint32_t x, uint32_t y) { return h_count[off + x] > h_count[off + y]; });
            std::vector<char> used(kt, 0);
            for (uint32_t c = 0; c < kt; ++c) {
                h_map[off + c] = -1;
            }
            for (uint32_t c : order) {
                const int32_t c0 = h_best[off + c];
                if (h_count[off + c] > 0 && !used[c0]) {
                    h_map[off + c] = c0;
                    used[c0] = 1;
                }
            }
            uint32_t next = 0;
            bool identity = true;
            for (uint32_t c = 0; c < kt; ++c) {
                if (h_map[off + c] < 0) {
                    while (used[next]) {
                        ++next;
                    }
                    h_map[off + c] = static_cast<int32_t>(next);
                    used[next] = 1;
                }
                identity = identity && (h_map[off + c] == static_cast<int32_t>(c));
            }
            if (!identity) {
                CHECK_CUDA_ERROR(cudaMemcpy(d_map + off, h_map.data() + off, sizeof(int32_t)*kt,
                                            cudaMemcpyHostToDevice));
                relabel<<<(n + threads - 1)/threads, threads>>>(d_labels + static_cast<size_t>(t)*n, d_map + off, n);
            }
        }
    };

    /* ---- Seed pass: each cluster starts as one point ---- */
    if (seeded) {
        product_and_stats(false);   // one-point clusters: nothing to share
        assign();
    }
    match_clusters();

    /* ---- Iterations ---- */
    std::vector<StackedRunResult> results(s);
    std::vector<double> h_cost(s);
    std::vector<float> last_cost_f(s, 0.0f);
    std::vector<double> last_cost(s, 0.0);
    for (uint32_t t = 0; t < s; ++t) {
        results[t].n_iter = o.max_iter;
    }
    for (uint64_t iter = 1; iter <= o.max_iter; ++iter) {
        product_and_stats(true);
        assign();
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceSegmentedReduce::Sum(d_temp, b, d_mins, d_cost, static_cast<int>(s),
                                                         inst_begin, inst_begin + 1));
        CHECK_CUDA_ERROR(cudaMemcpy(h_cost.data(), d_cost, sizeof(double)*s, cudaMemcpyDeviceToHost));
        bool any = false;
        for (uint32_t t = 0; t < s; ++t) {
            if (!in_v[t]) {
                continue;
            }
            bool stop = (iter == o.max_iter);
            if (o.ncut) {
                /* as run_ncut */
                const double cost = h_cost[t] + constant;
                if (!stop && o.check_converged && iter > 1 && std::abs(cost - last_cost[t]) < o.tol) {
                    results[t].n_iter = iter;
                    stop = true;
                }
                last_cost[t] = cost;
            } else {
                /* as run_kkm: the test uses the cost without the constant, in FP32 */
                const float cost = static_cast<float>(h_cost[t]);
                results[t].score = h_cost[t] + constant;
                if (!stop && o.check_converged && iter > 1 && std::abs(cost - last_cost_f[t]) < o.tol) {
                    results[t].n_iter = iter;
                    stop = true;
                }
                last_cost_f[t] = cost;
            }
            if (stop) {
                in_v[t] = 0;
            }
            any = any || !stop;
        }
        if (!any) {
            break;
        }
        match_clusters();
    }

    /* ---- ncut: exact objective and cut of the final labels (all instances) ---- */
    if (o.ncut) {
        std::fill(in_v.begin(), in_v.end(), 1);
        product_and_stats(true);
        std::vector<double> h_w(R), h_G(R);
        CHECK_CUDA_ERROR(cudaMemcpy(h_w.data(), d_w, sizeof(double)*R, cudaMemcpyDeviceToHost));
        CHECK_CUDA_ERROR(cudaMemcpy(h_G.data(), d_G, sizeof(double)*R, cudaMemcpyDeviceToHost));
        for (uint32_t t = 0; t < s; ++t) {
            double assoc = 0.0;
            uint32_t nonempty = 0;
            for (uint32_t c = 0; c < L.ks[t]; ++c) {
                const int32_t r = L.row[L.koff[t] + c];
                if (h_w[r] > 0.0) {
                    assoc += h_G[r] / h_w[r];
                    nonempty += 1;
                }
            }
            results[t].score = constant - static_cast<double>(o.sigma)*nonempty - assoc;
            results[t].ncut = nonempty - assoc;
        }
    }

    CHECK_CUDA_ERROR(cudaMemcpy(h_labels.data(), d_labels, sizeof(int32_t)*sn, cudaMemcpyDeviceToHost));
    for (uint32_t t = 0; t < s; ++t) {
        results[t].labels.assign(h_labels.begin() + static_cast<size_t>(t)*n,
                                 h_labels.begin() + static_cast<size_t>(t + 1)*n);
    }

    if (V != nullptr) {
        CHECK_CUSPARSE_ERROR(cusparseDestroySpMat(V));
    }
    CHECK_CUDA_ERROR(cudaFree(d_temp));
    CHECK_CUDA_ERROR(cudaFree(d_labels));
    CHECK_CUDA_ERROR(cudaFree(d_keys));
    CHECK_CUDA_ERROR(cudaFree(d_cols));
    CHECK_CUDA_ERROR(cudaFree(d_keys_sorted));
    CHECK_CUDA_ERROR(cudaFree(d_colind));
    CHECK_CUDA_ERROR(cudaFree(d_ones));
    CHECK_CUDA_ERROR(cudaFree(d_rowptr));
    CHECK_CUDA_ERROR(cudaFree(d_F));
    CHECK_CUDA_ERROR(cudaFree(d_w));
    CHECK_CUDA_ERROR(cudaFree(d_G));
    CHECK_CUDA_ERROR(cudaFree(d_mins));
    CHECK_CUDA_ERROR(cudaFree(d_cost));
    CHECK_CUDA_ERROR(cudaFree(d_deg));
    CHECK_CUDA_ERROR(cudaFree(d_diag));
    CHECK_CUDA_ERROR(cudaFree(d_in_v));
    CHECK_CUDA_ERROR(cudaFree(d_active));
    CHECK_CUDA_ERROR(cudaFree(d_row));
    CHECK_CUDA_ERROR(cudaFree(d_koff));
    CHECK_CUDA_ERROR(cudaFree(d_ks));
    CHECK_CUDA_ERROR(cudaFree(d_ooff));
    CHECK_CUDA_ERROR(cudaFree(d_O));
    CHECK_CUDA_ERROR(cudaFree(d_best));
    CHECK_CUDA_ERROR(cudaFree(d_best_count));
    CHECK_CUDA_ERROR(cudaFree(d_map));
    CHECK_CUDA_ERROR(cudaFree(d_PO));
    CHECK_CUDA_ERROR(cudaFreeHost(h_PO));
    CHECK_CUDA_ERROR(cudaFree(d_tcount));
    CHECK_CUDA_ERROR(cudaFree(d_toff));
    CHECK_CUDA_ERROR(cudaFree(d_tkeys));
    CHECK_CUDA_ERROR(cudaFree(d_tkeys_sorted));
    CHECK_CUDA_ERROR(cudaFree(d_tpay));
    CHECK_CUDA_ERROR(cudaFree(d_tpay_sorted));
    CHECK_CUDA_ERROR(cudaFree(d_tcols));
    CHECK_CUDA_ERROR(cudaFree(d_tvals));
    CHECK_CUDA_ERROR(cudaFree(d_trowptr));
    CHECK_CUDA_ERROR(cudaFree(d_tree));
    return results;
}
