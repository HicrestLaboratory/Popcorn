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

/* Weights of the spanning-tree graph on the R rows plus a root (node R):
 * W(i, j) = |r_i| + |r_j| - 2 |r_i & r_j| between rows (rows of one run are
 * disjoint), W(i, R) = |r_i|. Rows of runs not in V: no edges (UINT32_MAX). */
__global__ void tree_weights(const int32_t * O, const int32_t * rowptr, const int32_t * row_run,
                             const int32_t * row_virt, const char * in_v, const uint32_t R, uint32_t * W)
{
    const size_t idx = threadIdx.x + static_cast<size_t>(blockIdx.x)*blockDim.x;
    const size_t N = R + 1;
    if (idx >= N*N) {
        return;
    }
    const uint32_t i = idx / N;
    const uint32_t j = idx % N;
    uint32_t w = UINT32_MAX;
    if (i != j) {
        const bool ai = (i == R) || in_v[row_run[i]];
        const bool aj = (j == R) || in_v[row_run[j]];
        if (ai && aj) {
            if (i == R || j == R) {
                const uint32_t r = (i == R) ? j : i;
                w = rowptr[r + 1] - rowptr[r];
            } else {
                const int64_t sz = static_cast<int64_t>(rowptr[i + 1] - rowptr[i]) + (rowptr[j + 1] - rowptr[j]);
                int64_t ov = 0;
                if (row_run[i] != row_run[j]) {
                    const int32_t v1 = min(row_virt[i], row_virt[j]);
                    const int32_t v2 = max(row_virt[i], row_virt[j]);
                    ov = O[static_cast<size_t>(v1)*R + v2];
                }
                w = static_cast<uint32_t>(sz - 2*ov);
            }
        }
    }
    W[idx] = w;
}

/* Borůvka, one round, step 1: for each node i (one block), the smallest edge to
 * another component, key = (weight << 27) | edge id (edge id = min * N + max,
 * so keys are unique); atomicMin into the component's best key. */
__global__ void boruvka_min_edges(const uint32_t * W, const int32_t * comp, const uint32_t N,
                                  unsigned long long * best)
{
    using Reduce = cub::BlockReduce<unsigned long long, 256>;
    __shared__ typename Reduce::TempStorage tmp;
    const uint32_t i = blockIdx.x;
    const int32_t ci = comp[i];
    unsigned long long key = ULLONG_MAX;
    for (uint32_t j = threadIdx.x; j < N; j += blockDim.x) {
        const uint32_t w = W[static_cast<size_t>(i)*N + j];
        if (w != UINT32_MAX && comp[j] != ci) {
            const unsigned long long e = static_cast<unsigned long long>(min(i, j))*N + max(i, j);
            const unsigned long long kk = (static_cast<unsigned long long>(w) << 27) | e;
            key = kk < key ? kk : key;
        }
    }
    key = Reduce(tmp).Reduce(key, cub::Min());
    if (threadIdx.x == 0 && key != ULLONG_MAX) {
        atomicMin(best + ci, key);
    }
}

/* Borůvka, one round, step 2 (one block): each component hooks to the component
 * at the other end of its best edge (a mutual pair keeps the smaller id as the
 * root), records that edge, then pointer jumping gives the new component of
 * every node. A round with no best edges changes nothing. */
__global__ void boruvka_merge(int32_t * comp, int32_t * hook, unsigned long long * best, const uint32_t N,
                              int32_t * edges, int32_t * n_edges, int32_t * err)
{
    __shared__ int changed;
    __shared__ int steps;
    for (uint32_t c = threadIdx.x; c < N; c += blockDim.x) {
        hook[c] = c;
        if (comp[c] == static_cast<int32_t>(c) && best[c] != ULLONG_MAX) {
            const unsigned long long e = best[c] & ((1ull << 27) - 1);
            const uint32_t u = e / N, v = e % N;
            hook[c] = (comp[u] == static_cast<int32_t>(c)) ? comp[v] : comp[u];
        }
    }
    __syncthreads();
    for (uint32_t c = threadIdx.x; c < N; c += blockDim.x) {
        const int32_t d = hook[c];
        if (d != static_cast<int32_t>(c) && hook[d] == static_cast<int32_t>(c) && static_cast<int32_t>(c) < d) {
            hook[c] = c;   // mutual best edge: c stays the root, d records the edge
        }
    }
    __syncthreads();
    for (uint32_t c = threadIdx.x; c < N; c += blockDim.x) {
        if (hook[c] != static_cast<int32_t>(c)) {
            const unsigned long long e = best[c] & ((1ull << 27) - 1);
            const int32_t pos = atomicAdd(n_edges, 1);
            edges[2*pos] = static_cast<int32_t>(e / N);
            edges[2*pos + 1] = static_cast<int32_t>(e % N);
        }
    }
    if (threadIdx.x == 0) {
        steps = 0;
    }
    __syncthreads();
    /* Pointer jumping. The hooks form a forest (unique keys), so at most
     * log2(N) + 1 steps are needed; the bound turns a broken invariant into
     * an error instead of an endless loop. */
    do {
        __syncthreads();
        if (threadIdx.x == 0) {
            changed = 0;
            steps += 1;
        }
        __syncthreads();
        for (uint32_t c = threadIdx.x; c < N; c += blockDim.x) {
            const int32_t h = hook[c];
            const int32_t hh = hook[h];
            if (h != hh) {
                hook[c] = hh;
                changed = 1;
            }
        }
        __syncthreads();
    } while (changed && steps < 64);
    if (threadIdx.x == 0 && changed) {
        *err = 1;
    }
    for (uint32_t i = threadIdx.x; i < N; i += blockDim.x) {
        comp[i] = hook[comp[i]];
        best[i] = ULLONG_MAX;
    }
}

/* Root the tree at node R (one block): BFS gives the parents; rows next to the
 * root are stored in full (parent -1). Writes parent (R), children (CSR),
 * the rows with a parent grouped by depth with their parents, and the header:
 * hdr[0] = encoded nonzeros (sum of the tree weights), hdr[1] = number of levels
 * L, hdr[2 + l] = start of level l + 1 in the level arrays (l = 0..L). */
__global__ void tree_root(const uint32_t * W, const int32_t * edges, const int32_t * n_edges, const char * in_v,
                          const int32_t * row_run, const uint32_t R, int32_t * adj_ptr, int32_t * adj,
                          int32_t * depth, int32_t * parent, int32_t * child_ptr, int32_t * child,
                          int32_t * lv_rows, int32_t * lv_par, long long * hdr, const int32_t * err)
{
    const uint32_t N = R + 1;
    const int32_t E = *n_edges;
    __shared__ int changed;
    __shared__ int level;
    __shared__ int max_depth;
    for (uint32_t i = threadIdx.x; i <= N; i += blockDim.x) {
        adj_ptr[i] = 0;
    }
    for (uint32_t i = threadIdx.x; i < N; i += blockDim.x) {
        depth[i] = -1;
    }
    if (threadIdx.x == 0) {
        hdr[0] = 0;
        max_depth = 0;
    }
    __syncthreads();
    for (int32_t e = threadIdx.x; e < E; e += blockDim.x) {
        atomicAdd(adj_ptr + edges[2*e] + 1, 1);
        atomicAdd(adj_ptr + edges[2*e + 1] + 1, 1);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (uint32_t i = 0; i < N; ++i) {
            adj_ptr[i + 1] += adj_ptr[i];
        }
    }
    __syncthreads();
    /* fill with a cursor per node: reuse depth as the cursor (reset after) */
    for (uint32_t i = threadIdx.x; i < N; i += blockDim.x) {
        depth[i] = adj_ptr[i];
    }
    __syncthreads();
    for (int32_t e = threadIdx.x; e < E; e += blockDim.x) {
        const int32_t u = edges[2*e], v = edges[2*e + 1];
        adj[atomicAdd(depth + u, 1)] = v;
        adj[atomicAdd(depth + v, 1)] = u;
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < N; i += blockDim.x) {
        depth[i] = (i == R) ? 0 : -1;
        if (i < R) {
            parent[i] = -1;
        }
    }
    if (threadIdx.x == 0) {
        level = 0;
    }
    __syncthreads();
    do {
        __syncthreads();
        if (threadIdx.x == 0) {
            changed = 0;
        }
        __syncthreads();
        const int L = level;
        for (uint32_t i = threadIdx.x; i < N; i += blockDim.x) {
            if (depth[i] == L) {
                for (int32_t e = adj_ptr[i]; e < adj_ptr[i + 1]; ++e) {
                    const int32_t j = adj[e];
                    if (depth[j] < 0) {
                        depth[j] = L + 1;          // a tree: j has one neighbor at depth L
                        if (i != R) {
                            parent[j] = i;
                        }
                        changed = 1;
                    }
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            level = L + 1;
        }
        __syncthreads();
    } while (changed && level <= static_cast<int>(N));
    /* Invariants: one edge per active row (a spanning tree of the active rows
     * and the root), every active row reached, BFS finished. hdr[R + 2] = error
     * code (0: none; 1: pointer jumping did not finish; 2: BFS did not finish;
     * 3: wrong number of edges; 4: active row not reached). */
    __shared__ int n_active;
    __shared__ int unreached;
    if (threadIdx.x == 0) {
        n_active = 0;
        unreached = 0;
    }
    __syncthreads();
    for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
        if (in_v[row_run[r]]) {
            atomicAdd(&n_active, 1);
            if (depth[r] < 0) {
                atomicAdd(&unreached, 1);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        long long code = *err;
        if (code == 0 && changed) {
            code = 2;
        }
        if (code == 0 && E != n_active) {
            code = 3;
        }
        if (code == 0 && unreached != 0) {
            code = 4;
        }
        hdr[R + 2] = code;
    }
    __syncthreads();
    if (hdr[R + 2] != 0) {
        return;
    }
    /* encoded nonzeros; depth of a row = BFS depth - 1 (0: full row) */
    for (uint32_t r = threadIdx.x; r < R; r += blockDim.x) {
        if (in_v[row_run[r]] && depth[r] > 0) {
            const uint32_t pnode = (parent[r] < 0) ? R : parent[r];
            atomicAdd(reinterpret_cast<unsigned long long*>(hdr), static_cast<unsigned long long>(W[static_cast<size_t>(r)*N + pnode]));
            atomicMax(&max_depth, depth[r] - 1);
        }
    }
    __syncthreads();
    /* children CSR and the level arrays (counting sort by depth), thread 0 */
    if (threadIdx.x == 0) {
        for (uint32_t r = 0; r <= R; ++r) {
            child_ptr[r] = 0;
        }
        for (uint32_t r = 0; r < R; ++r) {
            if (parent[r] >= 0) {
                child_ptr[parent[r] + 1] += 1;
            }
        }
        for (uint32_t r = 0; r < R; ++r) {
            child_ptr[r + 1] += child_ptr[r];
        }
        const int L = max_depth;
        hdr[1] = L;
        for (int l = 0; l <= L; ++l) {
            hdr[2 + l] = 0;
        }
        for (uint32_t r = 0; r < R; ++r) {
            if (parent[r] >= 0) {
                hdr[2 + depth[r] - 1] += 1;     // effective depth >= 1: counts at index depth
            }
        }
        /* hdr[2 + l] = start of level l + 1 */
        long long acc = 0;
        for (int l = 0; l <= L; ++l) {
            const long long c = (l < L) ? hdr[2 + l + 1] : 0;
            hdr[2 + l] = acc;
            acc += c;
        }
        /* fill children and levels; adj_ptr reused as cursors */
        for (uint32_t r = 0; r < R; ++r) {
            adj_ptr[r] = child_ptr[r];
        }
        for (int l = 0; l <= L; ++l) {
            adj_ptr[R + 1 + l] = 0;
        }
        for (uint32_t r = 0; r < R; ++r) {
            if (parent[r] >= 0) {
                child[adj_ptr[parent[r]]++] = r;
                const int l = depth[r] - 1;             // effective depth, >= 1
                const long long pos = hdr[2 + l - 1] + adj_ptr[R + 1 + l - 1]++;
                lv_rows[pos] = r;
                lv_par[pos] = parent[r];
            }
        }
    }
}

/* Delta mode: pair i = t*n + a of an instance in V changed cluster */
struct StackedMovedOp
{
    const int32_t * labels;
    const int32_t * prev;
    const char * in_v;
    const size_t n;

    __host__ __device__
    bool operator()(const int32_t i) const
    {
        return in_v[static_cast<size_t>(i) / n] && labels[i] != prev[i];
    }
};

/* Sort keys of the 2M entries of V_new - V_old: entry e < M is +1 in the new
 * row of pair moved[e] (key: the row), entry M + e is -1 in its old row (key:
 * R + row), so that the sorted list is the +1 entries by row, then the -1
 * entries by row */
__global__ void stacked_delta_keys(const int32_t * moved, const int32_t * labels, const int32_t * prev,
                                   const int32_t * row, const uint32_t * koff, const size_t n, const uint32_t R,
                                   int32_t * keys, const int32_t M)
{
    const int32_t e = threadIdx.x + blockIdx.x*blockDim.x;
    if (e < M) {
        const int32_t i = moved[e];
        const uint32_t t = static_cast<size_t>(i) / n;
        keys[e] = row[koff[t] + labels[i]];
        keys[M + e] = static_cast<int32_t>(R) + row[koff[t] + prev[i]];
    }
}

/* Row and column (point) of each sorted entry */
__global__ void stacked_delta_entries(const int32_t * sorted_keys, const int32_t * sorted_ids, const int32_t * moved,
                                      const size_t n, const uint32_t R, const int32_t M, int32_t * rows,
                                      int32_t * cols)
{
    const int32_t x = threadIdx.x + blockIdx.x*blockDim.x;
    if (x < 2*M) {
        const int32_t key = sorted_keys[x];
        const int32_t e = sorted_ids[x];
        rows[x] = (key >= static_cast<int32_t>(R)) ? key - static_cast<int32_t>(R) : key;
        cols[x] = static_cast<int32_t>(static_cast<size_t>(moved[(e < M) ? e : e - M]) % n);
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

__global__ void iota_nodes(int32_t * x, const uint32_t count)
{
    const uint32_t i = threadIdx.x + blockIdx.x*blockDim.x;
    if (i < count) {
        x[i] = static_cast<int32_t>(i);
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
    /* 128 more rows: the FlashKKM delta pass writes whole blocks of points */
    CHECK_CUDA_ERROR(cudaMalloc(&d_F, sizeof(float)*(n + 128)*R));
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
    /* Delta mode buffers (all allocated here) */
    const bool delta = o.delta && o.delta_threshold != 0.0f && affinity.delta_capacity(n, s) > 0;
    const size_t delta_cap = delta ? std::min(affinity.delta_capacity(n, s), sn / 2) : 0;
    int32_t * d_prev = nullptr;          // s x n: the labels that F holds
    int32_t * d_moved = nullptr;         // s n
    int32_t * d_num = nullptr;           // 1
    int32_t * d_dids = nullptr;          // s n: 0, 1, ...
    int32_t * d_dids_sorted = nullptr;   // s n
    int32_t * d_drows = nullptr;         // s n
    int32_t * d_dcols = nullptr;         // s n
    int32_t * d_drowptr = nullptr;       // 2 (R + 1)
    if (delta) {
        CHECK_CUDA_ERROR(cudaMalloc(&d_prev, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_moved, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_num, sizeof(int32_t)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_dids, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_dids_sorted, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_drows, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_dcols, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_drowptr, sizeof(int32_t)*2*(R + 1)));
        iota_nodes<<<static_cast<unsigned>((sn + 255)/256), 256>>>(d_dids, static_cast<uint32_t>(sn));
    }
    CHECK_CUDA_ERROR(cudaMemcpy(d_row, L.row.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_koff, L.koff.data(), sizeof(uint32_t)*s, cudaMemcpyHostToDevice));
    CHECK_CUDA_ERROR(cudaMemcpy(d_ks, L.ks.data(), sizeof(uint32_t)*s, cudaMemcpyHostToDevice));

    /* Tree encoding buffers (all allocated here) */
    const bool tree = o.tree && s > 1 && affinity.linear_in_v() &&
                      static_cast<uint64_t>(R)*R <= (uint64_t(1) << 26);
    int32_t * d_PO = nullptr;            // R x R overlap counts (virtual indices)
    uint32_t * d_W = nullptr;            // (R + 1)^2 tree graph weights
    int32_t * d_comp = nullptr;          // R + 1: component of each node (Borůvka)
    int32_t * d_hook = nullptr;          // R + 1
    unsigned long long * d_tbest = nullptr;  // R + 1: best edge key per component
    int32_t * d_edges = nullptr;         // 2 R: tree edges; then n_edges (1)
    int32_t * d_adj = nullptr;           // adjacency: ptr (R + 2 + levels), list (2 R), depth (R + 1)
    long long * d_hdr = nullptr;         // header: nonzeros, levels, level starts (R + 3)
    long long * h_hdr = nullptr;         // pinned host copy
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
                                        // level rows (R), level parents (R), row_virt (R)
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
        CHECK_CUDA_ERROR(cudaMalloc(&d_W, sizeof(uint32_t)*(R + 1)*(R + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_comp, sizeof(int32_t)*(R + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_hook, sizeof(int32_t)*(R + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tbest, sizeof(unsigned long long)*(R + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_edges, sizeof(int32_t)*(2*R + 2)));   // edges, count, error flag
        CHECK_CUDA_ERROR(cudaMalloc(&d_adj, sizeof(int32_t)*(2*R + 3 + 2*R + R + 1 + R + 2)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_hdr, sizeof(long long)*(R + 3)));
        CHECK_CUDA_ERROR(cudaMallocHost(&h_hdr, sizeof(long long)*(R + 3)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tcount, sizeof(int32_t)*(sn + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_toff, sizeof(int32_t)*(sn + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tkeys, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tkeys_sorted, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tpay, sizeof(int64_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tpay_sorted, sizeof(int64_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tcols, sizeof(int32_t)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tvals, sizeof(float)*sn));
        CHECK_CUDA_ERROR(cudaMalloc(&d_trowptr, sizeof(int32_t)*(R + 1)));
        CHECK_CUDA_ERROR(cudaMalloc(&d_tree, sizeof(int32_t)*(8*R + 1)));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tree + 3*R + 1, h_row_run.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tree + 4*R + 1, h_row_clus.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
        CHECK_CUDA_ERROR(cudaMemcpy(d_tree + 7*R + 1, h_row_virt.data(), sizeof(int32_t)*R, cudaMemcpyHostToDevice));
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
    size_t b5 = 0, b6 = 0;
    thrust::counting_iterator<int32_t> first32(0);
    if (delta) {
        CHECK_CUDA_ERROR(cub::DeviceSelect::If(nullptr, b5, first32, d_moved, d_num, static_cast<int>(sn),
                                               StackedMovedOp{d_labels, d_prev, d_in_v, n}));
        CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(nullptr, b6, d_keys, d_keys_sorted, d_dids, d_dids_sorted,
                                                         static_cast<int>(sn), 0, bits_for(2*R)));
    }
    const size_t temp_bytes = std::max(std::max(std::max(b1, b2), std::max(b3, b4)), std::max(b5, b6));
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
     * spanning tree is built on the GPU; the host reads only the encoded
     * nonzeros and the level offsets. */
    const bool tree_log = getenv("POPCORN_STACKED_LOG") != nullptr;
    std::vector<int32_t> h_level_start;
    int64_t enc_nnz_last = 0;
    auto tree_encode = [&](const int32_t nnz, cusparseSpMatDescr_t& Venc) -> bool {
        const unsigned blocks_n = static_cast<unsigned>((n + threads - 1) / threads);
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_PO, 0, sizeof(int32_t)*R*R));
        pair_overlaps<<<blocks_n, threads>>>(d_labels, d_in_v, d_koff, s, n, R, d_PO);
        /* Minimum spanning tree on the GPU (Borůvka on the dense graph of the rows
         * plus a root), then rooted at the root by a BFS */
        const uint32_t N = R + 1;
        tree_weights<<<static_cast<unsigned>((static_cast<size_t>(N)*N + threads - 1)/threads), threads>>>(
            d_PO, d_rowptr, d_tree + 3*R + 1, d_tree + 7*R + 1, d_in_v, R, d_W);
        iota_nodes<<<(N + threads - 1)/threads, threads>>>(d_comp, N);
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_tbest, 0xff, sizeof(unsigned long long)*N));
        CHECK_CUDA_ERROR(cudaMemsetAsync(d_edges + 2*R, 0, 2*sizeof(int32_t)));
        int rounds = 1;
        while ((1u << rounds) < N) {
            ++rounds;
        }
        for (int round = 0; round <= rounds; ++round) {
            boruvka_min_edges<<<N, 256>>>(d_W, d_comp, N, d_tbest);
            boruvka_merge<<<1, 1024>>>(d_comp, d_hook, d_tbest, N, d_edges, d_edges + 2*R, d_edges + 2*R + 1);
        }
        int32_t * d_parent = d_tree;
        int32_t * d_child_ptr = d_tree + R;
        int32_t * d_child = d_tree + 2*R + 1;
        int32_t * d_adj_ptr = d_adj;                        // R + 2 + levels
        int32_t * d_adj_list = d_adj + 2*R + 3;             // 2 R
        int32_t * d_depth = d_adj + 4*R + 3;                // R + 1
        tree_root<<<1, 1024>>>(d_W, d_edges, d_edges + 2*R, d_in_v, d_tree + 3*R + 1, R, d_adj_ptr, d_adj_list,
                               d_depth, d_parent, d_child_ptr, d_child, d_tree + 5*R + 1, d_tree + 6*R + 1, d_hdr,
                               d_edges + 2*R + 1);
        CHECK_CUDA_ERROR(cudaMemcpy(h_hdr, d_hdr, sizeof(long long)*(R + 3), cudaMemcpyDeviceToHost));
        if (h_hdr[R + 2] != 0) {
            char msg[160];
            snprintf(msg, sizeof(msg), "tree encoding: spanning tree check failed (code %lld)", h_hdr[R + 2]);
            throw std::runtime_error(msg);
        }
        const int64_t enc_nnz = h_hdr[0];
        const int levels = static_cast<int>(h_hdr[1]);
        enc_nnz_last = enc_nnz;
        if (enc_nnz >= 0.9*static_cast<double>(nnz)) {
            return false;
        }
        /* level l (1..levels) is [h_level_start[l], h_level_start[l + 1]) */
        h_level_start.assign(levels + 2, 0);
        for (int l = 1; l <= levels; ++l) {
            h_level_start[l] = static_cast<int32_t>(h_hdr[2 + l - 1]);
        }
        h_level_start[levels + 1] = static_cast<int32_t>(h_hdr[2 + levels]);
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
    bool have_F = false;           // delta mode: F and d_prev are valid for the instances in V
    int32_t last_moved = 0;
    bool last_delta = false;
    /* Delta mode: F += A (V_new - V_old)^T if few pairs moved. Returns false if a full product is needed. */
    auto delta_product = [&]() -> bool {
        size_t b = temp_bytes;
        CHECK_CUDA_ERROR(cub::DeviceSelect::If(d_temp, b, first32, d_moved, d_num, static_cast<int>(sn),
                                               StackedMovedOp{d_labels, d_prev, d_in_v, n}));
        int32_t M = 0;
        CHECK_CUDA_ERROR(cudaMemcpy(&M, d_num, sizeof(int32_t), cudaMemcpyDeviceToHost));
        last_moved = M;
        uint32_t active = 0;
        for (uint32_t t = 0; t < s; ++t) {
            active += in_v[t] ? 1 : 0;
        }
        if (static_cast<size_t>(M) > std::min(affinity.delta_max_entries(n, active, o.delta_threshold), delta_cap)) {
            return false;
        }
        if (M > 0) {
            const unsigned blocks_m = static_cast<unsigned>((2*static_cast<size_t>(M) + threads - 1) / threads);
            stacked_delta_keys<<<blocks_m, threads>>>(d_moved, d_labels, d_prev, d_row, d_koff, n, R, d_keys, M);
            b = temp_bytes;
            CHECK_CUDA_ERROR(cub::DeviceRadixSort::SortPairs(d_temp, b, d_keys, d_keys_sorted, d_dids, d_dids_sorted,
                                                             2*M, 0, bits_for(2*R)));
            stacked_delta_entries<<<blocks_m, threads>>>(d_keys_sorted, d_dids_sorted, d_moved, n, R, M, d_drows,
                                                         d_dcols);
            row_pointers<<<(R + 1 + threads - 1)/threads, threads>>>(d_drows, M, d_drowptr, R);
            row_pointers<<<(R + 1 + threads - 1)/threads, threads>>>(d_drows + M, M, d_drowptr + R + 1, R);
            StackedDelta D;
            D.M = M;
            D.max_entries = delta_cap;
            D.d_rows = d_drows;
            D.d_cols = d_dcols;
            D.d_rowptr_plus = d_drowptr;
            D.d_rowptr_minus = d_drowptr + R + 1;
            D.d_ones = d_ones;
            D.R = R;
            D.n = n;
            affinity.sums_stacked_delta(D, d_F);
        }
        return true;
    };

    auto product_and_stats = [&](const bool allow_tree, const bool allow_delta = false) {
        CHECK_CUDA_ERROR(cudaMemcpy(d_in_v, in_v.data(), s, cudaMemcpyHostToDevice));
        last_delta = delta && allow_delta && have_F && delta_product();
        if (last_delta) {
            CHECK_CUDA_ERROR(cudaMemcpyAsync(d_prev, d_labels, sizeof(int32_t)*sn, cudaMemcpyDeviceToDevice));
            CHECK_CUDA_ERROR(cudaMemsetAsync(d_w, 0, sizeof(double)*R));
            CHECK_CUDA_ERROR(cudaMemsetAsync(d_G, 0, sizeof(double)*R));
            stacked_stats<<<blocks_sn, threads>>>(d_F, R, d_labels, d_in_v, d_row, d_koff, s, n, d_deg, d_w, d_G);
            return;
        }
        if (delta) {
            CHECK_CUDA_ERROR(cudaMemcpyAsync(d_prev, d_labels, sizeof(int32_t)*sn, cudaMemcpyDeviceToDevice));
            have_F = allow_delta;   // the seed pass and the final ncut pass do not start delta updates
        }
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
    auto iter_start = std::chrono::steady_clock::now();
    for (uint64_t iter = 1; iter <= o.max_iter; ++iter) {
        product_and_stats(true, true);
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
        if (o.iter_seconds != nullptr) {
            CHECK_CUDA_ERROR(cudaDeviceSynchronize());
            const auto now = std::chrono::steady_clock::now();
            o.iter_seconds->push_back(std::chrono::duration<double>(now - iter_start).count());
            if (o.iter_moved != nullptr) {
                o.iter_moved->push_back(static_cast<uint32_t>(last_delta || have_F ? last_moved : 0));
            }
            if (o.iter_delta != nullptr) {
                o.iter_delta->push_back(last_delta ? 1 : 0);
            }
            iter_start = now;
        }
        if (!any) {
            break;
        }
        if (!delta) {
            /* Renumbering changes the rows of V of all points; delta mode keeps the first numbering */
            match_clusters();
        }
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
    CHECK_CUDA_ERROR(cudaFree(d_prev));
    CHECK_CUDA_ERROR(cudaFree(d_moved));
    CHECK_CUDA_ERROR(cudaFree(d_num));
    CHECK_CUDA_ERROR(cudaFree(d_dids));
    CHECK_CUDA_ERROR(cudaFree(d_dids_sorted));
    CHECK_CUDA_ERROR(cudaFree(d_drows));
    CHECK_CUDA_ERROR(cudaFree(d_dcols));
    CHECK_CUDA_ERROR(cudaFree(d_drowptr));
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
    CHECK_CUDA_ERROR(cudaFree(d_W));
    CHECK_CUDA_ERROR(cudaFree(d_comp));
    CHECK_CUDA_ERROR(cudaFree(d_hook));
    CHECK_CUDA_ERROR(cudaFree(d_tbest));
    CHECK_CUDA_ERROR(cudaFree(d_edges));
    CHECK_CUDA_ERROR(cudaFree(d_adj));
    CHECK_CUDA_ERROR(cudaFree(d_hdr));
    CHECK_CUDA_ERROR(cudaFreeHost(h_hdr));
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
