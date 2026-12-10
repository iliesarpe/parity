// PARITY: the exact greedy allocation of lemma:greedy (Lemma 4.4) / Alg. 1, ported from
// python/parity.py (parity / optimize / optimize_directed).
//
// The objective (eq:escapePhi) is Phi_alpha(x) = sum_{i in R} alpha_i beta_i(x), with the
// one-step escape probability beta_i(x) = 1 - stay_i(x) and, for an admissible walk
// (Def 4.2, prop:specialCases),
//
//     stay_i(x) = deg_R(i) / (deg_G(i) + x_i)              (simple walk)
//     stay_i(x) = gamma * deg_R(i)/(deg_G(i)+x_i) + (1-gamma) * persRmass   (PageRank walk)
//
// where deg_R(i) counts i's neighbours inside the red core and deg_G(i) is its degree in
// the whole graph at x=0. Maximising Phi_alpha therefore means minimising sum_i alpha_i
// stay_i, whose marginal gain from one more edge at i is separable and decreasing:
//
//     g_i(x_i) = alpha_i deg_R(i) [ 1/(deg_G(i)+x_i) - 1/(deg_G(i)+x_i+1) ]        (*)
//
// so allocating each of the b edges to the currently largest g_i is exact. The gain for the
// PageRank walk is the same expression scaled by gamma, which leaves the ordering -- hence
// the selected solution -- unchanged; only the diagnostics differ (prop:specialCases, and
// the note at python/parity.py). We therefore select once, with (*), for both
// walk models, and let diagnostics.hpp apply the affine correction.
//
// Ties: the Python implementation pushes (-gain, (node, gain)) onto heapq, so equal gains
// are broken by the smaller node id. The comparator below reproduces that exactly, which is
// what lets tools/validate_vs_python.py demand an identical insertion sequence rather than
// merely an equal objective value.
#pragma once

#include <cmath>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph.hpp"

namespace parity {

enum class ImpDist { Uniform, Stationary, Degree, Triangle };
enum class WalkKind { SW, PPR };

// Which red nodes alpha and the diagnostics live on. This mirrors the three branches of
// parity() rather than inventing a policy of its own:
//   Filtered        red nodes with spare blue capacity that are non-isolated inside the
//                   red-induced subgraph (parity()'s G_R after the zero-degree removal at
//                   python/parity.py), used for every non-stationary impDist;
//   LargestComponent  the above, restricted to the largest CC (undirected) or SCC
//                   (directed) -- required only to make the stationary distribution
//                   well-defined (:189-197, :210-214);
//   AllRed          every red node, no capacity or isolation filter, which is what the
//                   directed PageRank branch uses so that the personalization vector's
//                   domain matches the scoring side (evaluation.exact_scores).
enum class CoreMode { Filtered, LargestComponent, AllRed };

inline CoreMode default_core_mode(bool directed, WalkKind walk, ImpDist imp) {
    if (directed && walk == WalkKind::PPR) return CoreMode::AllRed;
    if (imp == ImpDist::Stationary) return CoreMode::LargestComponent;
    return CoreMode::Filtered;
}

struct WalkSpec {
    WalkKind kind = WalkKind::SW;
    double damping = 0.85;      // gamma
    int person = 3;             // personalization scheme, PPR only (see make_personalization)
    std::vector<double> a;      // personalization vector over all of V, PPR only
    double persRmass = 0.0;     // sum of a over R; < 1 in general (some mass sits on B)
    bool ppr() const { return kind == WalkKind::PPR; }
    double gamma() const { return kind == WalkKind::PPR ? damping : 1.0; }
    double teleport_stay() const { return kind == WalkKind::PPR ? (1.0 - damping) * persRmass : 0.0; }
};

// personalization_vector() of python/parity.py. `a` is defined over the whole
// V = R u B (red nodes do have teleport mass into B), so it must be built from full-graph
// quantities. Schemes 1/2 need the SCC decomposition of the *whole* graph; scheme 3
// (degree-proportional) is the one python/run_experiments.py uses for the directed runs precisely because it
// stays well defined when the red subgraph is disconnected.
inline void make_personalization(const Instance& inst, WalkSpec& w) {
    if (!w.ppr()) return;
    const Graph& G = inst.G;
    const Node n = G.n;
    w.a.assign(n, 0.0);
    auto degrees_in_out = [&]() {
        std::vector<Idx> d(n, 0);
        for (Node u = 0; u < n; ++u) d[u] += G.outdeg(u);
        if (G.directed) {
            for (Node u = 0; u < n; ++u)
                for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) d[*p] += 1;
        } else {
            // CSR already holds both orientations, so outdeg == degree; Python's
            // out_degree+in_degree on an undirected graph likewise double counts.
            for (Node u = 0; u < n; ++u) d[u] += G.outdeg(u);
        }
        return d;
    };
    if (w.person == 0) {
        for (Node v = 0; v < n; ++v) w.a[v] = 1.0 / static_cast<double>(n);
    } else if (w.person == 3) {
        std::vector<Idx> d = degrees_in_out();
        Idx two_m = 0;
        for (Node v = 0; v < n; ++v) two_m += d[v];
        if (two_m == 0) throw std::runtime_error("empty graph: no personalization");
        for (Node v = 0; v < n; ++v) w.a[v] = static_cast<double>(d[v]) / static_cast<double>(two_m);
    } else if (w.person == 1 || w.person == 2) {
        std::vector<Node> all(n);
        for (Node v = 0; v < n; ++v) all[v] = v;
        std::vector<int32_t> pos(n);
        for (Node v = 0; v < n; ++v) pos[v] = v;
        std::vector<int> comp;
        int nc = G.directed ? scc_directed(G, all, pos, comp) : components_undirected(G, all, pos, comp);
        std::vector<Idx> size(nc, 0);
        for (Node v = 0; v < n; ++v) size[comp[v]] += 1;
        double sigma = 0.0;
        for (int c = 0; c < nc; ++c) sigma += static_cast<double>(size[c]) * static_cast<double>(size[c]);
        if (w.person == 1) {
            for (Node v = 0; v < n; ++v) w.a[v] = static_cast<double>(size[comp[v]]) / sigma;
        } else {
            std::vector<Idx> d = degrees_in_out();
            Idx two_m = 0;
            for (Node v = 0; v < n; ++v) two_m += d[v];
            for (Node v = 0; v < n; ++v)
                w.a[v] = 0.5 * static_cast<double>(d[v]) / static_cast<double>(two_m) +
                         0.5 * static_cast<double>(size[comp[v]]) / sigma;
        }
    } else {
        throw std::runtime_error("unknown personalization scheme " + std::to_string(w.person));
    }
    w.persRmass = 0.0;
    for (Node r : inst.R) w.persRmass += w.a[r];
}

// The red core: the node set PARITY allocates over, with every per-node quantity the gain
// (*) and the diagnostics need. All arrays are aligned with `nodes` (ascending).
struct RedCore {
    CoreMode mode = CoreMode::Filtered;
    std::vector<Node> nodes;
    std::vector<int32_t> slot;   // node id -> index into `nodes`, -1 outside the core
    std::vector<Idx> deg_core;   // degree inside the induced core subgraph (out-degree if directed)
    std::vector<Idx> deg_G;      // degree in the whole graph at x=0 (out-degree if directed)
    std::vector<Idx> cap;        // c_i = |B \ N_out(i)|, the per-node insertion capacity
    std::vector<double> alpha;   // objective weights, summing to 1 over `nodes`
    Idx capacity_total = 0;
    int n_components = 0;        // components of the filtered red subgraph, before restriction
    Idx dropped_isolated = 0;    // red nodes with capacity but no red neighbour
    Idx dropped_saturated = 0;   // red nodes already joined to every blue node

    size_t size() const { return nodes.size(); }
};

// Number of blue nodes i is *not* yet joined to: the per-node cap c_i of the feasible set
// {0 <= x <= c, ||x||_1 <= b}.
inline Idx blue_capacity(const Instance& inst, Node i) {
    Idx blue_nbrs = 0;
    for (const Node* p = inst.G.nbr_begin(i); p != inst.G.nbr_end(i); ++p)
        if (!inst.is_red[*p]) ++blue_nbrs;
    return inst.n_blue() - blue_nbrs;
}

// Power iteration for the stationary distribution of the walk restricted to the core.
// Mirrors stationary_impDist_directed: for the PageRank walk the restricted matrix is
// substochastic with the *same* row sum on every row (the outer-product structure of
// eq:PRmat), so dividing by that constant -- equivalently using persR/persRmass with the
// rescaled damping below -- gives a genuinely row-stochastic chain to iterate on.
inline std::vector<double> stationary_core(const Graph& G, const RedCore& core, const WalkSpec& w,
                                           int max_iters, double tol) {
    const size_t m = core.size();
    std::vector<double> pi(m, 1.0 / static_cast<double>(m)), next(m, 0.0);
    // Row-normalised core adjacency, plus (for PPR) the rank-one teleport term.
    std::vector<double> persR(m, 0.0);
    double persRmass = 0.0, eff_damping = 1.0;
    if (w.ppr()) {
        for (size_t k = 0; k < m; ++k) persR[k] = w.a[core.nodes[k]];
        for (double v : persR) persRmass += v;
        if (persRmass <= 0.0) throw std::runtime_error("personalization has no mass on the core");
        for (double& v : persR) v /= persRmass;
        eff_damping = w.damping / (w.damping + (1.0 - w.damping) * persRmass);
    }
    for (int it = 0; it < max_iters; ++it) {
        std::fill(next.begin(), next.end(), 0.0);
        double teleport = 0.0;
        for (size_t k = 0; k < m; ++k) {
            Node u = core.nodes[k];
            Idx d = core.deg_core[k];
            if (d > 0) {
                double share = eff_damping * pi[k] / static_cast<double>(d);
                for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                    int32_t q = core.slot[*p];
                    if (q >= 0) next[static_cast<size_t>(q)] += share;
                }
            }
            teleport += (1.0 - eff_damping) * pi[k];
        }
        if (w.ppr())
            for (size_t k = 0; k < m; ++k) next[k] += teleport * persR[k];
        double mass = 0.0;
        for (double v : next) mass += v;
        if (mass > 0.0)
            for (double& v : next) v /= mass;
        double diff = 0.0;
        for (size_t k = 0; k < m; ++k) diff += std::fabs(next[k] - pi[k]);
        pi.swap(next);
        if (diff < tol) break;
    }
    return pi;
}

// Triangle counts inside the core (undirected view), for impDist='triangle'.
inline std::vector<double> triangle_core(const Graph& G, const RedCore& core) {
    const size_t m = core.size();
    std::vector<std::vector<Node>> nb(m);
    for (size_t k = 0; k < m; ++k) {
        Node u = core.nodes[k];
        for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
            int32_t q = core.slot[*p];
            if (q >= 0) nb[k].push_back(static_cast<Node>(q));
        }
        // Undirected view: an arc seen from either endpoint counts.
        std::sort(nb[k].begin(), nb[k].end());
        nb[k].erase(std::unique(nb[k].begin(), nb[k].end()), nb[k].end());
    }
    if (G.directed) {  // symmetrise
        std::vector<std::vector<Node>> sym = nb;
        for (size_t k = 0; k < m; ++k)
            for (Node q : nb[k]) sym[static_cast<size_t>(q)].push_back(static_cast<Node>(k));
        for (size_t k = 0; k < m; ++k) {
            std::sort(sym[k].begin(), sym[k].end());
            sym[k].erase(std::unique(sym[k].begin(), sym[k].end()), sym[k].end());
        }
        nb.swap(sym);
    }
    std::vector<double> tri(m, 0.0);
    for (size_t k = 0; k < m; ++k)
        for (Node q : nb[k]) {
            if (static_cast<size_t>(q) <= k) continue;
            // |N(k) n N(q)| over sorted lists
            const auto& A = nb[k];
            const auto& C = nb[static_cast<size_t>(q)];
            size_t i = 0, j = 0;
            while (i < A.size() && j < C.size()) {
                if (A[i] == C[j]) {
                    tri[k] += 1;
                    tri[static_cast<size_t>(q)] += 1;
                    tri[static_cast<size_t>(A[i])] += 1;
                    ++i;
                    ++j;
                } else if (A[i] < C[j]) ++i;
                else ++j;
            }
        }
    for (double& v : tri) v /= 3.0;  // each triangle counted three times per endpoint pass
    return tri;
}

inline RedCore build_core(const Instance& inst, WalkSpec& w, ImpDist imp, CoreMode mode,
                          int pm_iters = 1000, double pm_tol = 1e-14) {
    const Graph& G = inst.G;
    RedCore core;
    core.mode = mode;

    // Step 0: a red node with no outgoing edge is outside the walk models of Def 4.2 -- row i
    // of \PMatSW would be all zero, so P is not row-stochastic and \PMatPR of eq:PRmat is
    // undefined on it. The Python pipeline never yields one (the loader's _build_graph
    // removes sinks, repeatedly, and keeps the largest component), so refuse rather than invent
    // a convention for it. A red node that *has* out-edges but cannot reach B is a different
    // and perfectly valid case: it is reported as unreachable, with an infinite hitting time.
    for (Node i : inst.R)
        if (G.outdeg(i) == 0)
            throw std::runtime_error(
                std::string("red node ") + std::to_string(i) +
                (G.directed ? " has no outgoing edge (sink)" : " is isolated") +
                "; the walk models of Def 4.2 need a row-stochastic P. the loader of python/datasets.py strips these "
                "-- remove it from the instance.");

    // Step 1: capacities, and the candidate red set r_ids (capacity > 0). A red node joined
    // to every blue node can take no further edge, so it is dropped from the allocation.
    std::vector<Idx> cap_all(G.n, 0);
    std::vector<Node> cand;
    for (Node i : inst.R) {
        cap_all[i] = blue_capacity(inst, i);
        if (cap_all[i] > 0) cand.push_back(i);
        else core.dropped_saturated++;
    }
    std::vector<Node> selected;
    if (mode == CoreMode::AllRed) {
        selected = inst.R;
    } else {
        // Step 2: drop nodes isolated inside the subgraph induced by `cand` (in+out degree
        // zero, as parity()'s DiGraph.degree() counts both directions).
        std::vector<int32_t> pos(G.n, -1);
        for (size_t k = 0; k < cand.size(); ++k) pos[cand[k]] = static_cast<int32_t>(k);
        std::vector<Idx> deg_in_cand(cand.size(), 0);
        for (size_t k = 0; k < cand.size(); ++k) {
            Node u = cand[k];
            for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                int32_t q = pos[*p];
                if (q < 0) continue;
                deg_in_cand[k] += 1;                              // out-arc inside the set
                if (G.directed) deg_in_cand[static_cast<size_t>(q)] += 1;  // and its in-arc
            }
        }
        std::vector<Node> kept;
        for (size_t k = 0; k < cand.size(); ++k) {
            if (deg_in_cand[k] > 0) kept.push_back(cand[k]);
            else core.dropped_isolated++;
        }
        // Step 3: components of the kept red subgraph; restrict to the largest one only
        // when the stationary distribution needs an irreducible chain.
        std::vector<int32_t> kpos(G.n, -1);
        for (size_t k = 0; k < kept.size(); ++k) kpos[kept[k]] = static_cast<int32_t>(k);
        std::vector<int> comp;
        int nc = kept.empty() ? 0
                              : (G.directed ? scc_directed(G, kept, kpos, comp)
                                            : components_undirected(G, kept, kpos, comp));
        core.n_components = nc;
        if (mode == CoreMode::LargestComponent && nc > 1) {
            std::vector<Idx> size(nc, 0);
            for (size_t k = 0; k < kept.size(); ++k) size[comp[k]] += 1;
            int best = 0;
            for (int c = 1; c < nc; ++c)
                if (size[c] > size[best]) best = c;
            for (size_t k = 0; k < kept.size(); ++k)
                if (comp[k] == best) selected.push_back(kept[k]);
        } else {
            selected = kept;
        }
    }
    if (selected.empty()) throw std::runtime_error("empty red core: nothing to optimise");

    core.nodes = selected;
    core.slot.assign(G.n, -1);
    for (size_t k = 0; k < core.nodes.size(); ++k) core.slot[core.nodes[k]] = static_cast<int32_t>(k);

    const size_t m = core.size();
    core.deg_core.assign(m, 0);
    core.deg_G.assign(m, 0);
    core.cap.assign(m, 0);
    for (size_t k = 0; k < m; ++k) {
        Node u = core.nodes[k];
        core.deg_G[k] = G.outdeg(u);  // undirected CSR stores both orientations, so this is deg
        core.cap[k] = cap_all[u];
        core.capacity_total += cap_all[u];
        for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p)
            if (core.slot[*p] >= 0) core.deg_core[k] += 1;  // out-degree inside the core
    }

    // Step 4: the objective weighting alpha (probl:ournewProbl). This is *not* tied to the
    // walk model: any distribution over the core is admissible, the stationary one is only
    // one choice (see resolve_impDist).
    core.alpha.assign(m, 0.0);
    switch (imp) {
        case ImpDist::Uniform:
            for (size_t k = 0; k < m; ++k) core.alpha[k] = 1.0 / static_cast<double>(m);
            break;
        case ImpDist::Degree: {
            Idx tot = 0;
            for (size_t k = 0; k < m; ++k) tot += core.deg_core[k];
            if (tot == 0) throw std::runtime_error("degree impDist: core has no internal edges");
            for (size_t k = 0; k < m; ++k)
                core.alpha[k] = static_cast<double>(core.deg_core[k]) / static_cast<double>(tot);
            break;
        }
        case ImpDist::Stationary:
            if (!G.directed && !w.ppr()) {
                // Reversible chain: the stationary distribution is degree-proportional
                // inside the core (stationary_impDist_undirected).
                Idx tot = 0;
                for (size_t k = 0; k < m; ++k) tot += core.deg_core[k];
                if (tot == 0) throw std::runtime_error("stationary impDist: core has no internal edges");
                for (size_t k = 0; k < m; ++k)
                    core.alpha[k] = static_cast<double>(core.deg_core[k]) / static_cast<double>(tot);
            } else {
                core.alpha = stationary_core(G, core, w, pm_iters, pm_tol);
            }
            break;
        case ImpDist::Triangle: {
            std::vector<double> tri = triangle_core(G, core);
            double tot = 0.0;
            for (double v : tri) tot += v;
            if (tot <= 0.0) {  // triangle_impDist falls back to uniform on a triangle-free core
                for (size_t k = 0; k < m; ++k) core.alpha[k] = 1.0 / static_cast<double>(m);
            } else {
                for (size_t k = 0; k < m; ++k) core.alpha[k] = tri[k] / tot;
            }
            break;
        }
    }
    return core;
}

// The marginal gain (*) of the (x_i+1)-st edge at core slot k. The arithmetic is written in
// the same order as python/parity.py's (M/(d+x) - M/(d+x+1), with M = alpha_i deg_R(i))
// so that equal gains compare equal bit for bit and the insertion sequence matches Python's.
inline double marginal_gain(const RedCore& core, size_t k, Idx x) {
    const double M = core.alpha[k] * static_cast<double>(core.deg_core[k]);
    const double d = static_cast<double>(core.deg_G[k]) + static_cast<double>(x);
    if (d > 0.0) return M / d - M / (d + 1.0);
    // Degenerate case: a red node with no outgoing edge at all. Its stay probability is 1
    // (diagnostics::stay_prob), and the first inserted edge is then its only out-edge, so it
    // escapes with certainty -- a gain of alpha_i, the largest available. Returning 0 here
    // instead (as the closed form above does, since deg_R(i) = 0) would make the greedy skip
    // the single most valuable node and lose optimality for Phi_alpha. build_core refuses such
    // instances outright, so this branch is defensive.
    return core.alpha[k] * (1.0 - static_cast<double>(core.deg_core[k]) / (d + 1.0));
}

struct ParityResult {
    std::vector<std::pair<Node, Node>> edges;  // insertion order, as PARITY emits it
    std::vector<Idx> x;                        // aligned with core.nodes
    Idx inserted = 0;
    bool budget_exhausted_capacity = false;    // stopped early: no candidate edge left
    double seconds = 0.0;
};

// Greedy allocation over the separable objective. O(m + n_R + b log n_R) as claimed in the
// paper: one heap entry per core node, one pop/push per inserted edge.
inline ParityResult run_parity(const Instance& inst, const RedCore& core, Idx budget) {
    struct Entry {
        double gain;
        int32_t slot;
    };
    // heapq order on (-gain, node): larger gain first, smaller node id on ties.
    auto worse = [&core](const Entry& a, const Entry& b) {
        if (a.gain != b.gain) return a.gain < b.gain;
        return core.nodes[static_cast<size_t>(a.slot)] > core.nodes[static_cast<size_t>(b.slot)];
    };
    std::priority_queue<Entry, std::vector<Entry>, decltype(worse)> pq(worse);

    ParityResult res;
    res.x.assign(core.size(), 0);
    // Per-node cursor into B: the next blue node i is not already joined to. Which blue
    // endpoint is chosen does not affect the objective (obs:blue-does-not-matter); scanning
    // B in ascending order reproduces r_bngbs[r][0] of the Python implementation.
    std::vector<size_t> cursor(core.size(), 0);
    for (size_t k = 0; k < core.size(); ++k)
        if (core.cap[k] > 0) pq.push(Entry{marginal_gain(core, k, 0), static_cast<int32_t>(k)});

    for (Idx t = 0; t < budget; ++t) {
        if (pq.empty()) {
            res.budget_exhausted_capacity = true;
            break;
        }
        Entry e = pq.top();
        pq.pop();
        size_t k = static_cast<size_t>(e.slot);
        Node i = core.nodes[k];
        while (cursor[k] < inst.B.size() && inst.G.has_arc(i, inst.B[cursor[k]])) ++cursor[k];
        if (cursor[k] >= inst.B.size()) continue;  // capacity exhausted for this node
        res.edges.emplace_back(i, inst.B[cursor[k]]);
        ++cursor[k];
        res.x[k] += 1;
        res.inserted += 1;
        if (res.x[k] < core.cap[k])
            pq.push(Entry{marginal_gain(core, k, res.x[k]), static_cast<int32_t>(k)});
    }
    return res;
}

// x as a per-node vector over V, which is all any evaluation needs (see graph.hpp header).
inline std::vector<Idx> x_by_node(const Graph& G, const RedCore& core, const std::vector<Idx>& x) {
    std::vector<Idx> xv(G.n, 0);
    for (size_t k = 0; k < core.size(); ++k) xv[core.nodes[k]] = x[k];
    return xv;
}

}  // namespace parity
