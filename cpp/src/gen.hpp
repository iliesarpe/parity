// Synthetic instance families that stress the three conditions under which
// prop:generalApprox gives a constant-factor guarantee (see the paper):
//
//   (i)   small radius:   hor_R = O(1)
//   (ii)  no bottleneck:  min_i beta_i^(ell)(x) = Omega(1)
//   (iii) boundary mass:  Phi_alpha(x) = Omega(1)
//
// Each family breaks one of them on purpose, with a knob that controls how badly, so that a
// sweep produces a *curve* of (kappa, rho, hor_R) against the realised hitting-time ratio
// rather than a single anecdote. The paper's
// five benchmark graphs all happen to have small hor_R, so they cannot show where the proxy
// degrades. Note that none of these constructions is adversarial against PARITY's own
// objective -- PARITY still maximises Phi_alpha exactly on every one of them; what varies is
// how faithfully Phi_alpha tracks the hitting time.
//
//   gateway  breaks (ii). R splits into a near blob adjacent to B and a far blob joined to
//            the near blob only through one gateway node. The far nodes are dense (high
//            deg_R), so their marginal gain alpha_i deg_R(i)/(d_i(d_i+1)) is small and
//            PARITY spends the budget on the sparse near blob -- which raises Phi_alpha a
//            lot while leaving f_Avg dominated by the far blob's crossing time. Knobs:
//            --deg-far (how starved the far blob is of gains) and --gateway (how narrow the
//            bottleneck is).
//   chain    breaks (i) and (ii). R is a path of length L whose endpoint is the only red node
//            adjacent to B (through --cross edges), optionally with a dense blob at the far
//            end. hor_R = L (+ the blob's depth), so the ell*rho^2 bound degrades linearly in
//            L even when every one-step quantity looks healthy. Knobs: --len, --cross.
//   twoscale breaks (iii) while staying inside the direct escape regime (every red node keeps
//            at least one edge to B, so s_max < 1 and kappa is finite). Two red groups with
//            deliberately different one-step escape probabilities give kappa ~ deg_lo/xb_lo,
//            which is the quantity thm:approx squares. Knob: --deg-lo.
//
// All families are generated undirected; --directed-drop p thins each reverse arc with
// probability p to obtain a genuinely directed instance (which can leave red nodes unable to
// reach B at all -- the run then reports them as unreachable rather than hiding them).
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph.hpp"

namespace parity {

struct GenParams {
    std::string family = "gateway";
    // gateway
    Idx n_near = 200, n_far = 200, nb = 50;
    double deg_near = 3.0, deg_far = 10.0;
    Idx gateway = 1, cross = 5;
    // chain (blob/deg_blob are shared with decoy)
    Idx len = 50, blob = 0;
    double deg_blob = 10.0;
    // decoy
    Idx decoys = 10;
    std::string decoy_at = "hub";  // hub | blob
    // twoscale
    Idx n_hi = 100, n_lo = 100, xb_hi = 5, xb_lo = 1, bridge = 5;
    double deg_hi = 5.0, deg_lo = 20.0;
    // common
    uint64_t seed = 0;
    double directed_drop = 0.0;
};

namespace detail {

using EdgeSet = std::set<std::pair<Node, Node>>;

inline void add_edge(EdgeSet& es, Node u, Node v) {
    if (u == v) return;
    es.insert({std::min(u, v), std::max(u, v)});
}

// A random tree over `nodes` (so the block is connected), then extra random edges until the
// blob holds avg_deg * m / 2 of them. Returns the number of edges actually added, so the
// caller can record the *realised* average degree: in these families the average degree is
// the swept knob, so a blob that quietly ends up sparser than requested would corrupt the
// x-axis of the very curve being measured. Every path here either reaches the target exactly
// or throws.
inline long long random_blob(EdgeSet& es, const std::vector<Node>& nodes, double avg_deg,
                             std::mt19937_64& rng) {
    const size_t m = nodes.size();
    if (m <= 1) return 0;
    long long added = 0;
    EdgeSet tree_edges;  // kept separately: the dense path below must not delete these, and
                         // `es` also holds the other blocks' edges, which can be many
    for (size_t k = 1; k < m; ++k) {
        size_t parent = std::uniform_int_distribution<size_t>(0, k - 1)(rng);
        size_t before = es.size();
        add_edge(es, nodes[k], nodes[parent]);
        added += static_cast<long long>(es.size() - before);
        tree_edges.insert({std::min(nodes[k], nodes[parent]), std::max(nodes[k], nodes[parent])});
    }
    const long long max_edges = static_cast<long long>(m) * static_cast<long long>(m - 1) / 2;
    const long long target = std::llround(avg_deg * static_cast<double>(m) / 2.0);
    if (target > max_edges)
        throw std::runtime_error("avg_deg " + std::to_string(avg_deg) + " needs " +
                                 std::to_string(target) + " edges, but a simple graph on " +
                                 std::to_string(m) + " nodes has at most " +
                                 std::to_string(max_edges) + " (avg_deg <= " +
                                 std::to_string(m - 1) + ")");

    if (target * 2 <= max_edges) {
        // Sparse half: rejection sampling. The expected number of draws per accepted edge is
        // max_edges/(max_edges - added) <= 2 here, so this cap is only a termination
        // guarantee, never a constraint the sampler can plausibly reach.
        const long long attempt_cap = 64 * target + 1024;
        long long attempts = 0;
        while (added < target) {
            if (++attempts > attempt_cap)
                throw std::runtime_error("random_blob: rejection sampling failed to place " +
                                         std::to_string(target) + " edges on " +
                                         std::to_string(m) + " nodes");
            size_t a = std::uniform_int_distribution<size_t>(0, m - 1)(rng);
            size_t b = std::uniform_int_distribution<size_t>(0, m - 1)(rng);
            if (a == b) continue;
            size_t before = es.size();
            add_edge(es, nodes[a], nodes[b]);
            added += static_cast<long long>(es.size() - before);
        }
    } else {
        // Dense half: adding edges by rejection degenerates, so work on the complement --
        // start from the clique and delete random edges. Only the deleted pairs are sampled,
        // and here there are fewer than max_edges/2 of them, so rejection is efficient again
        // and no O(m^2) temporary is needed. The spanning tree's edges are never deleted,
        // which keeps the blob connected by construction rather than with high probability.
        const size_t kDenseMax = 5000;  // the Theta(m^2) *output* binds here, not the sampling
        if (m > kDenseMax)
            throw std::runtime_error("avg_deg " + std::to_string(avg_deg) + " on " +
                                     std::to_string(m) + " nodes is denser than half of the " +
                                     "complete graph; that path materialises all pairs and is "
                                     "capped at " + std::to_string(kDenseMax) + " nodes");
        const long long to_omit = max_edges - target;
        EdgeSet omit;
        long long attempts = 0;
        const long long attempt_cap = 64 * to_omit + 1024;
        while (static_cast<long long>(omit.size()) < to_omit) {
            if (++attempts > attempt_cap)
                throw std::runtime_error("random_blob: could not choose " +
                                         std::to_string(to_omit) + " edges to delete on " +
                                         std::to_string(m) + " nodes");
            size_t a = std::uniform_int_distribution<size_t>(0, m - 1)(rng);
            size_t b = std::uniform_int_distribution<size_t>(0, m - 1)(rng);
            if (a == b) continue;
            std::pair<Node, Node> pr{std::min(nodes[a], nodes[b]), std::max(nodes[a], nodes[b])};
            if (tree_edges.count(pr)) continue;  // it carries connectivity
            omit.insert(pr);
        }
        for (size_t i = 0; i < m; ++i)
            for (size_t j = i + 1; j < m; ++j) {
                std::pair<Node, Node> pr{std::min(nodes[i], nodes[j]),
                                         std::max(nodes[i], nodes[j])};
                if (omit.count(pr)) continue;
                size_t before = es.size();
                es.insert(pr);
                added += static_cast<long long>(es.size() - before);
            }
    }
    if (added != target)
        throw std::runtime_error("random_blob: placed " + std::to_string(added) + " edges, not " +
                                 std::to_string(target) + ", on " + std::to_string(m) + " nodes");
    return added;
}

// The realised average degree of a blob, for the description string: with the swept knob
// being a degree, the instance file should record what it actually got, not what was asked.
inline std::string realised(const std::string& name, long long edges, size_t m) {
    if (m == 0) return "";
    std::ostringstream os;
    os << " " << name << "_real=" << (2.0 * static_cast<double>(edges) / static_cast<double>(m));
    return os.str();
}

}  // namespace detail

// Builds the instance and a human-readable description of what it is.
inline Instance generate(const GenParams& p, std::string& description) {
    std::mt19937_64 rng(p.seed);
    detail::EdgeSet es;
    std::vector<uint8_t> is_red;
    Node n = 0;
    auto block = [&](Idx count, bool red) {
        std::vector<Node> ids;
        for (Idx k = 0; k < count; ++k) {
            ids.push_back(n++);
            is_red.push_back(red ? 1 : 0);
        }
        return ids;
    };

    if (p.family == "gateway") {
        if (p.n_near < 2 || p.n_far < 2 || p.nb < 1) throw std::runtime_error("gateway: sizes too small");
        std::vector<Node> near = block(p.n_near, true);
        std::vector<Node> far = block(p.n_far, true);
        std::vector<Node> blue = block(p.nb, false);
        long long e_near = detail::random_blob(es, near, p.deg_near, rng);
        long long e_far = detail::random_blob(es, far, p.deg_far, rng);
        detail::random_blob(es, blue, 2.0, rng);
        // The bottleneck: `gateway` edges, all incident to one single near node.
        Node g = near[0];
        for (Idx k = 0; k < p.gateway && k < static_cast<Idx>(far.size()); ++k)
            detail::add_edge(es, g, far[static_cast<size_t>(k)]);
        // The existing boundary: exactly `cross` distinct near nodes get one edge each to B, so
        // `cross` is the number of red nodes with a blue neighbour. The near nodes are a prefix
        // of one random permutation, so for a fixed seed the sweep over `cross` is nested. The
        // blue endpoint is irrelevant (obs:blue-does-not-matter), so it is always blue[0].
        if (p.cross > p.n_near)
            throw std::runtime_error("gateway: cross must not exceed n_near");
        std::vector<Node> order = near;
        std::shuffle(order.begin(), order.end(), rng);
        for (Idx k = 0; k < p.cross; ++k)
            detail::add_edge(es, order[static_cast<size_t>(k)], blue[0]);
        description = "gateway n_near=" + std::to_string(p.n_near) + " n_far=" +
                      std::to_string(p.n_far) + " nb=" + std::to_string(p.nb) + " deg_near=" +
                      std::to_string(p.deg_near) + " deg_far=" + std::to_string(p.deg_far) +
                      " gateway=" + std::to_string(p.gateway) + " cross=" + std::to_string(p.cross) +
                      " seed=" + std::to_string(p.seed) +
                      detail::realised("deg_near", e_near, near.size()) +
                      detail::realised("deg_far", e_far, far.size());
    } else if (p.family == "chain") {
        if (p.len < 2 || p.nb < 1) throw std::runtime_error("chain: sizes too small");
        std::vector<Node> path = block(p.len, true);
        std::vector<Node> tail = block(p.blob, true);
        std::vector<Node> blue = block(p.nb, false);
        for (Idx k = 1; k < p.len; ++k)
            detail::add_edge(es, path[static_cast<size_t>(k)], path[static_cast<size_t>(k - 1)]);
        detail::random_blob(es, blue, 2.0, rng);
        // The single point of contact with B: path[0] is the only red node with blue
        // neighbours, `cross` of them. The blue endpoints are irrelevant
        // (obs:blue-does-not-matter), so they are blue[0..cross-1], and the sweep over
        // `cross` is nested.
        if (p.cross < 1 || p.cross > p.nb)
            throw std::runtime_error("chain: cross must lie in [1, nb]");
        for (Idx k = 0; k < p.cross; ++k)
            detail::add_edge(es, path[0], blue[static_cast<size_t>(k)]);
        long long e_tail = 0;
        if (!tail.empty()) {
            e_tail = detail::random_blob(es, tail, p.deg_blob, rng);
            detail::add_edge(es, path[static_cast<size_t>(p.len - 1)], tail[0]);
        }
        description = "chain len=" + std::to_string(p.len) + " blob=" + std::to_string(p.blob) +
                      " deg_blob=" + std::to_string(p.deg_blob) + " nb=" + std::to_string(p.nb) +
                      " cross=" + std::to_string(p.cross) +
                      " seed=" + std::to_string(p.seed) +
                      detail::realised("deg_blob", e_tail, tail.size());
    } else if (p.family == "decoy") {
        // B ==(cross)== h -- Q, plus `decoys` red leaves. h is the only red node adjacent to B.
        // A leaf has degree 1, so its first inserted edge has the largest possible gain
        // alpha/2, strictly above any node of degree >= 2: PARITY spends its first `decoys`
        // edges on leaves. With --decoy-at hub the leaves hang off h, where their hitting time
        // is small; with --decoy-at blob they hang off the last node of Q, where it is large.
        // In both variants PARITY's first `decoys` edges go to the same leaves (same node ids),
        // while the optimum of f_Avg need not.
        if (p.blob < 2 || p.nb < 1 || p.decoys < 0) throw std::runtime_error("decoy: sizes too small");
        if (p.decoy_at != "hub" && p.decoy_at != "blob")
            throw std::runtime_error("decoy: --decoy-at must be hub|blob");
        std::vector<Node> hub = block(1, true);
        std::vector<Node> leaves = block(p.decoys, true);
        std::vector<Node> q = block(p.blob, true);
        std::vector<Node> blue = block(p.nb, false);
        detail::random_blob(es, blue, 2.0, rng);
        if (p.cross < 1 || p.cross > p.nb)
            throw std::runtime_error("decoy: cross must lie in [1, nb]");
        for (Idx k = 0; k < p.cross; ++k)
            detail::add_edge(es, hub[0], blue[static_cast<size_t>(k)]);
        long long e_q = detail::random_blob(es, q, p.deg_blob, rng);
        detail::add_edge(es, hub[0], q[0]);
        Node anchor = p.decoy_at == "hub" ? hub[0] : q.back();
        for (Node l : leaves) detail::add_edge(es, anchor, l);
        description = "decoy decoys=" + std::to_string(p.decoys) + " at=" + p.decoy_at +
                      " blob=" + std::to_string(p.blob) + " deg_blob=" +
                      std::to_string(p.deg_blob) + " nb=" + std::to_string(p.nb) +
                      " cross=" + std::to_string(p.cross) + " seed=" + std::to_string(p.seed) +
                      detail::realised("deg_blob", e_q, q.size());
    } else if (p.family == "twoscale") {
        if (p.n_hi < 2 || p.n_lo < 2 || p.nb < 1) throw std::runtime_error("twoscale: sizes too small");
        std::vector<Node> hi = block(p.n_hi, true);
        std::vector<Node> lo = block(p.n_lo, true);
        std::vector<Node> blue = block(p.nb, false);
        long long e_hi = detail::random_blob(es, hi, p.deg_hi, rng);
        long long e_lo = detail::random_blob(es, lo, p.deg_lo, rng);
        detail::random_blob(es, blue, 2.0, rng);
        for (Idx k = 0; k < p.bridge; ++k) {
            Node a = hi[std::uniform_int_distribution<size_t>(0, hi.size() - 1)(rng)];
            Node b = lo[std::uniform_int_distribution<size_t>(0, lo.size() - 1)(rng)];
            detail::add_edge(es, a, b);
        }
        auto attach = [&](const std::vector<Node>& group, Idx xb) {
            for (Node u : group) {
                std::vector<Node> pool = blue;
                std::shuffle(pool.begin(), pool.end(), rng);
                for (Idx k = 0; k < xb && k < static_cast<Idx>(pool.size()); ++k)
                    detail::add_edge(es, u, pool[static_cast<size_t>(k)]);
            }
        };
        attach(hi, p.xb_hi);
        attach(lo, p.xb_lo);
        description = "twoscale n_hi=" + std::to_string(p.n_hi) + " n_lo=" + std::to_string(p.n_lo) +
                      " deg_hi=" + std::to_string(p.deg_hi) + " deg_lo=" + std::to_string(p.deg_lo) +
                      " xb_hi=" + std::to_string(p.xb_hi) + " xb_lo=" + std::to_string(p.xb_lo) +
                      " nb=" + std::to_string(p.nb) + " seed=" + std::to_string(p.seed) +
                      detail::realised("deg_hi", e_hi, hi.size()) +
                      detail::realised("deg_lo", e_lo, lo.size());
    } else {
        throw std::runtime_error("unknown family '" + p.family + "' (gateway|chain|decoy|twoscale)");
    }

    std::vector<std::pair<Node, Node>> edges(es.begin(), es.end());
    // Generated instances are undirected, which is the paper's main setting
    // and the only one these experiments use. Orienting edges at random is
    // deliberately *not* offered: the paper's directed setting is \PMatPR_R on the largest
    // strongly connected component of real data (the loader's
    // _build_graph, which keeps the largest SCC and then strips sinks), and random thinning
    // models none of that -- it yields graphs that are not strongly connected, so it would put
    // the driver outside the regime every reported result lives in.
    if (p.directed_drop > 0.0)
        throw std::runtime_error(
            "--directed-drop is disabled: random orientation does not model the paper's directed "
            "setting (\\PMatPR_R on the largest SCC of real data). Export a real "
            "directed instance with tools/export_instance.py --directed instead.");

    Instance inst;
    inst.G = build_graph(n, edges, false);
    inst.is_red = is_red;
    inst.index();
    inst.name = p.family;
    return inst;
}

}  // namespace parity
