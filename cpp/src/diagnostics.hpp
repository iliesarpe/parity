// The computable diagnostics of sec:guarantees, all of them functions of the degrees and of
// x alone (no matrix inversion), which is why they stay affordable at any graph size --
// this is the port of one_step_objective / escape_radius / perron_root_R in python/evaluation.py,
// plus the ell-step quantities the paper defines but the Python pipeline never computed.
//
// One-step (direct escape regime):
//   stay_i(x), s_max(x) = max_i stay_i, s_min(x) = min_i stay_i,
//   kappa(x) = (1 - s_min)/(1 - s_max) = max_i beta_i / min_i beta_i,
//   Phi_alpha(x) = sum_i alpha_i beta_i        (the objective PARITY maximises)
//
// ell-step (general escape regime):
//   beta_i^(ell)(x) = 1 - (P_R(x)^ell 1)_i,
//   s^(ell)_min = min_i (P_R^ell 1)_i = 1 - max_i beta_i^(ell),
//   s^(ell)_max = max_i (P_R^ell 1)_i = 1 - min_i beta_i^(ell),
//   rho(x) = max{ (1-s^(ell)_min)/Phi_alpha , Phi_alpha/(1-s^(ell)_max) }
//          = max{ max_i beta_i^(ell) / Phi_alpha , Phi_alpha / min_i beta_i^(ell) }
// and the sandwich of lemma:sandwichEll, 1/max_i beta_i^(ell) <= f_alpha(x) <= ell/min_i beta_i^(ell).
//
// IMPORTANT (and this is the honest reading of Prop. prop:generalApprox): rho computed at a
// single x is a *diagnostic*, not a certificate. The proposition quantifies over every
// feasible x, so an empirically small rho(x*) bounds nothing on its own -- it only says the
// condition is not violated at the point measured. The reported `rho` fields must be
// described that way.
//
// The one-step quantities live on the red core (the node set alpha is supported on, as in
// one_step_objective, whose deg_R/deg_G dicts are exactly the core). The ell-step
// quantities are min/max over *all* of R, since the theory quantifies over every i in R.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "graph.hpp"
#include "parity.hpp"

namespace parity {

// stay_i(x) under the walk model: the aggregate probability of remaining in R in one step
// (Obs. 1 / Def 4.2). For the PageRank walk the affine correction gamma*stay + (1-gamma)*
// persRmass is what keeps s_max < 1 even for a red node with no edge into B at all.
inline double stay_prob(const RedCore& core, size_t k, Idx x, const WalkSpec& w) {
    double d = static_cast<double>(core.deg_G[k]) + static_cast<double>(x);
    double stay = d > 0.0 ? static_cast<double>(core.deg_core[k]) / d : 1.0;
    if (w.ppr()) stay = w.damping * stay + (1.0 - w.damping) * w.persRmass;
    return stay;
}

struct OneStep {
    double s_max = 0.0, s_min = 0.0, kappa = 0.0;
    double stay_objective = 0.0;  // sum_i alpha_i stay_i  (python/evaluation.py calls this f_alpha)
    double phi = 0.0;             // Phi_alpha = 1 - stay_objective, the escape objective
    Node argmax_stay = -1;        // the node pinning s_max: the worst-escaping red node
};

inline OneStep one_step_stats(const RedCore& core, const std::vector<Idx>& x, const WalkSpec& w) {
    OneStep o;
    o.s_max = -1.0;
    o.s_min = 2.0;
    for (size_t k = 0; k < core.size(); ++k) {
        double s = stay_prob(core, k, x[k], w);
        if (s > o.s_max) {
            o.s_max = s;
            o.argmax_stay = core.nodes[k];
        }
        o.s_min = std::min(o.s_min, s);
        o.stay_objective += core.alpha[k] * s;
    }
    o.phi = 1.0 - o.stay_objective;
    o.kappa = o.s_max < 1.0 ? (1.0 - o.s_min) / (1.0 - o.s_max)
                            : std::numeric_limits<double>::infinity();
    return o;
}

// y <- P_R(x) v, the substochastic red-red block. Row i has 1/(deg_G(i)+x_i) on every red
// out-neighbour (times gamma under PageRank) plus the teleport mass (1-gamma)*sum_{j in R}
// a_j v_j, since a restart can also land inside R.
inline void apply_PR(const Graph& G, const std::vector<Node>& R, const std::vector<int32_t>& rid,
                     const std::vector<Idx>& xv, const WalkSpec& w, const std::vector<double>& v,
                     std::vector<double>& y) {
    const double gamma = w.gamma();
    y.assign(v.size(), 0.0);
    double teleport = 0.0;
    if (w.ppr()) {
        double dot = 0.0;
        for (size_t k = 0; k < R.size(); ++k) dot += w.a[R[k]] * v[k];
        teleport = (1.0 - w.damping) * dot;
    }
    for (size_t k = 0; k < R.size(); ++k) {
        Node u = R[k];
        double d = static_cast<double>(G.outdeg(u)) + static_cast<double>(xv[u]);
        double acc = 0.0;
        if (d > 0.0) {
            for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                int32_t q = rid[*p];
                if (q >= 0) acc += v[static_cast<size_t>(q)];
            }
            // (acc * gamma) / d, not acc * (gamma / d): for a row with no blue neighbour and
            // v = 1 this is d / d = 1 exactly, so s_max = 1 is detected exactly.
            acc = acc * gamma / d;
        } else if (!w.ppr()) {
            // A red node with no outgoing edge never leaves R under the simple walk. Rather
            // than divide by zero, treat the row as a self-loop: stay probability 1.
            acc = v[k];
        }
        y[k] = acc + teleport;
    }
}

struct EllStep {
    Idx ell = 1;
    double beta_min = 0.0, beta_max = 0.0;   // min/max over i in R of beta_i^(ell)
    double s_ell_min = 0.0, s_ell_max = 0.0;
    double rho = 0.0;                         // the rho of the rho-escape condition, at this x
    double sandwich_lo = 0.0, sandwich_hi = 0.0;  // 1/beta_max  <=  f_alpha  <=  ell/beta_min
    Node argmin_beta = -1;                    // the node pinning the bottleneck
};

inline EllStep ell_step_stats(const Instance& inst, const std::vector<Idx>& xv, const WalkSpec& w,
                              Idx ell, double phi) {
    const Graph& G = inst.G;
    std::vector<int32_t> rid(G.n, -1);
    for (size_t k = 0; k < inst.R.size(); ++k) rid[inst.R[k]] = static_cast<int32_t>(k);
    std::vector<double> v(inst.R.size(), 1.0), y;
    for (Idx t = 0; t < ell; ++t) {
        apply_PR(G, inst.R, rid, xv, w, v, y);
        v.swap(y);
    }
    EllStep e;
    e.ell = ell;
    e.beta_min = std::numeric_limits<double>::infinity();
    e.beta_max = -1.0;
    for (size_t k = 0; k < inst.R.size(); ++k) {
        double beta = 1.0 - v[k];
        if (beta < 0.0) beta = 0.0;  // rounding only
        if (beta < e.beta_min) {
            e.beta_min = beta;
            e.argmin_beta = inst.R[k];
        }
        e.beta_max = std::max(e.beta_max, beta);
    }
    e.s_ell_min = 1.0 - e.beta_max;
    e.s_ell_max = 1.0 - e.beta_min;
    const double inf = std::numeric_limits<double>::infinity();
    e.rho = std::max(e.beta_min > 0.0 ? phi / e.beta_min : inf, phi > 0.0 ? e.beta_max / phi : inf);
    e.sandwich_lo = e.beta_max > 0.0 ? 1.0 / e.beta_max : inf;
    e.sandwich_hi = e.beta_min > 0.0 ? static_cast<double>(ell) / e.beta_min : inf;
    return e;
}

// Instance-dependent approximation factors of cor:oneSided (Cor. 5.4) and its general-escape
// analogue (cor:oneSidedEll). With f1(x) = alpha^T P_R(x) 1 (the objective PARITY minimises) and
// S_ell(x) = sum_{r=1}^{ell} alpha^T P_R(x)^r 1,
//   gamma_1(x*)   = (1 + f1(x*)/(1 - s_max(x*)))            / (1 + f1(x*)) <= 1/(1 - s_max^2)
//   gamma_ell(x*) = (1 + S_ell(x*)/(1 - s^(ell)_max(x*)))   / (1 + f1(x*)) <= ell/(1 - s^(ell)_max)
// and f_alpha(x*) <= gamma * f_alpha(x_opt) for every optimum x_opt of f_alpha. Unlike rho and
// kappa these ARE certificates, but only at a point x* that exactly minimises f1 under its
// budget -- which every prefix of PARITY's insertion sequence does (lemma:greedy). Cost: ell
// products with P_R(x*), O(ell (|E_R| + n_R)).
//
// f1 is computed here over all of R from P_R, i.e. as the hitting-time objective sees it. It
// equals OneStep::stay_objective whenever the red core is all of R; `f1_core_gap` reports
// the difference so a run on real data, where the core can be smaller, cannot hide it.
struct InstFactor {
    Idx ell = 1;
    double f1 = 0.0, s1_max = 0.0;         // alpha^T P_R 1, max_i (P_R 1)_i
    double S_ell = 0.0, s_ell_max = 0.0;   // sum_{r<=ell} alpha^T P_R^r 1, max_i (P_R^ell 1)_i
    double gamma1 = 0.0, gamma1_upper = 0.0;
    double gamma_ell = 0.0, gamma_ell_upper = 0.0;
};

inline InstFactor inst_factors(const Instance& inst, const RedCore& core,
                               const std::vector<Idx>& xv, const WalkSpec& w, Idx ell) {
    const Graph& G = inst.G;
    std::vector<int32_t> rid(G.n, -1);
    for (size_t k = 0; k < inst.R.size(); ++k) rid[inst.R[k]] = static_cast<int32_t>(k);
    std::vector<double> alpha(inst.R.size(), 0.0);  // alpha lives on the core; zero elsewhere
    for (size_t k = 0; k < core.size(); ++k) alpha[static_cast<size_t>(rid[core.nodes[k]])] = core.alpha[k];

    InstFactor f;
    f.ell = std::max<Idx>(1, ell);
    std::vector<double> v(inst.R.size(), 1.0), y;
    for (Idx r = 1; r <= f.ell; ++r) {
        apply_PR(G, inst.R, rid, xv, w, v, y);
        v.swap(y);
        double dot = 0.0;
        for (size_t k = 0; k < v.size(); ++k) dot += alpha[k] * v[k];
        f.S_ell += dot;
        if (r == 1) {
            f.f1 = dot;
            f.s1_max = *std::max_element(v.begin(), v.end());
        }
    }
    f.s_ell_max = *std::max_element(v.begin(), v.end());
    const double inf = std::numeric_limits<double>::infinity();
    // s_max is exactly 1 for a red node with no blue neighbour; a tolerance would turn that
    // into a huge finite factor that is not a valid bound, so the test is strict.
    f.gamma1 = f.s1_max < 1.0 ? (1.0 + f.f1 / (1.0 - f.s1_max)) / (1.0 + f.f1) : inf;
    f.gamma1_upper = f.s1_max < 1.0 ? 1.0 / (1.0 - f.s1_max * f.s1_max) : inf;
    f.gamma_ell = f.s_ell_max < 1.0 ? (1.0 + f.S_ell / (1.0 - f.s_ell_max)) / (1.0 + f.f1) : inf;
    f.gamma_ell_upper = f.s_ell_max < 1.0 ? static_cast<double>(f.ell) / (1.0 - f.s_ell_max) : inf;
    return f;
}

// hor_R = max_{i in R} d_H(i,B), the escape radius, plus the number of
// red nodes that cannot reach B at all (for which hor_R, and every hitting time, is
// infinite).
struct EscapeRadius {
    Idx hor_R = 0;
    Idx unreachable = 0;
};

inline EscapeRadius escape_radius(const Instance& inst) {
    Graph rev = reverse_graph(inst.G);
    std::vector<Idx> dist = dist_to_blue(rev, inst.is_red);
    EscapeRadius er;
    for (Node i : inst.R) {
        if (dist[i] < 0) er.unreachable++;
        else er.hor_R = std::max(er.hor_R, dist[i]);
    }
    return er;
}

// lambda(0): the Perron root of P_R(0) (rem:spectral). Power iteration on a substochastic
// matrix, where the per-step decay of the L1 norm converges to the root -- the same
// estimator as perron_root_R's fallback, which is the only one that scales.
inline double perron_root(const Instance& inst, const std::vector<Idx>& xv, const WalkSpec& w,
                          int iters = 200) {
    const Graph& G = inst.G;
    std::vector<int32_t> rid(G.n, -1);
    for (size_t k = 0; k < inst.R.size(); ++k) rid[inst.R[k]] = static_cast<int32_t>(k);
    std::vector<double> v(inst.R.size(), 1.0 / static_cast<double>(inst.R.size())), y;
    double lam = 0.0;
    for (int t = 0; t < iters; ++t) {
        // v is kept at unit L1 norm, so |P_R v|_1 *is* the per-step decay ratio.
        apply_PR(G, inst.R, rid, xv, w, v, y);
        double norm = 0.0;
        for (double val : y) norm += std::fabs(val);
        lam = norm;
        if (norm <= 0.0) break;
        for (double& val : y) val /= norm;
        v.swap(y);
    }
    return lam;
}

}  // namespace parity
