// Hitting times from R to B: the NP-hard objectives PARITY is a proxy for (f_Avg, f_Max and
// the alpha-weighted f_alpha of probl:minAvgHit), evaluated exactly by a *sparse iterative*
// solve rather than by the dense inversion the Python pipeline uses.
//
// Why this matters for the experiments: python/evaluation.py evaluates hitting times through
// compute_exact_HT_rtoB, which runs scipy's linprog on an n x n dense Laplacian, so the
// paper reports f_Avg/f_Max only on the five small graphs
// (Sec. 6). The system is in fact sparse, and an M-matrix:
//
//   undirected simple walk:  (D - A_RR) h = d,   D = diag(deg_G(i) + x_i)
//                            symmetric positive definite -> conjugate gradients
//   directed / PageRank:     (I - P_RR) h = 1
//                            nonsymmetric M-matrix -> BiCGSTAB, with the monotone fixed
//                            point h <- 1 + P_RR h as a guaranteed-convergent fallback
//                            (its rate is the Perron root lambda(0), so it is the slow but
//                            safe option exactly on the bottleneck instances).
//
// Both cost O(m) per iteration, so hitting times become computable on the 9.2M-edge
// instances too. The walk-sampling estimator below is kept as an independent
// cross-check of the solver, not as its replacement.
//
// As stated in graph.hpp, adding a red-blue edge changes nothing but the degree deg_G(i)+x_i
// of row i: A_RR and P_RR's *support* are independent of x. Every routine here therefore
// takes x as a vector and never touches the graph -- which is what makes the reference
// greedy (b * |core| exact solves) and the brute-force optimum affordable.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "diagnostics.hpp"
#include "graph.hpp"
#include "parity.hpp"

namespace parity {

constexpr double kInf = std::numeric_limits<double>::infinity();

enum class Solver { Auto, CG, BiCGSTAB, FixedPoint, Dense };

struct HittingOptions {
    Solver solver = Solver::Auto;
    double tol = 1e-10;        // relative residual
    int maxit = 20000;
    int dense_limit = 3000;    // refuse a dense solve above this many live red nodes
    bool drop_unreachable = false;  // average over the reds that can reach B instead of +inf
};

// Red nodes from which B is not reached with probability 1. A node is dead if it cannot
// reach B, or if it can step into a dead node: in that case the walk is absorbed in the dead
// region with positive probability and its expected hitting time is infinite. (Under the
// PageRank walk with teleport mass on B nothing is dead.)
inline std::vector<uint8_t> dead_reds(const Instance& inst, const WalkSpec& w) {
    const Graph& G = inst.G;
    std::vector<uint8_t> dead(G.n, 0);
    if (w.ppr()) {
        double blue_mass = 0.0;
        for (Node b : inst.B) blue_mass += w.a[b];
        if ((1.0 - w.damping) * blue_mass > 0.0) return dead;  // teleport always escapes
    }
    Graph rev = reverse_graph(G);
    std::vector<Idx> dist = dist_to_blue(rev, inst.is_red);
    std::vector<Node> stack;
    for (Node i : inst.R)
        if (dist[i] < 0) {
            dead[i] = 1;
            stack.push_back(i);
        }
    // Propagate backwards along red arcs: a predecessor of a dead node is dead.
    while (!stack.empty()) {
        Node u = stack.back();
        stack.pop_back();
        for (const Node* p = rev.nbr_begin(u); p != rev.nbr_end(u); ++p)
            if (inst.is_red[*p] && !dead[*p]) {
                dead[*p] = 1;
                stack.push_back(*p);
            }
    }
    return dead;
}

struct HittingResult {
    std::vector<double> h;   // aligned with inst.R; +inf for dead nodes
    double f_avg = kInf;     // (1/|R|) sum_{i in R} h_i, as evaluation.exact_scores reports it
    double f_max = kInf;     // max_{i in R} h_i
    double f_alpha = kInf;   // sum_k alpha_k h_{core_k}, the weighted objective of the theory
    Node argmax = -1;
    Idx n_dead = 0;
    int iters = 0;
    double residual = 0.0;
    bool converged = true;
    std::string solver_used;
};

namespace detail {

// Live (solvable) red nodes and the index map into the solve's vector space.
struct LiveSet {
    std::vector<Node> nodes;
    std::vector<int32_t> id;  // node -> live index, -1 if blue or dead
};

inline LiveSet make_live(const Instance& inst, const std::vector<uint8_t>& dead) {
    LiveSet L;
    L.id.assign(inst.G.n, -1);
    for (Node i : inst.R)
        if (!dead[i]) {
            L.id[i] = static_cast<int32_t>(L.nodes.size());
            L.nodes.push_back(i);
        }
    return L;
}

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t k = 0; k < a.size(); ++k) s += a[k] * b[k];
    return s;
}
inline double norm2(const std::vector<double>& a) { return std::sqrt(dot(a, a)); }

// y <- (D - A_RR) v on the live set, the symmetric system of the undirected simple walk.
inline void apply_laplacian(const Graph& G, const LiveSet& L, const std::vector<Idx>& xv,
                            const std::vector<double>& v, std::vector<double>& y) {
    y.assign(v.size(), 0.0);
    for (size_t k = 0; k < L.nodes.size(); ++k) {
        Node u = L.nodes[k];
        double d = static_cast<double>(G.outdeg(u)) + static_cast<double>(xv[u]);
        double acc = d * v[k];
        for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
            int32_t q = L.id[*p];
            if (q >= 0) acc -= v[static_cast<size_t>(q)];
        }
        y[k] = acc;
    }
}

// y <- (I - P_RR) v on the live set, the general (possibly PageRank, possibly directed) case.
inline void apply_shifted_P(const Graph& G, const LiveSet& L, const std::vector<Idx>& xv,
                           const WalkSpec& w, const std::vector<double>& v, std::vector<double>& y) {
    const double gamma = w.gamma();
    y.assign(v.size(), 0.0);
    double teleport = 0.0;
    if (w.ppr()) {
        double s = 0.0;
        for (size_t k = 0; k < L.nodes.size(); ++k) s += w.a[L.nodes[k]] * v[k];
        teleport = (1.0 - w.damping) * s;
    }
    for (size_t k = 0; k < L.nodes.size(); ++k) {
        Node u = L.nodes[k];
        double d = static_cast<double>(G.outdeg(u)) + static_cast<double>(xv[u]);
        double acc = 0.0;
        if (d > 0.0) {
            for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                int32_t q = L.id[*p];
                if (q >= 0) acc += v[static_cast<size_t>(q)];
            }
            acc *= gamma / d;
        }
        y[k] = v[k] - acc - teleport;
    }
}

// Diagonal of the operator, for Jacobi preconditioning.
inline std::vector<double> diagonal(const Graph& G, const LiveSet& L, const std::vector<Idx>& xv,
                                   const WalkSpec& w, bool symmetric) {
    std::vector<double> diag(L.nodes.size(), 1.0);
    for (size_t k = 0; k < L.nodes.size(); ++k) {
        Node u = L.nodes[k];
        double d = static_cast<double>(G.outdeg(u)) + static_cast<double>(xv[u]);
        if (symmetric) {
            diag[k] = d > 0.0 ? d : 1.0;
        } else {
            // No self-loops, so P_ii is only the teleport term.
            double pii = w.ppr() ? (1.0 - w.damping) * w.a[u] : 0.0;
            diag[k] = 1.0 - pii;
            if (diag[k] <= 0.0) diag[k] = 1.0;
        }
    }
    return diag;
}

template <typename Apply>
bool pcg(Apply apply, const std::vector<double>& b, const std::vector<double>& diag,
         std::vector<double>& x, int maxit, double tol, int& iters, double& residual) {
    const size_t n = b.size();
    std::vector<double> r = b, z(n), p(n), Ap(n);
    if (!x.empty()) {
        apply(x, Ap);
        for (size_t k = 0; k < n; ++k) r[k] = b[k] - Ap[k];
    } else {
        x.assign(n, 0.0);
    }
    const double bnorm = std::max(norm2(b), 1e-300);
    for (size_t k = 0; k < n; ++k) z[k] = r[k] / diag[k];
    p = z;
    double rz = dot(r, z);
    for (iters = 0; iters < maxit; ++iters) {
        residual = norm2(r) / bnorm;
        if (residual <= tol) return true;
        apply(p, Ap);
        double pAp = dot(p, Ap);
        if (!(std::fabs(pAp) > 0.0)) break;
        double alpha = rz / pAp;
        for (size_t k = 0; k < n; ++k) {
            x[k] += alpha * p[k];
            r[k] -= alpha * Ap[k];
        }
        for (size_t k = 0; k < n; ++k) z[k] = r[k] / diag[k];
        double rz_new = dot(r, z);
        double beta = rz_new / rz;
        rz = rz_new;
        for (size_t k = 0; k < n; ++k) p[k] = z[k] + beta * p[k];
    }
    residual = norm2(r) / bnorm;
    return residual <= tol;
}

template <typename Apply>
bool bicgstab(Apply apply, const std::vector<double>& b, const std::vector<double>& diag,
              std::vector<double>& x, int maxit, double tol, int& iters, double& residual) {
    const size_t n = b.size();
    std::vector<double> r(n), rhat(n), v(n, 0.0), p(n, 0.0), s(n), t(n), y(n), z(n), tmp(n);
    if (x.empty()) x.assign(n, 0.0);
    apply(x, tmp);
    for (size_t k = 0; k < n; ++k) r[k] = b[k] - tmp[k];
    rhat = r;
    const double bnorm = std::max(norm2(b), 1e-300);
    double rho = 1.0, alpha = 1.0, omega = 1.0;
    for (iters = 0; iters < maxit; ++iters) {
        residual = norm2(r) / bnorm;
        if (residual <= tol) return true;
        double rho_new = dot(rhat, r);
        if (!(std::fabs(rho_new) > 0.0)) break;
        double beta = (rho_new / rho) * (alpha / omega);
        rho = rho_new;
        for (size_t k = 0; k < n; ++k) p[k] = r[k] + beta * (p[k] - omega * v[k]);
        for (size_t k = 0; k < n; ++k) y[k] = p[k] / diag[k];
        apply(y, v);
        double denom = dot(rhat, v);
        if (!(std::fabs(denom) > 0.0)) break;
        alpha = rho / denom;
        for (size_t k = 0; k < n; ++k) s[k] = r[k] - alpha * v[k];
        for (size_t k = 0; k < n; ++k) z[k] = s[k] / diag[k];
        apply(z, t);
        double tt = dot(t, t);
        omega = tt > 0.0 ? dot(t, s) / tt : 0.0;
        for (size_t k = 0; k < n; ++k) x[k] += alpha * y[k] + omega * z[k];
        for (size_t k = 0; k < n; ++k) r[k] = s[k] - omega * t[k];
        if (!(std::fabs(omega) > 0.0)) break;
    }
    residual = norm2(r) / bnorm;
    return residual <= tol;
}

// h <- 1 + P_RR h, i.e. successive approximation. Monotone from h=0 and convergent at rate
// lambda(0) for any substochastic P_RR, hence the fallback when a Krylov method stalls.
inline bool fixed_point(const Graph& G, const LiveSet& L, const std::vector<Idx>& xv,
                        const WalkSpec& w, std::vector<double>& h, int maxit, double tol,
                        int& iters, double& residual) {
    const size_t n = L.nodes.size();
    if (h.empty()) h.assign(n, 0.0);
    std::vector<double> next(n), tmp(n);
    const double gamma = w.gamma();
    for (iters = 0; iters < maxit; ++iters) {
        double teleport = 0.0;
        if (w.ppr()) {
            double s = 0.0;
            for (size_t k = 0; k < n; ++k) s += w.a[L.nodes[k]] * h[k];
            teleport = (1.0 - w.damping) * s;
        }
        double delta = 0.0;
        for (size_t k = 0; k < n; ++k) {
            Node u = L.nodes[k];
            double d = static_cast<double>(G.outdeg(u)) + static_cast<double>(xv[u]);
            double acc = 0.0;
            if (d > 0.0) {
                for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                    int32_t q = L.id[*p];
                    if (q >= 0) acc += h[static_cast<size_t>(q)];
                }
                acc *= gamma / d;
            }
            next[k] = 1.0 + acc + teleport;
            delta = std::max(delta, std::fabs(next[k] - h[k]));
        }
        h.swap(next);
        double scale = 0.0;
        for (double val : h) scale = std::max(scale, std::fabs(val));
        residual = delta / std::max(scale, 1.0);
        if (residual <= tol) return true;
    }
    return false;
}

// Dense Gaussian elimination with partial pivoting: the reference implementation the
// iterative solvers are checked against in `selftest`.
inline bool dense_solve(const Graph& G, const LiveSet& L, const std::vector<Idx>& xv,
                        const WalkSpec& w, bool symmetric, std::vector<double>& h) {
    const size_t n = L.nodes.size();
    std::vector<double> A(n * n, 0.0), b(n, 0.0);
    const double gamma = w.gamma();
    for (size_t k = 0; k < n; ++k) {
        Node u = L.nodes[k];
        double d = static_cast<double>(G.outdeg(u)) + static_cast<double>(xv[u]);
        if (symmetric) {
            A[k * n + k] = d > 0.0 ? d : 1.0;
            b[k] = d;
            for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                int32_t q = L.id[*p];
                if (q >= 0) A[k * n + static_cast<size_t>(q)] -= 1.0;
            }
        } else {
            A[k * n + k] += 1.0;
            b[k] = 1.0;
            if (d > 0.0)
                for (const Node* p = G.nbr_begin(u); p != G.nbr_end(u); ++p) {
                    int32_t q = L.id[*p];
                    if (q >= 0) A[k * n + static_cast<size_t>(q)] -= gamma / d;
                }
            if (w.ppr())
                for (size_t j = 0; j < n; ++j)
                    A[k * n + j] -= (1.0 - w.damping) * w.a[L.nodes[j]];
        }
    }
    for (size_t c = 0; c < n; ++c) {
        size_t piv = c;
        for (size_t r2 = c + 1; r2 < n; ++r2)
            if (std::fabs(A[r2 * n + c]) > std::fabs(A[piv * n + c])) piv = r2;
        if (std::fabs(A[piv * n + c]) < 1e-300) return false;
        if (piv != c) {
            for (size_t j = 0; j < n; ++j) std::swap(A[piv * n + j], A[c * n + j]);
            std::swap(b[piv], b[c]);
        }
        double inv = 1.0 / A[c * n + c];
        for (size_t r2 = c + 1; r2 < n; ++r2) {
            double f = A[r2 * n + c] * inv;
            if (f == 0.0) continue;
            for (size_t j = c; j < n; ++j) A[r2 * n + j] -= f * A[c * n + j];
            b[r2] -= f * b[c];
        }
    }
    h.assign(n, 0.0);
    for (size_t ri = n; ri-- > 0;) {
        double acc = b[ri];
        for (size_t j = ri + 1; j < n; ++j) acc -= A[ri * n + j] * h[j];
        h[ri] = acc / A[ri * n + ri];
    }
    return true;
}

}  // namespace detail

// Exact hitting times for the allocation `xv` (a per-node vector over V, see
// parity::x_by_node). `warm` may carry a previous solution over the same live set to start
// from, which is what makes the reference greedy cheap.
inline HittingResult hitting_exact(const Instance& inst, const RedCore& core,
                                   const std::vector<Idx>& xv, const WalkSpec& w,
                                   const HittingOptions& opt,
                                   const std::vector<uint8_t>* dead_in = nullptr,
                                   std::vector<double>* warm = nullptr) {
    const Graph& G = inst.G;
    std::vector<uint8_t> dead_local;
    const std::vector<uint8_t>& dead = dead_in ? *dead_in : (dead_local = dead_reds(inst, w));
    detail::LiveSet L = detail::make_live(inst, dead);

    HittingResult res;
    res.n_dead = static_cast<Idx>(inst.R.size()) - static_cast<Idx>(L.nodes.size());
    const bool symmetric = !G.directed && !w.ppr();

    std::vector<double> hl;
    if (warm && warm->size() == L.nodes.size()) hl = *warm;

    Solver solver = opt.solver;
    if (solver == Solver::Auto) solver = symmetric ? Solver::CG : Solver::BiCGSTAB;

    bool ok = false;
    if (solver == Solver::Dense) {
        if (static_cast<int>(L.nodes.size()) > opt.dense_limit)
            throw std::runtime_error("dense solve refused: " + std::to_string(L.nodes.size()) +
                                     " live red nodes exceeds --dense-limit");
        ok = detail::dense_solve(G, L, xv, w, symmetric, hl);
        res.solver_used = "dense";
        res.iters = 0;
        res.residual = 0.0;
    } else if (solver == Solver::CG) {
        if (!symmetric)
            throw std::runtime_error("CG requires the undirected simple walk (symmetric system); "
                                     "use --solver bicgstab");
        std::vector<double> b(L.nodes.size());
        for (size_t k = 0; k < L.nodes.size(); ++k)
            b[k] = static_cast<double>(G.outdeg(L.nodes[k])) + static_cast<double>(xv[L.nodes[k]]);
        std::vector<double> diag = detail::diagonal(G, L, xv, w, true);
        auto apply = [&](const std::vector<double>& v, std::vector<double>& y) {
            detail::apply_laplacian(G, L, xv, v, y);
        };
        ok = detail::pcg(apply, b, diag, hl, opt.maxit, opt.tol, res.iters, res.residual);
        res.solver_used = "cg";
    } else if (solver == Solver::BiCGSTAB) {
        std::vector<double> b(L.nodes.size(), 1.0);
        std::vector<double> diag = detail::diagonal(G, L, xv, w, false);
        auto apply = [&](const std::vector<double>& v, std::vector<double>& y) {
            detail::apply_shifted_P(G, L, xv, w, v, y);
        };
        ok = detail::bicgstab(apply, b, diag, hl, opt.maxit, opt.tol, res.iters, res.residual);
        res.solver_used = "bicgstab";
    } else {
        ok = detail::fixed_point(G, L, xv, w, hl, opt.maxit, opt.tol, res.iters, res.residual);
        res.solver_used = "fixedpoint";
    }
    if (!ok && solver != Solver::FixedPoint && solver != Solver::Dense) {
        // Krylov stalled (this happens when lambda(0) is close to 1, i.e. precisely on the
        // bottleneck instances): fall back to the monotone iteration, which cannot diverge.
        hl.assign(L.nodes.size(), 0.0);
        ok = detail::fixed_point(G, L, xv, w, hl, std::max(opt.maxit, 200000), opt.tol, res.iters,
                                 res.residual);
        res.solver_used += "+fixedpoint";
    }
    res.converged = ok;
    if (warm) *warm = hl;

    // Scatter back over R, +inf for the dead nodes, and reduce.
    res.h.assign(inst.R.size(), kInf);
    double sum = 0.0, mx = -1.0;
    Idx counted = 0;
    for (size_t k = 0; k < inst.R.size(); ++k) {
        Node i = inst.R[k];
        int32_t q = L.id[i];
        if (q < 0) continue;
        double hv = hl[static_cast<size_t>(q)];
        res.h[k] = hv;
        sum += hv;
        if (hv > mx) {
            mx = hv;
            res.argmax = i;
        }
        ++counted;
    }
    if (res.n_dead > 0 && !opt.drop_unreachable) {
        res.f_avg = kInf;
        res.f_max = kInf;
        res.f_alpha = kInf;
    } else {
        Idx denom = opt.drop_unreachable ? counted : static_cast<Idx>(inst.R.size());
        res.f_avg = denom > 0 ? sum / static_cast<double>(denom) : kInf;
        res.f_max = mx;
        double fa = 0.0;
        bool fa_ok = true;
        for (size_t k = 0; k < core.size(); ++k) {
            int32_t q = L.id[core.nodes[k]];
            if (q < 0) {
                fa_ok = false;
                break;
            }
            fa += core.alpha[k] * hl[static_cast<size_t>(q)];
        }
        res.f_alpha = fa_ok ? fa : kInf;
    }
    return res;
}

// ---------------------------------------------------------------------------------------
// Walk-sampling estimator: an independent check on the solver, and the only option if one
// distrusts the linear algebra. Truncated at `max_steps`, so it *under*estimates; the
// returned survival fraction is what makes that bias visible instead of silent.
//
// The x_i added blue edges are simulated without materialising them: at red node u the walk
// picks uniformly among deg_G(u)+x_u slots and any slot beyond deg_G(u) is an inserted edge
// into B, i.e. immediate absorption (obs:blue-does-not-matter again).
// ---------------------------------------------------------------------------------------
struct SampledResult {
    std::vector<double> h;
    double f_avg = kInf, f_max = kInf;
    double max_survival = 0.0;  // largest fraction of walks that never hit B within max_steps
    Idx walks_per_node = 0, max_steps = 0;
};

inline SampledResult hitting_sampled(const Instance& inst, const std::vector<Idx>& xv,
                                     const WalkSpec& w, Idx walks, Idx max_steps, uint64_t seed,
                                     int threads) {
    const Graph& G = inst.G;
    std::vector<double> cum_a;
    if (w.ppr()) {  // cumulative personalization for the teleport step
        cum_a.resize(G.n);
        double acc = 0.0;
        for (Node v = 0; v < G.n; ++v) {
            acc += w.a[v];
            cum_a[v] = acc;
        }
        for (Node v = 0; v < G.n; ++v) cum_a[v] /= acc;
    }
    SampledResult out;
    out.walks_per_node = walks;
    out.max_steps = max_steps;
    out.h.assign(inst.R.size(), 0.0);
    std::vector<double> survival(inst.R.size(), 0.0);

    auto worker = [&](size_t lo, size_t hi, uint64_t tseed) {
        std::mt19937_64 rng(tseed);
        for (size_t k = lo; k < hi; ++k) {
            double total = 0.0;
            Idx unfinished = 0;
            for (Idx t = 0; t < walks; ++t) {
                Node u = inst.R[k];
                Idx steps = 0;
                while (steps < max_steps) {
                    ++steps;
                    if (w.ppr()) {
                        double coin = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                        if (coin > w.damping) {  // teleport
                            double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
                            Node v = static_cast<Node>(
                                std::lower_bound(cum_a.begin(), cum_a.end(), r) - cum_a.begin());
                            if (v >= G.n) v = G.n - 1;
                            u = v;
                            if (!inst.is_red[u]) break;
                            continue;
                        }
                    }
                    Idx d = G.outdeg(u) + xv[u];
                    if (d == 0) {  // no outgoing edge: the walk is stuck in R for ever
                        steps = max_steps;
                        break;
                    }
                    Idx slot = std::uniform_int_distribution<Idx>(0, d - 1)(rng);
                    if (slot >= G.outdeg(u)) break;  // an inserted edge: absorbed in B
                    u = *(G.nbr_begin(u) + slot);
                    if (!inst.is_red[u]) break;
                }
                total += static_cast<double>(steps);
                if (steps >= max_steps) ++unfinished;
            }
            out.h[k] = total / static_cast<double>(walks);
            survival[k] = static_cast<double>(unfinished) / static_cast<double>(walks);
        }
    };

    int nt = std::max(1, threads);
    std::vector<std::thread> pool;
    size_t chunk = (inst.R.size() + static_cast<size_t>(nt) - 1) / static_cast<size_t>(nt);
    for (int t = 0; t < nt; ++t) {
        size_t lo = std::min(inst.R.size(), static_cast<size_t>(t) * chunk);
        size_t hi = std::min(inst.R.size(), lo + chunk);
        if (lo >= hi) break;
        pool.emplace_back(worker, lo, hi, seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(t + 1));
    }
    for (auto& th : pool) th.join();

    double sum = 0.0, mx = -1.0;
    for (size_t k = 0; k < inst.R.size(); ++k) {
        sum += out.h[k];
        mx = std::max(mx, out.h[k]);
        out.max_survival = std::max(out.max_survival, survival[k]);
    }
    out.f_avg = sum / static_cast<double>(inst.R.size());
    out.f_max = mx;
    return out;
}

// ---------------------------------------------------------------------------------------
// Uniform-start Monte Carlo estimate of f_Avg (the estimator used for the large graphs):
// each of the N samples draws a start node uniformly from R and walks until it enters B, so
// E[tau] = (1/|R|) sum_i T_i(x) = f_Avg(x). Single threaded with one stream from `seed`, so
// the sequence of start nodes is the same at every budget and independent of the machine.
// A walk cut at max_steps records max_steps: the estimate is then a lower one, and `cut`
// says so. Only the point estimate is reported (no confidence interval: tau is unbounded).
//
// Dead ends: under the simple walk a red node with no out-edge has no transition, so the walk
// never reaches B and counts as cut. Under PageRank such a node teleports with probability 1
// (the convention of the footnote to Eq. (2)).
// ---------------------------------------------------------------------------------------
struct MCResult {
    double f_avg = kInf;
    Idx samples = 0, cut = 0;
    double steps = 0.0;  // total simulated steps
};

inline MCResult hitting_mc_uniform(const Instance& inst, const std::vector<Idx>& xv,
                                   const WalkSpec& w, Idx samples, Idx max_steps, uint64_t seed) {
    const Graph& G = inst.G;
    if (inst.R.empty() || samples <= 0) throw std::runtime_error("hitting_mc_uniform: nothing to sample");
    std::vector<double> cum_a;
    if (w.ppr()) {
        cum_a.resize(G.n);
        double acc = 0.0;
        for (Node v = 0; v < G.n; ++v) {
            acc += w.a[v];
            cum_a[v] = acc;
        }
        for (Node v = 0; v < G.n; ++v) cum_a[v] /= acc;
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    std::uniform_int_distribution<size_t> pick_red(0, inst.R.size() - 1);
    auto teleport = [&]() {
        Node v = static_cast<Node>(std::lower_bound(cum_a.begin(), cum_a.end(), unif(rng)) - cum_a.begin());
        return v >= G.n ? G.n - 1 : v;
    };

    MCResult out;
    out.samples = samples;
    double total = 0.0;
    for (Idx t = 0; t < samples; ++t) {
        Node u = inst.R[pick_red(rng)];
        Idx steps = 0;
        bool absorbed = false;
        while (steps < max_steps) {
            ++steps;
            Idx d = G.outdeg(u) + xv[u];
            if (w.ppr() && (d == 0 || unif(rng) > w.damping)) {
                u = teleport();
                if (!inst.is_red[u]) { absorbed = true; break; }
                continue;
            }
            if (d == 0) break;  // simple walk at a dead end: never reaches B
            Idx slot = std::uniform_int_distribution<Idx>(0, d - 1)(rng);
            if (slot >= G.outdeg(u)) { absorbed = true; break; }  // an inserted edge into B
            u = *(G.nbr_begin(u) + slot);
            if (!inst.is_red[u]) { absorbed = true; break; }
        }
        if (!absorbed) {
            steps = max_steps;
            ++out.cut;
        }
        total += static_cast<double>(steps);
    }
    out.steps = total;
    out.f_avg = total / static_cast<double>(samples);
    return out;
}

// ---------------------------------------------------------------------------------------
// Random control: a uniformly random sequence of distinct *non-existing* red-blue edges
// (arcs i->j on directed graphs), with i in the same core PARITY optimises over. Rejection:
// propose (i, j) with i uniform in the core and j uniform in B, reject if the edge exists in
// G or was already drawn. Every pair of core x B is proposed with the same probability, so an
// accepted pair is uniform among the non-existing pairs not yet drawn, and every prefix of
// the sequence is a uniform random allocation of its length. Returns the core slot of each
// insertion, in order; by obs:blue-does-not-matter only these counts matter.
// ---------------------------------------------------------------------------------------
inline std::vector<int32_t> random_allocation(const Instance& inst, const RedCore& core, Idx budget,
                                              uint64_t seed,
                                              std::vector<std::pair<Node, Node>>* pairs = nullptr) {
    if (budget > core.capacity_total)
        throw std::runtime_error("random_allocation: budget exceeds the total capacity of the core");
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> pick_core(0, core.size() - 1);
    std::uniform_int_distribution<size_t> pick_blue(0, inst.B.size() - 1);
    std::unordered_set<uint64_t> drawn;  // (i << 32) | j
    drawn.reserve(static_cast<size_t>(budget) * 2);
    std::vector<int32_t> seq;
    seq.reserve(static_cast<size_t>(budget));
    std::vector<Idx> used(core.size(), 0);
    while (static_cast<Idx>(seq.size()) < budget) {
        size_t k = pick_core(rng);
        if (used[k] >= core.cap[k]) continue;  // saturated: every proposal at k is rejected anyway
        Node i = core.nodes[k], j = inst.B[pick_blue(rng)];
        if (inst.G.has_arc(i, j)) continue;
        uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(i)) << 32) | static_cast<uint32_t>(j);
        if (!drawn.insert(key).second) continue;
        ++used[k];
        seq.push_back(static_cast<int32_t>(k));
        if (pairs) pairs->emplace_back(i, j);
    }
    return seq;
}

// ---------------------------------------------------------------------------------------
// Reference solutions, so that "observed approximation quality" is a ratio to something
// defensible rather than to PARITY's own objective.
//
//   greedy_hitting: greedy directly on the exact hitting-time objective -- at every step it
//       tries one more edge at each core node and keeps the best. This is Greedy+ of
//       Adriaens2023 restricted to our feasible set (one candidate per red node suffices,
//       since the blue endpoint does not matter), and it is the strongest reference that
//       stays affordable.
//   brute_force: the true optimum over {0 <= x <= c, |x|_1 = b} by enumeration, for the tiny
//       instances where the feasible set C(|S|+b-1, b) is small enough. The only way to
//       report an honest approximation *ratio* rather than a ratio to another heuristic.
// ---------------------------------------------------------------------------------------
enum class RefObjective { Avg, Max, Alpha };

inline double pick_objective(const HittingResult& r, RefObjective o) {
    switch (o) {
        case RefObjective::Avg: return r.f_avg;
        case RefObjective::Max: return r.f_max;
        case RefObjective::Alpha: return r.f_alpha;
    }
    return r.f_avg;
}

struct ReferenceResult {
    std::vector<Idx> x;                       // aligned with core.nodes
    std::vector<std::pair<Node, Node>> edges; // insertion order (greedy only)
    std::vector<Idx> kvect;                   // checkpoints at which the curves were taken
    std::vector<double> curve_avg, curve_max, curve_alpha;
    double best = kInf;                       // objective at the full budget
    Idx evaluations = 0;                      // exact solves performed
    double seconds = 0.0;
};

inline ReferenceResult greedy_hitting(const Instance& inst, const RedCore& core, const WalkSpec& w,
                                      Idx budget, const std::vector<Idx>& checkpoints,
                                      RefObjective obj, const HittingOptions& opt) {
    std::vector<uint8_t> dead = dead_reds(inst, w);
    ReferenceResult out;
    out.x.assign(core.size(), 0);
    std::vector<Idx> xv(inst.G.n, 0);
    std::vector<double> warm;
    size_t next_ckpt = 0;
    auto record = [&](Idx num) {
        HittingResult r = hitting_exact(inst, core, xv, w, opt, &dead, &warm);
        out.kvect.push_back(num);
        out.curve_avg.push_back(r.f_avg);
        out.curve_max.push_back(r.f_max);
        out.curve_alpha.push_back(r.f_alpha);
        out.best = pick_objective(r, obj);
        out.evaluations++;
    };
    while (next_ckpt < checkpoints.size() && checkpoints[next_ckpt] == 0) {
        record(0);
        ++next_ckpt;
    }
    std::vector<double> scratch;
    for (Idx t = 0; t < budget; ++t) {
        double best_val = kInf;
        size_t best_k = core.size();
        for (size_t k = 0; k < core.size(); ++k) {
            if (out.x[k] >= core.cap[k]) continue;
            xv[core.nodes[k]] += 1;
            // Warm-start every trial from the current solution: one extra edge perturbs h
            // only slightly, so each trial costs a handful of iterations instead of a full
            // solve. `scratch` is a copy so the trials cannot corrupt the running solution.
            scratch = warm;
            HittingResult r = hitting_exact(inst, core, xv, w, opt, &dead, &scratch);
            out.evaluations++;
            double val = pick_objective(r, obj);
            xv[core.nodes[k]] -= 1;
            if (val < best_val) {
                best_val = val;
                best_k = k;
            }
        }
        if (best_k == core.size()) break;  // capacity exhausted
        out.x[best_k] += 1;
        xv[core.nodes[best_k]] += 1;
        out.edges.emplace_back(core.nodes[best_k], -1);  // blue endpoint is irrelevant
        while (next_ckpt < checkpoints.size() && checkpoints[next_ckpt] == t + 1) {
            record(t + 1);
            ++next_ckpt;
        }
    }
    while (next_ckpt < checkpoints.size()) {  // budget ran out before the last checkpoint
        record(static_cast<Idx>(out.edges.size()));
        ++next_ckpt;
    }
    return out;
}

// Enumerate every feasible allocation of exactly `budget` edges (or fewer, if capacity binds)
// and return the best. `max_evals` caps the work; exceeding it throws rather than silently
// returning a non-optimum.
inline ReferenceResult brute_force(const Instance& inst, const RedCore& core, const WalkSpec& w,
                                   Idx budget, RefObjective obj, const HittingOptions& opt,
                                   Idx max_evals) {
    std::vector<uint8_t> dead = dead_reds(inst, w);
    ReferenceResult out;
    out.x.assign(core.size(), 0);
    std::vector<Idx> xv(inst.G.n, 0), cur(core.size(), 0);
    double best = kInf;
    std::vector<Idx> best_x = cur;
    Idx evals = 0;
    // Cap the reachable budget by the total capacity.
    Idx cap_total = 0;
    for (size_t k = 0; k < core.size(); ++k) cap_total += core.cap[k];
    Idx b = std::min(budget, cap_total);

    std::function<void(size_t, Idx)> rec = [&](size_t k, Idx left) {
        if (left == 0 || k == core.size()) {
            if (left > 0) return;  // could not place the whole budget along this branch
            if (++evals > max_evals)
                throw std::runtime_error("brute force exceeded --max-evals; the feasible set "
                                         "C(|S|+b-1,b) is too large for exhaustive search");
            HittingResult r = hitting_exact(inst, core, xv, w, opt, &dead, nullptr);
            double val = pick_objective(r, obj);
            if (val < best) {
                best = val;
                best_x = cur;
            }
            return;
        }
        Idx hi = std::min(core.cap[k], left);
        for (Idx v = 0; v <= hi; ++v) {
            cur[k] = v;
            xv[core.nodes[k]] = v;
            rec(k + 1, left - v);
        }
        cur[k] = 0;
        xv[core.nodes[k]] = 0;
    };
    rec(0, b);
    out.x = best_x;
    out.best = best;
    out.evaluations = evals;
    for (size_t k = 0; k < core.size(); ++k) xv[core.nodes[k]] = best_x[k];
    HittingResult r = hitting_exact(inst, core, xv, w, opt, &dead, nullptr);
    out.kvect.push_back(b);
    out.curve_avg.push_back(r.f_avg);
    out.curve_max.push_back(r.f_max);
    out.curve_alpha.push_back(r.f_alpha);
    return out;
}

}  // namespace parity
