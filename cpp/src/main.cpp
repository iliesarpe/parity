// PARITY driver: instance generation, the exact greedy allocation, the computable
// diagnostics of sec:guarantees, and exact hitting times via sparse iterative solves.
//
//   parity gen  --family gateway --out inst/g1 [family knobs]
//   parity run  --edges inst/g1.edges --colors inst/g1.colors --budget 200 --out res.json
//   parity run  --family gateway --budget 200 --reference greedy-ht --out res.json
//   parity selftest
//
// `run` emits one JSON object whose per-checkpoint arrays use the same key names as the
// Python pipeline (kvect / averages / maxVec / steadyVec / s_max / s_min / kappa / escape /
// f_alpha), so existing plotting code can read it, plus the new ell-step fields (rho,
// beta_min, beta_max) and the reference curves.
//
// A note that belongs in the output and not only here: `rho` and `kappa` are reported at the
// x actually reached, so they are diagnostics of that point. prop:generalApprox and
// thm:approx quantify over *every* feasible x, so a small measured rho does not certify the
// bound -- it only says the condition is not violated where it was measured.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "diagnostics.hpp"
#include "gen.hpp"
#include "graph.hpp"
#include "hitting.hpp"
#include "parity.hpp"

using namespace parity;

// ---------------------------------------------------------------------------------------
// Tiny argument parser and JSON writer (no dependencies: this has to build with a bare
// compiler on a cluster node).
// ---------------------------------------------------------------------------------------
struct Args {
    std::string cmd;
    std::map<std::string, std::string> kv;
    bool has(const std::string& k) const { return kv.count(k) > 0; }
    std::string str(const std::string& k, const std::string& def = "") const {
        auto it = kv.find(k);
        return it == kv.end() ? def : it->second;
    }
    Idx num(const std::string& k, Idx def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : static_cast<Idx>(std::stoll(it->second));
    }
    double dbl(const std::string& k, double def) const {
        auto it = kv.find(k);
        return it == kv.end() ? def : std::stod(it->second);
    }
    bool flag(const std::string& k) const {
        auto it = kv.find(k);
        return it != kv.end() && (it->second.empty() || it->second == "1" || it->second == "true");
    }
};

static Args parse_args(int argc, char** argv) {
    Args a;
    if (argc < 2) return a;
    a.cmd = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string tok = argv[i];
        if (tok.rfind("--", 0) != 0) throw std::runtime_error("unexpected argument '" + tok + "'");
        std::string key = tok.substr(2);
        std::string val;
        size_t eq = key.find('=');
        if (eq != std::string::npos) {
            val = key.substr(eq + 1);
            key = key.substr(0, eq);
        } else if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
            val = argv[++i];
        }
        a.kv[key] = val;
    }
    return a;
}

struct Json {
    std::ostringstream os;
    bool first = true;
    void key(const std::string& k) {
        if (!first) os << ",";
        first = false;
        os << "\n  \"" << k << "\": ";
    }
    static std::string num(double v) {
        if (std::isinf(v)) return v > 0 ? "\"inf\"" : "\"-inf\"";
        if (std::isnan(v)) return "\"nan\"";
        std::ostringstream s;
        s << std::setprecision(17) << v;
        return s.str();
    }
    void field(const std::string& k, double v) { key(k); os << num(v); }
    void field(const std::string& k, Idx v) { key(k); os << v; }
    void field(const std::string& k, const std::string& v) { key(k); os << "\"" << v << "\""; }
    void field(const std::string& k, bool v) { key(k); os << (v ? "true" : "false"); }
    void array(const std::string& k, const std::vector<double>& v) {
        key(k);
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) os << (i ? ", " : "") << num(v[i]);
        os << "]";
    }
    void array(const std::string& k, const std::vector<Idx>& v) {
        key(k);
        os << "[";
        for (size_t i = 0; i < v.size(); ++i) os << (i ? ", " : "") << v[i];
        os << "]";
    }
    void matrix(const std::string& k, const std::vector<std::vector<double>>& m) {
        key(k);
        os << "[";
        for (size_t r = 0; r < m.size(); ++r) {
            os << (r ? ", " : "") << "[";
            for (size_t i = 0; i < m[r].size(); ++i) os << (i ? ", " : "") << num(m[r][i]);
            os << "]";
        }
        os << "]";
    }
    void edge_array(const std::string& k, const std::vector<std::pair<Node, Node>>& v) {
        key(k);
        os << "[";
        for (size_t i = 0; i < v.size(); ++i)
            os << (i ? ", " : "") << "[" << v[i].first << ", " << v[i].second << "]";
        os << "]";
    }
    std::string dump() const { return "{" + os.str() + "\n}\n"; }
};

static double now_s() {
    using clock = std::chrono::steady_clock;
    static const clock::time_point t0 = clock::now();
    return std::chrono::duration<double>(clock::now() - t0).count();
}

// ---------------------------------------------------------------------------------------
// Option plumbing shared by `gen` and `run`.
// ---------------------------------------------------------------------------------------
static GenParams gen_params(const Args& a) {
    GenParams p;
    p.family = a.str("family", "gateway");
    p.n_near = a.num("n-near", p.n_near);
    p.n_far = a.num("n-far", p.n_far);
    p.nb = a.num("nb", p.nb);
    p.deg_near = a.dbl("deg-near", p.deg_near);
    p.deg_far = a.dbl("deg-far", p.deg_far);
    p.gateway = a.num("gateway", p.gateway);
    // chain: edges from the path endpoint to B, default 1 (the single point of contact)
    p.cross = a.num("cross", (p.family == "chain" || p.family == "decoy") ? 1 : p.cross);
    p.decoys = a.num("decoys", p.decoys);
    p.decoy_at = a.str("decoy-at", p.decoy_at);
    p.len = a.num("len", p.len);
    p.blob = a.num("blob", p.blob);
    p.deg_blob = a.dbl("deg-blob", p.deg_blob);
    p.n_hi = a.num("n-hi", p.n_hi);
    p.n_lo = a.num("n-lo", p.n_lo);
    p.xb_hi = a.num("xb-hi", p.xb_hi);
    p.xb_lo = a.num("xb-lo", p.xb_lo);
    p.bridge = a.num("bridge", p.bridge);
    p.deg_hi = a.dbl("deg-hi", p.deg_hi);
    p.deg_lo = a.dbl("deg-lo", p.deg_lo);
    p.seed = static_cast<uint64_t>(a.num("seed", 0));
    p.directed_drop = a.dbl("directed-drop", 0.0);
    return p;
}

static ImpDist parse_impdist(const std::string& s) {
    if (s == "uniform") return ImpDist::Uniform;
    if (s == "stationary") return ImpDist::Stationary;
    if (s == "degree") return ImpDist::Degree;
    if (s == "triangle") return ImpDist::Triangle;
    throw std::runtime_error("--impdist must be uniform|stationary|degree|triangle");
}

static Solver parse_solver(const std::string& s) {
    if (s == "auto") return Solver::Auto;
    if (s == "cg") return Solver::CG;
    if (s == "bicgstab") return Solver::BiCGSTAB;
    if (s == "fixedpoint") return Solver::FixedPoint;
    if (s == "dense") return Solver::Dense;
    throw std::runtime_error("--solver must be auto|cg|bicgstab|fixedpoint|dense");
}

static CoreMode parse_core(const std::string& s, bool directed, WalkKind walk, ImpDist imp) {
    if (s == "auto") return default_core_mode(directed, walk, imp);
    if (s == "filtered") return CoreMode::Filtered;
    if (s == "component") return CoreMode::LargestComponent;
    if (s == "allred") return CoreMode::AllRed;
    throw std::runtime_error("--core must be auto|filtered|component|allred");
}

static const char* core_name(CoreMode m) {
    switch (m) {
        case CoreMode::Filtered: return "filtered";
        case CoreMode::LargestComponent: return "component";
        case CoreMode::AllRed: return "allred";
    }
    return "?";
}

// The checkpoint grid of evaluation.exact_scores: 0, step, 2*step, ..., K with step = K/checkpoints.
static std::vector<Idx> checkpoint_grid(Idx budget, Idx count) {
    std::vector<Idx> ck;
    Idx step = std::max<Idx>(1, budget / std::max<Idx>(1, count));
    for (Idx v = 0; v <= budget; v += step) ck.push_back(v);
    if (ck.empty() || ck.back() != budget) ck.push_back(budget);
    return ck;
}

// ---------------------------------------------------------------------------------------
static int cmd_gen(const Args& a) {
    GenParams p = gen_params(a);
    std::string desc;
    Instance inst = generate(p, desc);
    std::string out = a.str("out");
    if (out.empty()) throw std::runtime_error("gen needs --out <prefix>");
    write_instance(inst, out, desc);
    EscapeRadius er = escape_radius(inst);
    std::cerr << "wrote " << out << ".edges/.colors: " << desc << "\n"
              << "  n=" << inst.G.n << " arcs=" << inst.G.arcs() << " |R|=" << inst.n_red()
              << " |B|=" << inst.n_blue() << " hor_R=" << er.hor_R
              << " unreachable_red=" << er.unreachable << "\n";
    return 0;
}

static int cmd_run(const Args& a) {
    const bool directed = a.flag("directed");
    Instance inst;
    std::string source, desc;
    if (a.has("family")) {
        GenParams p = gen_params(a);
        if (directed)
            throw std::runtime_error("generated instances are undirected (the paper's main setting); "
                                     "for a directed instance export a real one "
                                     "with tools/export_instance.py --directed");
        inst = generate(p, desc);
        source = "generated: " + desc;
        if (a.has("save-prefix")) write_instance(inst, a.str("save-prefix"), desc);
    } else {
        if (!a.has("edges") || !a.has("colors"))
            throw std::runtime_error("run needs --edges and --colors, or --family to generate");
        inst = read_instance(a.str("edges"), a.str("colors"), directed);
        source = a.str("edges");
        inst.name = a.str("edges");
    }

    ImpDist imp = parse_impdist(a.str("impdist", "uniform"));
    WalkSpec w;
    w.kind = (a.str("walk", "sw") == "ppr") ? WalkKind::PPR : WalkKind::SW;
    if (a.str("walk", "sw") != "sw" && a.str("walk", "sw") != "ppr")
        throw std::runtime_error("--walk must be sw|ppr");
    w.damping = a.dbl("damping", 0.85);
    w.person = static_cast<int>(a.num("person", 3));
    make_personalization(inst, w);

    CoreMode cmode = parse_core(a.str("core", "auto"), inst.G.directed, w.kind, imp);
    double t0 = now_s();
    RedCore core = build_core(inst, w, imp, cmode, static_cast<int>(a.num("pm-iters", 1000)),
                             a.dbl("pm-tol", 1e-14));
    double t_core = now_s() - t0;

    Idx budget = a.num("budget", 0);
    if (budget <= 0) throw std::runtime_error("run needs --budget > 0");
    if (budget > core.capacity_total) {
        std::cerr << "note: budget " << budget << " exceeds total capacity " << core.capacity_total
                  << "; PARITY will stop early (this is the matched-insertion issue of App. H.5)\n";
    }

    t0 = now_s();
    ParityResult par = run_parity(inst, core, budget);
    par.seconds = now_s() - t0;

    // Instance-level quantities (at x = 0, as the theory defines them).
    std::vector<Idx> x0(inst.G.n, 0);
    EscapeRadius er = escape_radius(inst);
    double lambda0 = perron_root(inst, x0, w, static_cast<int>(a.num("perron-iters", 200)));
    Idx ell = a.has("ell") ? a.num("ell", 1) : std::max<Idx>(1, er.hor_R);
    if (er.unreachable > 0 && !a.has("ell")) ell = std::max<Idx>(1, er.hor_R);

    HittingOptions hopt;
    hopt.solver = parse_solver(a.str("solver", "auto"));
    hopt.tol = a.dbl("tol", 1e-10);
    hopt.maxit = static_cast<int>(a.num("maxit", 20000));
    hopt.dense_limit = static_cast<int>(a.num("dense-limit", 3000));
    hopt.drop_unreachable = a.flag("drop-unreachable");
    const std::string hmode = a.str("hitting", "exact");
    if (hmode != "exact" && hmode != "sampled" && hmode != "both" && hmode != "none")
        throw std::runtime_error("--hitting must be exact|sampled|both|none");

    std::vector<Idx> ck = checkpoint_grid(par.inserted, a.num("checkpoints", 10));
    std::vector<Idx> kvect;
    std::vector<double> v_smax, v_smin, v_kappa, v_escape, v_stay;
    std::vector<double> v_rho, v_bmin, v_bmax, v_rho1, v_sand_lo, v_sand_hi;
    std::vector<double> v_avg, v_max, v_alpha, v_iters, v_resid;
    std::vector<double> v_savg, v_smax_ht, v_surv;
    std::vector<double> v_g1, v_g1up, v_gell, v_gellup, v_f1gap;
    std::vector<uint8_t> dead = dead_reds(inst, w);
    std::vector<double> warm;
    double t_hit = 0.0;

    // Monte Carlo (--mc): N uniform-start walks per run, runs with seeds mc-seed + r, the
    // same seeds at every checkpoint. --random-control adds the control allocations of
    // random_allocation, one per control seed, each estimated with the same runs.
    const bool mc = a.flag("mc");
    const Idx mc_runs = a.num("mc-runs", 3);
    const Idx mc_steps_cap = a.num("max-steps", 1000000);
    const uint64_t mc_seed = static_cast<uint64_t>(a.num("mc-seed", 0));
    const Idx mc_n = a.has("mc-n") ? a.num("mc-n", 0)
                                   : static_cast<Idx>(std::ceil(a.dbl("mc-frac", 0.1) *
                                                                static_cast<double>(inst.R.size())));
    const bool ctrl = a.flag("random-control");
    const Idx ctrl_seeds = a.num("control-seeds", 3);
    if (ctrl && !mc) throw std::runtime_error("--random-control needs --mc");
    std::vector<std::vector<int32_t>> ctrl_seq;
    std::vector<std::vector<Idx>> ctrl_x;
    std::vector<size_t> ctrl_placed;
    if (ctrl) {
        for (Idx s = 0; s < ctrl_seeds; ++s) {
            ctrl_seq.push_back(random_allocation(inst, core, par.inserted, static_cast<uint64_t>(s)));
            ctrl_x.emplace_back(core.size(), 0);
            ctrl_placed.push_back(0);
        }
    }
    // [run][checkpoint] for PARITY; [seed * mc_runs + run][checkpoint] for the control
    std::vector<std::vector<double>> mc_avg(static_cast<size_t>(mc_runs)), mc_cut(mc_avg.size()),
        mc_steps(mc_avg.size());
    std::vector<std::vector<double>> cmc_avg(static_cast<size_t>(ctrl ? ctrl_seeds * mc_runs : 0)),
        cmc_cut(cmc_avg.size());
    double t_mc = 0.0;
    auto run_mc = [&](const std::vector<Idx>& xv_eval, std::vector<std::vector<double>>& avg,
                      std::vector<std::vector<double>>* cut, std::vector<std::vector<double>>* steps,
                      size_t row0) {
        for (Idx r = 0; r < mc_runs; ++r) {
            double tm = now_s();
            MCResult m = hitting_mc_uniform(inst, xv_eval, w, mc_n, mc_steps_cap,
                                            mc_seed + static_cast<uint64_t>(r));
            t_mc += now_s() - tm;
            size_t row = row0 + static_cast<size_t>(r);
            avg[row].push_back(m.f_avg);
            if (cut) (*cut)[row].push_back(static_cast<double>(m.cut));
            if (steps) (*steps)[row].push_back(m.steps);
            if (m.cut > 0)
                std::cerr << "warning: " << m.cut << " of " << m.samples << " walks cut at "
                          << mc_steps_cap << " steps (run " << r << "): lower estimate\n";
        }
    };

    std::vector<Idx> x(core.size(), 0);
    size_t placed = 0;
    for (Idx num : ck) {
        while (placed < par.edges.size() && static_cast<Idx>(placed) < num) {
            int32_t slot = core.slot[par.edges[placed].first];
            if (slot >= 0) x[static_cast<size_t>(slot)] += 1;
            ++placed;
        }
        std::vector<Idx> xv = x_by_node(inst.G, core, x);
        OneStep os = one_step_stats(core, x, w);
        EllStep es = ell_step_stats(inst, xv, w, ell, os.phi);
        EllStep es1 = ell_step_stats(inst, xv, w, 1, os.phi);
        kvect.push_back(num);
        v_smax.push_back(os.s_max);
        v_smin.push_back(os.s_min);
        v_kappa.push_back(os.kappa);
        v_stay.push_back(os.stay_objective);
        v_escape.push_back(os.phi);
        v_rho.push_back(es.rho);
        v_bmin.push_back(es.beta_min);
        v_bmax.push_back(es.beta_max);
        v_sand_lo.push_back(es.sandwich_lo);
        v_sand_hi.push_back(es.sandwich_hi);
        v_rho1.push_back(es1.rho);
        InstFactor fac = inst_factors(inst, core, xv, w, ell);
        v_g1.push_back(fac.gamma1);
        v_g1up.push_back(fac.gamma1_upper);
        v_gell.push_back(fac.gamma_ell);
        v_gellup.push_back(fac.gamma_ell_upper);
        v_f1gap.push_back(std::fabs(fac.f1 - os.stay_objective));
        if (hmode == "exact" || hmode == "both") {
            double th = now_s();
            HittingResult hr = hitting_exact(inst, core, xv, w, hopt, &dead, &warm);
            t_hit += now_s() - th;
            v_avg.push_back(hr.f_avg);
            v_max.push_back(hr.f_max);
            v_alpha.push_back(hr.f_alpha);
            v_iters.push_back(static_cast<double>(hr.iters));
            v_resid.push_back(hr.residual);
            if (!hr.converged)
                std::cerr << "warning: solver did not reach --tol at k=" << num
                          << " (residual " << hr.residual << ", solver " << hr.solver_used << ")\n";
        }
        if (hmode == "sampled" || hmode == "both") {
            SampledResult sr = hitting_sampled(inst, xv, w, a.num("walks", 1000),
                                               a.num("max-steps", 100000),
                                               static_cast<uint64_t>(a.num("seed", 0)) + 12345,
                                               static_cast<int>(a.num("threads", 1)));
            v_savg.push_back(sr.f_avg);
            v_smax_ht.push_back(sr.f_max);
            v_surv.push_back(sr.max_survival);
        }
        if (mc) {
            run_mc(xv, mc_avg, &mc_cut, &mc_steps, 0);
            for (size_t s = 0; s < ctrl_seq.size(); ++s) {
                while (ctrl_placed[s] < ctrl_seq[s].size() && static_cast<Idx>(ctrl_placed[s]) < num)
                    ctrl_x[s][static_cast<size_t>(ctrl_seq[s][ctrl_placed[s]++])] += 1;
                run_mc(x_by_node(inst.G, core, ctrl_x[s]), cmc_avg, &cmc_cut, nullptr,
                       s * static_cast<size_t>(mc_runs));
            }
            std::cerr << "  k=" << num << "  f_Avg MC:";
            for (Idx r = 0; r < mc_runs; ++r) std::cerr << " " << mc_avg[static_cast<size_t>(r)].back();
            if (ctrl) std::cerr << "   control (seed 0, run 0): " << cmc_avg[0].back();
            std::cerr << "\n";
        }
    }

    // Reference solution, so the ratio is to something defensible.
    const std::string refmode = a.str("reference", "none");
    ReferenceResult ref;
    bool have_ref = false;
    RefObjective robj = RefObjective::Avg;
    {
        std::string ro = a.str("ref-objective", "avg");
        if (ro == "avg") robj = RefObjective::Avg;
        else if (ro == "max") robj = RefObjective::Max;
        else if (ro == "alpha") robj = RefObjective::Alpha;
        else throw std::runtime_error("--ref-objective must be avg|max|alpha");
    }
    double t_ref = 0.0;
    if (refmode == "greedy-ht") {
        double tr = now_s();
        ref = greedy_hitting(inst, core, w, par.inserted, ck, robj, hopt);
        t_ref = now_s() - tr;
        have_ref = true;
    } else if (refmode == "brute") {
        double tr = now_s();
        ref = brute_force(inst, core, w, par.inserted, robj, hopt, a.num("max-evals", 200000));
        t_ref = now_s() - tr;
        have_ref = true;
    } else if (refmode != "none") {
        throw std::runtime_error("--reference must be none|greedy-ht|brute");
    }

    // Per-node quantities. These are what make the failure legible rather than merely
    // measured: which red nodes each solution spends its budget on, and each node's hitting
    // time before and after. The blue endpoint is irrelevant (obs:blue-does-not-matter), so
    // the allocation *vector* -- not an edge list -- is the object to report and to draw.
    std::vector<double> x_parity(core.size(), 0.0), x_ref(core.size(), 0.0);
    for (size_t k = 0; k < core.size(); ++k) x_parity[k] = static_cast<double>(par.x[k]);
    if (have_ref && ref.x.size() == core.size())
        for (size_t k = 0; k < core.size(); ++k) x_ref[k] = static_cast<double>(ref.x[k]);
    std::vector<double> h_base, h_par, h_ref_v;
    if (hmode == "exact" || hmode == "both") {
        std::vector<Idx> zero(inst.G.n, 0);
        h_base = hitting_exact(inst, core, zero, w, hopt, &dead, nullptr).h;
        h_par = hitting_exact(inst, core, x_by_node(inst.G, core, par.x), w, hopt, &dead, nullptr).h;
        if (have_ref && ref.x.size() == core.size())
            h_ref_v = hitting_exact(inst, core, x_by_node(inst.G, core, ref.x), w, hopt, &dead,
                                    nullptr).h;
    }

    Json j;
    j.field("algo", std::string("PARITY-cpp"));
    j.field("instance", inst.name.empty() ? source : inst.name);
    j.field("source", source);
    j.field("directed", inst.G.directed);
    j.field("impdist", a.str("impdist", "uniform"));
    j.field("walk", a.str("walk", "sw"));
    j.field("damping", w.kind == WalkKind::PPR ? w.damping : 1.0);
    j.field("person", static_cast<Idx>(w.person));
    j.field("persRmass", w.persRmass);
    j.field("core_mode", std::string(core_name(core.mode)));
    j.field("n", static_cast<Idx>(inst.G.n));
    j.field("arcs", inst.G.arcs());
    j.field("n_red", inst.n_red());
    j.field("n_blue", inst.n_blue());
    j.field("core_size", static_cast<Idx>(core.size()));
    j.field("core_components", static_cast<Idx>(core.n_components));
    j.field("dropped_isolated", core.dropped_isolated);
    j.field("dropped_saturated", core.dropped_saturated);
    j.field("capacity_total", core.capacity_total);
    j.field("hor_R", er.hor_R);
    j.field("unreachable_red", er.unreachable);
    j.field("lambda0", lambda0);
    j.field("ell", ell);
    j.field("budget", budget);
    j.field("inserted", par.inserted);
    j.field("capacity_bound", par.budget_exhausted_capacity);
    j.array("kvect", kvect);
    j.array("s_max", v_smax);
    j.array("s_min", v_smin);
    j.array("kappa", v_kappa);
    j.array("f_alpha", v_stay);     // sum alpha_i stay_i, as python/evaluation.py names it
    j.array("escape", v_escape);    // Phi_alpha, the objective PARITY maximises
    j.array("rho", v_rho);
    j.array("rho_1step", v_rho1);
    j.array("beta_min", v_bmin);
    j.array("beta_max", v_bmax);
    j.array("sandwich_lo", v_sand_lo);
    j.array("sandwich_hi", v_sand_hi);
    if (!v_avg.empty()) {
        j.array("averages", v_avg);      // f_Avg
        j.array("maxVec", v_max);        // f_Max
        j.array("steadyVec", v_alpha);   // sum alpha_i h_i
        j.array("solver_iters", v_iters);
        j.array("solver_residual", v_resid);
        j.field("solver", a.str("solver", "auto"));
    }
    if (!v_savg.empty()) {
        j.array("averages_sampled", v_savg);
        j.array("maxVec_sampled", v_smax_ht);
        j.array("survival_sampled", v_surv);
        j.field("walks", a.num("walks", 1000));
        j.field("max_steps", a.num("max-steps", 100000));
    }
    if (mc) {
        j.field("mc_samples", mc_n);
        j.field("mc_runs", mc_runs);
        j.field("mc_seed", static_cast<Idx>(mc_seed));
        j.field("max_steps", mc_steps_cap);
        j.matrix("mc_averages", mc_avg);     // [run][checkpoint]
        j.matrix("mc_cut", mc_cut);          // walks cut at max_steps, [run][checkpoint]
        j.matrix("mc_steps", mc_steps);      // total simulated steps, [run][checkpoint]
        j.field("seconds_mc", t_mc);
        if (ctrl) {
            j.field("control_seeds", ctrl_seeds);
            j.matrix("control_mc_averages", cmc_avg);  // [seed * mc_runs + run][checkpoint]
            j.matrix("control_mc_cut", cmc_cut);
        }
    }
    if (have_ref) {
        j.field("reference", refmode);
        j.field("ref_objective", a.str("ref-objective", "avg"));
        j.array("ref_kvect", ref.kvect);
        j.array("ref_averages", ref.curve_avg);
        j.array("ref_maxVec", ref.curve_max);
        j.array("ref_steadyVec", ref.curve_alpha);
        j.field("ref_evaluations", ref.evaluations);
        j.field("ref_seconds", t_ref);
        // The observed ratio: PARITY's realised hitting time over the reference's, at each
        // matched insertion count. This is the "observed approximation quality" to put beside
        // kappa^2 and ell*rho^2.
        if (!v_avg.empty() && ref.curve_avg.size() == v_avg.size()) {
            std::vector<double> ratio_avg, ratio_max;
            for (size_t i = 0; i < v_avg.size(); ++i) {
                ratio_avg.push_back(ref.curve_avg[i] > 0.0 ? v_avg[i] / ref.curve_avg[i] : kInf);
                ratio_max.push_back(ref.curve_max[i] > 0.0 ? v_max[i] / ref.curve_max[i] : kInf);
            }
            j.array("ratio_avg", ratio_avg);
            j.array("ratio_max", ratio_max);
        }
    }
    std::vector<double> bound_kappa2, bound_ellrho2;
    for (size_t i = 0; i < kvect.size(); ++i) {
        bound_kappa2.push_back(v_kappa[i] * v_kappa[i]);
        bound_ellrho2.push_back(static_cast<double>(ell) * v_rho[i] * v_rho[i]);
    }
    j.array("bound_kappa2", bound_kappa2);
    j.array("bound_ell_rho2", bound_ellrho2);
    // cor:oneSided / cor:oneSidedEll: certified instance-dependent factors at PARITY's own
    // solution (each checkpoint is an exact minimiser of f1 for its budget, lemma:greedy).
    j.array("gamma_1", v_g1);                   // Cor 5.4 factor; inf when s_max = 1
    j.array("gamma_1_upper", v_g1up);           // 1/(1 - s_max^2)
    j.array("gamma_ell", v_gell);               // general-escape factor at ell (= hor_R by default)
    j.array("gamma_ell_upper", v_gellup);       // ell/(1 - s^(ell)_max)
    j.array("f1_core_gap", v_f1gap);            // |f1 over R - PARITY's objective|; 0 if core = R
    j.field("seconds_parity", par.seconds);
    j.field("seconds_core", t_core);
    j.field("seconds_hitting", t_hit);
    // Node-level arrays. core_nodes/red_nodes carry the node ids, so every other per-node
    // array is read positionally against one of them.
    {
        std::vector<Idx> cn(core.nodes.begin(), core.nodes.end());
        std::vector<Idx> rn(inst.R.begin(), inst.R.end());
        j.array("core_nodes", cn);
        j.array("x_parity", x_parity);
        if (have_ref) j.array("x_ref", x_ref);
        j.array("red_nodes", rn);
        std::vector<Idx> dist_R;
        {
            Graph rev = reverse_graph(inst.G);
            std::vector<Idx> dist = dist_to_blue(rev, inst.is_red);
            for (Node i : inst.R) dist_R.push_back(dist[i]);
        }
        j.array("dist_to_B", dist_R);
        std::vector<Idx> degG_R, degR_R;
        for (Node i : inst.R) {
            degG_R.push_back(inst.G.outdeg(i));
            Idx dr = 0;
            for (const Node* p = inst.G.nbr_begin(i); p != inst.G.nbr_end(i); ++p)
                if (inst.is_red[*p]) ++dr;
            degR_R.push_back(dr);
        }
        j.array("deg_G", degG_R);
        j.array("deg_R", degR_R);
        if (!h_base.empty()) {
            j.array("h_base", h_base);
            j.array("h_parity", h_par);
            if (!h_ref_v.empty()) j.array("h_ref", h_ref_v);
        }
    }
    j.field("note", std::string("kappa/rho are measured at the reported x; thm:approx and "
                                "prop:generalApprox quantify over all feasible x, so these are "
                                "diagnostics, not certificates"));
    if (a.flag("edges-out")) j.edge_array("edgeAdditions", par.edges);

    std::string out = a.str("out");
    if (out.empty() || out == "-") {
        std::cout << j.dump();
    } else {
        std::ofstream of(out);
        if (!of) throw std::runtime_error("cannot write " + out);
        of << j.dump();
    }

    std::cerr << "PARITY on " << (inst.name.empty() ? source : inst.name) << ": n=" << inst.G.n
              << " |R|=" << inst.n_red() << " core=" << core.size() << " inserted=" << par.inserted
              << " in " << par.seconds << "s; hor_R=" << er.hor_R << " lambda0=" << lambda0 << "\n";
    if (!v_escape.empty())
        std::cerr << "  Phi_alpha: " << v_escape.front() << " -> " << v_escape.back()
                  << "   kappa: " << v_kappa.front() << " -> " << v_kappa.back() << "   rho(ell="
                  << ell << "): " << v_rho.front() << " -> " << v_rho.back() << "\n";
    if (!v_avg.empty())
        std::cerr << "  f_Avg: " << v_avg.front() << " -> " << v_avg.back() << "   f_Max: "
                  << v_max.front() << " -> " << v_max.back() << "   (" << t_hit << "s of solves)\n";
    if (have_ref && !v_avg.empty())
        std::cerr << "  reference " << refmode << ": f_Avg " << ref.curve_avg.front() << " -> "
                  << ref.curve_avg.back() << "   ratio at full budget: "
                  << (ref.curve_avg.back() > 0 ? v_avg.back() / ref.curve_avg.back() : kInf) << "\n";
    return 0;
}

// ---------------------------------------------------------------------------------------
// selftest: checks the port against the paper's own statements rather than against another
// implementation, so it runs anywhere with no data and no Python.
// ---------------------------------------------------------------------------------------
static bool close_rel(double a, double b, double tol) {
    if (std::isinf(a) && std::isinf(b)) return true;
    double scale = std::max({1.0, std::fabs(a), std::fabs(b)});
    return std::fabs(a - b) / scale <= tol;
}

// Exhaustive maximisation of Phi_alpha over {0 <= x <= c, |x|_1 <= b}: the claim of
// Lemma 4.4 is that the greedy allocation attains this.
static double brute_phi(const RedCore& core, const WalkSpec& w, Idx b) {
    std::vector<Idx> x(core.size(), 0);
    double best = -1.0;
    std::function<void(size_t, Idx)> rec = [&](size_t k, Idx left) {
        if (k == core.size()) {
            best = std::max(best, one_step_stats(core, x, w).phi);
            return;
        }
        Idx hi = std::min(core.cap[k], left);
        for (Idx v = 0; v <= hi; ++v) {
            x[k] = v;
            rec(k + 1, left - v);
        }
        x[k] = 0;
    };
    rec(0, b);
    return best;
}

static int cmd_selftest(const Args& a) {
    int failures = 0;
    auto check = [&](bool ok, const std::string& what) {
        std::cout << (ok ? "  ok   " : "  FAIL ") << what << "\n";
        if (!ok) ++failures;
    };

    const Idx trials = a.num("trials", 12);
    for (Idx t = 0; t < trials; ++t) {
        GenParams p;
        const char* fams[] = {"gateway", "chain", "twoscale"};
        p.family = fams[t % 3];
        p.seed = static_cast<uint64_t>(1000 + t);
        // Small instances, so the dense solve and the exhaustive search stay feasible.
        p.n_near = 8; p.n_far = 8; p.nb = 4; p.deg_near = 2.5; p.deg_far = 4.0; p.cross = 2;
        p.len = 6; p.blob = 4; p.deg_blob = 3.0;
        p.n_hi = 6; p.n_lo = 6; p.deg_hi = 2.5; p.deg_lo = 4.0; p.xb_hi = 2; p.xb_lo = 1;
        p.bridge = 2;
        std::string desc;
        Instance inst = generate(p, desc);
        const std::string tag = "[" + std::to_string(t) + " " + desc.substr(0, 28) + "]";

        for (int wk = 0; wk < 2; ++wk) {
            WalkSpec w;
            w.kind = wk == 0 ? WalkKind::SW : WalkKind::PPR;
            w.damping = 0.85;
            w.person = 3;
            make_personalization(inst, w);
            ImpDist imp = (t % 2) ? ImpDist::Uniform : ImpDist::Degree;
            RedCore core;
            try {
                core = build_core(inst, w, imp, default_core_mode(inst.G.directed, w.kind, imp));
            } catch (const std::exception&) {
                continue;  // degenerate draw: no core to optimise
            }
            const Idx b = std::min<Idx>(4, core.capacity_total);
            if (b == 0) continue;

            // 1. lemma:greedy (Lemma 4.4): the greedy allocation is exactly optimal for Phi_alpha.
            ParityResult par = run_parity(inst, core, b);
            double phi_greedy = one_step_stats(core, par.x, w).phi;
            double phi_best = brute_phi(core, w, b);
            check(close_rel(phi_greedy, phi_best, 1e-12),
                  tag + " greedy Phi == exhaustive optimum (" + std::to_string(phi_greedy) + " vs " +
                      std::to_string(phi_best) + ")");

            std::vector<Idx> xv = x_by_node(inst.G, core, par.x);
            HittingOptions hopt;
            hopt.tol = 1e-12;
            hopt.drop_unreachable = true;

            // 2. The iterative solvers agree with a dense factorisation.
            HittingOptions dopt = hopt;
            dopt.solver = Solver::Dense;
            HittingResult hd = hitting_exact(inst, core, xv, w, dopt);
            HittingResult hi = hitting_exact(inst, core, xv, w, hopt);
            HittingOptions fopt = hopt;
            fopt.solver = Solver::FixedPoint;
            fopt.maxit = 2000000;
            HittingResult hf = hitting_exact(inst, core, xv, w, fopt);
            check(close_rel(hd.f_avg, hi.f_avg, 1e-7),
                  tag + " iterative f_Avg == dense (" + std::to_string(hi.f_avg) + " vs " +
                      std::to_string(hd.f_avg) + ", " + hi.solver_used + ")");
            check(close_rel(hd.f_avg, hf.f_avg, 1e-5),
                  tag + " fixed-point f_Avg == dense (" + std::to_string(hf.f_avg) + ")");

            // 3. lemma:sandwich, the one-step bound 1/kappa <= f_alpha * Phi_alpha <= kappa,
            //    which only holds in the direct escape regime s_max < 1.
            OneStep os = one_step_stats(core, par.x, w);
            if (os.s_max < 1.0 && std::isfinite(hd.f_alpha) && hd.n_dead == 0) {
                double prod = hd.f_alpha * os.phi;
                check(prod >= 1.0 / os.kappa - 1e-9 && prod <= os.kappa + 1e-9,
                      tag + " one-step sandwich 1/kappa <= f_alpha*Phi <= kappa (" +
                          std::to_string(prod) + ", kappa=" + std::to_string(os.kappa) + ")");
            }

            // 4. lemma:sandwichEll for ell >= hor_R: 1/beta_max <= f_alpha <= ell/beta_min.
            EscapeRadius er = escape_radius(inst);
            if (er.unreachable == 0 && std::isfinite(hd.f_alpha)) {
                EllStep es = ell_step_stats(inst, xv, w, std::max<Idx>(1, er.hor_R), os.phi);
                check(hd.f_alpha >= es.sandwich_lo - 1e-9 && hd.f_alpha <= es.sandwich_hi + 1e-9,
                      tag + " ell-step sandwich [" + std::to_string(es.sandwich_lo) + ", " +
                          std::to_string(es.sandwich_hi) + "] contains f_alpha=" +
                          std::to_string(hd.f_alpha));
            }

            // 4b. cor:oneSided and cor:oneSidedEll: the instance factors computed at x* bound
            //     the true ratio f_alpha(x*)/f_alpha(x_opt), with x_opt from exhaustive search.
            //     Also gamma <= its closed-form upper bound, and gamma_1 == gamma_ell at ell=1.
            if (er.unreachable == 0 && std::isfinite(hd.f_alpha) && hd.n_dead == 0) {
                ReferenceResult opt = brute_force(inst, core, w, b, RefObjective::Alpha, dopt, 1000000);
                const double fopt = opt.curve_alpha.back();
                const double ratio = hd.f_alpha / fopt;
                const Idx ellR = std::max<Idx>(1, er.hor_R);
                for (Idx ell : {Idx(1), ellR, ellR + 2}) {
                    InstFactor fac = inst_factors(inst, core, xv, w, ell);
                    const double g = ell == 1 ? fac.gamma1 : fac.gamma_ell;
                    const double gu = ell == 1 ? fac.gamma1_upper : fac.gamma_ell_upper;
                    if (!std::isfinite(g)) continue;  // s^(ell)_max = 1: no claim to check
                    check(ratio <= g * (1 + 1e-9) && g <= gu * (1 + 1e-9) && g >= 1.0 - 1e-12,
                          tag + " cor 5.4 and general-escape analogue at ell=" + std::to_string(ell) + ": 1 <= ratio " +
                              std::to_string(ratio) + " <= gamma " + std::to_string(g) +
                              " <= upper " + std::to_string(gu));
                    if (ell == 1)
                        check(close_rel(fac.gamma1, fac.gamma_ell, 1e-12),
                              tag + " gamma_ell at ell=1 equals gamma_1");
                }
            }

            // 5. The walk sampler agrees with the solver (loose: it is a Monte Carlo estimate
            //    and it is truncated, so only its survival-free case is comparable).
            if (hd.n_dead == 0 && std::isfinite(hd.f_avg)) {
                SampledResult sr = hitting_sampled(inst, xv, w, 20000, 200000, 7 + t, 2);
                bool ok = sr.max_survival == 0.0 &&
                          std::fabs(sr.f_avg - hd.f_avg) <= 0.15 * std::max(1.0, hd.f_avg);
                check(ok, tag + " sampled f_Avg ~= exact (" + std::to_string(sr.f_avg) + " vs " +
                              std::to_string(hd.f_avg) + ", survival " +
                              std::to_string(sr.max_survival) + ")");
                // 5b. The uniform-start estimator (f_Avg averages over all of R).
                MCResult mr = hitting_mc_uniform(inst, xv, w, 200000, 1000000, 11 + t);
                check(mr.cut == 0 && std::fabs(mr.f_avg - hd.f_avg) <= 0.05 * std::max(1.0, hd.f_avg),
                      tag + " uniform-start MC f_Avg ~= exact (" + std::to_string(mr.f_avg) + " vs " +
                          std::to_string(hd.f_avg) + ", cut " + std::to_string(mr.cut) + ")");
            }

            // 5c. The random control at full capacity: only non-existing, distinct edges from core
            //     nodes to B, and every c_i filled exactly.
            {
                std::vector<std::pair<Node, Node>> pairs;
                std::vector<int32_t> seq =
                    random_allocation(inst, core, core.capacity_total, 5 + static_cast<uint64_t>(t), &pairs);
                std::vector<Idx> used(core.size(), 0);
                for (int32_t k : seq) ++used[static_cast<size_t>(k)];
                bool ok = static_cast<Idx>(seq.size()) == core.capacity_total && pairs.size() == seq.size();
                for (size_t k = 0; k < core.size(); ++k) ok = ok && used[k] == core.cap[k];
                for (size_t e = 0; e < pairs.size() && ok; ++e)
                    ok = !inst.G.has_arc(pairs[e].first, pairs[e].second) && !inst.is_red[pairs[e].second] &&
                         core.nodes[static_cast<size_t>(seq[e])] == pairs[e].first;
                std::sort(pairs.begin(), pairs.end());
                ok = ok && std::adjacent_find(pairs.begin(), pairs.end()) == pairs.end();
                check(ok, tag + " random control: distinct non-existing edges, fills every c_i");
            }
        }
    }

    // 6. A property the whole port depends on (obs:blue-does-not-matter): the hitting times
    //    depend on the *counts* x only, not on which blue endpoints PARITY happened to pick.
    {
        GenParams p;
        p.family = "twoscale";
        p.n_hi = 10; p.n_lo = 10; p.nb = 6; p.deg_hi = 3; p.deg_lo = 5; p.xb_hi = 2; p.xb_lo = 1;
        p.seed = 99;
        std::string desc;
        Instance inst = generate(p, desc);
        WalkSpec w;
        make_personalization(inst, w);
        RedCore core = build_core(inst, w, ImpDist::Uniform, CoreMode::Filtered);
        ParityResult par = run_parity(inst, core, 6);
        std::vector<Idx> xv = x_by_node(inst.G, core, par.x);
        HittingOptions hopt;
        hopt.tol = 1e-12;
        HittingResult h1 = hitting_exact(inst, core, xv, w, hopt);
        // Re-evaluate with the same counts but materialised edges to *other* blue nodes.
        std::vector<std::pair<Node, Node>> edges;
        for (Node u = 0; u < inst.G.n; ++u)
            for (const Node* q = inst.G.nbr_begin(u); q != inst.G.nbr_end(u); ++q)
                if (u < *q) edges.emplace_back(u, *q);
        Instance inst2 = inst;
        for (size_t k = 0; k < core.size(); ++k) {
            Idx left = par.x[k];
            for (auto it = inst.B.rbegin(); it != inst.B.rend() && left > 0; ++it)
                if (!inst.G.has_arc(core.nodes[k], *it)) {
                    edges.emplace_back(core.nodes[k], *it);
                    --left;
                }
        }
        inst2.G = build_graph(inst.G.n, edges, false);
        std::vector<Idx> zero(inst.G.n, 0);
        RedCore core2 = build_core(inst2, w, ImpDist::Uniform, CoreMode::Filtered);
        HittingResult h2 = hitting_exact(inst2, core2, zero, w, hopt);
        check(close_rel(h1.f_avg, h2.f_avg, 1e-7),
              "blue endpoint is irrelevant: x-vector f_Avg == materialised-edge f_Avg (" +
                  std::to_string(h1.f_avg) + " vs " + std::to_string(h2.f_avg) + ")");
    }

    std::cout << (failures ? "FAILED: " : "all checks passed (")
              << (failures ? std::to_string(failures) + " check(s)" : std::string("0 failures"))
              << (failures ? "\n" : ")\n");
    return failures == 0 ? 0 : 1;
}

static void usage() {
    std::cerr <<
        "usage:\n"
        "  parity gen  --family gateway|chain|twoscale|decoy --out PREFIX [knobs]\n"
        "              decoy: --decoys K --decoy-at hub|blob --blob S --deg-blob D --cross C --nb NB --seed S\n"
        "  parity run  (--edges F --colors F | --family F [gen knobs]) --budget B [options]\n"
        "  parity selftest [--trials N]\n"
        "\nrun options:\n"
        "  --directed                 read/treat the instance as directed\n"
        "  --impdist uniform|stationary|degree|triangle   objective weighting alpha (default uniform)\n"
        "  --walk sw|ppr [--damping G] [--person 0|1|2|3]  walk model (default sw)\n"
        "  --core auto|filtered|component|allred          red core (default auto, mirrors python/parity.py)\n"
        "  --checkpoints N            evaluation points along the insertion sequence (default 10)\n"
        "  --ell N                    horizon for the ell-step diagnostics (default hor_R)\n"
        "  --hitting exact|sampled|both|none              (default exact)\n"
        "  --solver auto|cg|bicgstab|fixedpoint|dense --tol T --maxit N\n"
        "  --walks N --max-steps N --threads N            walk-sampling estimator\n"
        "  --mc [--mc-frac F | --mc-n N] [--mc-runs R] [--mc-seed S] [--max-steps L]\n"
        "                             uniform-start estimate of f_Avg (default F=0.1, R=3, L=1e6)\n"
        "  --random-control [--control-seeds C]          random allocation control, needs --mc\n"
        "  --reference none|greedy-ht|brute --ref-objective avg|max|alpha\n"
        "  --drop-unreachable         average over reds that can reach B instead of reporting inf\n"
        "  --edges-out                include the full insertion sequence in the JSON\n"
        "  --out FILE                 JSON output (default stdout)\n";
}

int main(int argc, char** argv) {
    try {
        Args a = parse_args(argc, argv);
        if (a.cmd == "gen") return cmd_gen(a);
        if (a.cmd == "run") return cmd_run(a);
        if (a.cmd == "selftest") return cmd_selftest(a);
        usage();
        return a.cmd.empty() ? 1 : (a.cmd == "-h" || a.cmd == "--help" ? 0 : 1);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
}
