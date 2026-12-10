"""Certified approximation factors at the solutions of PARITY, for increasing budget, on every
dataset of Table 2: varrho_alpha(x*) of the one-step analysis (cor:oneSided) and
varrho^(ell)_alpha(x*), ell = hor_R, of the ell-step analysis (cor:oneSidedEll).
Reads the results of cpp/experiments/factors (benchmark datasets) and
cpp/experiments/large_hitting_time (large graphs).
Writes [out.pdf] (one panel per dataset) and legend-factors.pdf next to it.
Usage, from the root of the repository: python3 cpp/tools/plot_factors.py [out.pdf]
(default results/paper/figures/factors/factors.pdf)"""
import glob, json, math, os, sys

FIG = sys.argv[1] if len(sys.argv) > 1 else "results/paper/figures/factors/factors.pdf"

# (result file, panel title); the order of Table 2
DATASETS = [("results/raw/factors/guns.json", r"\texttt{Guns}"),
            ("results/raw/factors/math_tech.json", r"\texttt{Math}"),
            ("results/raw/factors/tech_mil.json", r"\texttt{Tech}"),
            ("results/raw/factors/abortion.json", r"\texttt{Abortion}"),
            ("results/raw/factors/polblogs.json", r"\texttt{PolBlog}"),
            ("results/raw/factors/sociology.json", r"\texttt{Sociology}"),
            ("results/raw/large_hitting_time/sbr-rnd_*.json", r"\texttt{S-br-\textsc{rnd}}"),
            ("results/raw/large_hitting_time/sbr-met_*.json", r"\texttt{S-br-\textsc{met}}"),
            ("results/raw/large_hitting_time/twitter_*.json", r"\texttt{Twitter-\textsc{rnd}}"),
            ("results/raw/large_hitting_time/gplus_*.json", r"\texttt{Gplus-\textsc{rnd}}")]
LABELS = {"gamma_1": r"$\varrho_{\bm\alpha}(\bm x^*)$, Cor.~5.4",
          "gamma_ell": r"$\varrho^{(\ell)}_{\bm\alpha}(\bm x^*)$, Cor.~5.7"}


def load(pattern):
    """Latest file matching the pattern (one file per run of large_hitting_time)."""
    return json.load(open(sorted(glob.glob(pattern))[-1]))


def finite(v):  # the JSON writes inf as the string "inf"; matplotlib skips NaN points
    return [x if isinstance(x, (int, float)) and math.isfinite(x) else float("nan") for x in v]


import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

plt.rc("text", usetex=True)
plt.rc("font", family="serif")
plt.rc("text.latex", preamble=r"\RequirePackage[T1]{fontenc} \RequirePackage[tt=false, "
       r"type1=true]{libertine} \RequirePackage[varqu]{zi4} \RequirePackage[libertine]{newtxmath}"
       r" \RequirePackage{bm}")
colors = plt.get_cmap("tab10").colors
style = {"gamma_1": dict(color=colors[0], marker="o"), "gamma_ell": dict(color=colors[1], marker="s")}

ncol = 5
fig, axs = plt.subplots(2, ncol, figsize=(2.6 * ncol, 4.6))
for ax, (pattern, title) in zip(axs.flat, DATASETS):
    g = load(pattern)
    big = g["kvect"][-1] >= 10000
    b = [k / 1000 for k in g["kvect"]] if big else g["kvect"]
    assert g["ell"] == max(1, g["hor_R"]), pattern
    print(f"{title}: hor_R={g['hor_R']} b_max={g['kvect'][-1]} "
          f"gamma_1={finite(g['gamma_1'])[-1]:.3f} gamma_ell={finite(g['gamma_ell'])[-1]:.3f}")
    for key in ("gamma_1", "gamma_ell"):
        ax.plot(b, finite(g[key]), label=LABELS[key], markerfacecolor="none", markersize=4,
                **style[key])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    lo, hi = ax.get_ylim()  # less than a decade or so: label the minor ticks 2, 3, 5 as well
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda y, _: f"{y:g}" if round(y / 10 ** math.floor(math.log10(y)), 6) in (2, 3, 5) else "")
                                 if hi / lo < 30 else NullFormatter())
    ax.set_title(title + rf" ($\ell={g['ell']}$)", fontsize=12)
    ax.set_xlabel(r"Link insertions ($b\cdot 10^{-3}$)" if big else r"Link insertions ($b$)",
                  fontsize=10)
    ax.grid(linestyle="--", alpha=0.7)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
for row in axs:
    row[0].set_ylabel("Approximation factor", fontsize=11)
fig.tight_layout()
os.makedirs(os.path.dirname(FIG) or ".", exist_ok=True)
fig.savefig(FIG, bbox_inches="tight")

handles = axs.flat[0].get_legend_handles_labels()
legend = fig.legend(*handles, ncol=2, frameon=False)
fig.canvas.draw()
bb = legend.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
lfig, lax = plt.subplots(figsize=(bb.width, bb.height))
lax.legend(*handles, ncol=2, frameon=False, loc="center")
lax.axis("off")
lfig.savefig(os.path.join(os.path.dirname(FIG) or ".", "legend-factors.pdf"), bbox_inches="tight")
print(f"wrote {FIG}")
