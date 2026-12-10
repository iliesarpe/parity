"""Common style of the figures: one color, marker and label per method, the same in every
figure, with PARITY first; LaTeX text in Libertine, as in the paper."""
import os

import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.environ.get("PARITY_RAW_DIR", os.path.join(REPO, "results", "raw"))
FIGURES_DIR = os.environ.get("PARITY_FIGURES_DIR", os.path.join(REPO, "results", "paper", "figures"))
TABLES_DIR = os.environ.get("PARITY_TABLES_DIR", os.path.join(REPO, "results", "paper", "tables"))

LATEX_PREAMBLE = (r'\RequirePackage[T1]{fontenc} \RequirePackage[tt=false, type1=true]{libertine} '
                  r'\RequirePackage[varqu]{zi4} \RequirePackage[libertine]{newtxmath}')

# Keys of the methods in the result files, in the order of every legend.
ALGO_ORDER = ["opt", "opt-stationary", "greedy", "reppublik", "rov", "baseline", "rc", "wrc"]

ALG_NAMES = {
    "opt": "$\\mathsf{PARITY}$",
    "opt-stationary": "$\\mathsf{PARITY}_{\\pi}$",
    "greedy": "$\\mathsf{Greedy+}$",
    "reppublik": "$\\mathsf{RepBubLik}$",
    "rov": "$\\mathsf{ROV}$",
    "baseline": "$\\mathsf{PR}$",
    "rc": "$\\mathsf{N\\text{-}RCN}$",
    "wrc": "$\\mathsf{N\\text{-}RWCN}$",
}

MARKERS = ['o', 'v', '^', 's', 'D', 'P', 'X', '*', 'p', '<', 'h', 'd', 'H', '>', '1', '2', '3', '4', '8', '+', 'x', ',', '|', '_']

_palette = sns.color_palette("viridis", n_colors=len(ALGO_ORDER))
ALGO_COLOR = {algo: _palette[i] for i, algo in enumerate(ALGO_ORDER)}
ALGO_MARKER = {algo: MARKERS[i % len(MARKERS)] for i, algo in enumerate(ALGO_ORDER)}


def use_paper_style(serif=False):
    sns.set()
    sns.set_theme()
    sns.set_style("whitegrid")
    plt.rc('text', usetex=True)
    if serif:
        plt.rc('font', family='serif')
    plt.rc('text.latex', preamble=LATEX_PREAMBLE)


def style_for(algo_name):
    """(color, marker, label) of a method key (any case)."""
    key = algo_name.lower()
    return ALGO_COLOR.get(key), ALGO_MARKER.get(key), ALG_NAMES.get(key, algo_name)


def order_present(algos):
    """The method keys in ALGO_ORDER (PARITY first), then any other key in its original order."""
    present = list(algos)
    lower_to_orig = {a.lower(): a for a in present}
    ordered = [lower_to_orig[key] for key in ALGO_ORDER if key in lower_to_orig]
    ordered += [a for a in present if a.lower() not in ALGO_ORDER]
    return ordered


def save_legend(fig, handles, labels, ncol, path, anchor=(0, 0.1, 1, 1), tight=False):
    """Save the legend of `fig` as a separate PDF (the figures of the paper share one legend)."""
    legend = fig.legend(handles, labels, ncol=ncol)
    fig.canvas.draw()
    bbox = legend.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
    lfig, lax = plt.subplots(figsize=(bbox.width, bbox.height))
    leg = lax.legend(handles, labels, bbox_to_anchor=anchor, bbox_transform=lfig.transFigure,
                     frameon=False, fancybox=None, shadow=False, ncol=ncol, mode='expand')
    lax.axis('off')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tight:
        lfig.savefig(path, bbox_inches='tight', bbox_extra_artists=[leg])
    else:
        lfig.savefig(path, bbox_extra_artists=[leg])
    plt.close(lfig)
    print("wrote", path)


def clean_axes(ax, left_spine=False):
    ax.grid(linestyle='--', alpha=0.7)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(True)
    ax.spines['left'].set_visible(left_spine)
