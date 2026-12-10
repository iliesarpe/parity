"""Figures of the paper from the outputs of run_experiments.py.

    python plotting.py --figure NAME [--raw-dir results/raw] [--out results/paper/figures]

    objund       f_avg and f_max against the budget, every method (Table 3: objund/<Dataset>.pdf).
                 On Guns, Math and Tech it plots the mean and the standard deviation over the
                 seeded runs (<dataset>/fullRes-seedagg.json, see aggregate_seeds.py) if present.
    runtime      runtime of every method, and of PARITY^up on the directed graph (runtime/<Dataset>.pdf)
    onestep      s_max, s_min and the escape probability of the sequences of PARITY, Greedy+,
                 RePBubLik and ROV (onestep/<Dataset>-onestep.pdf, -onestep-escape.pdf)
    onestep-dir  s_max, s_min and the escape probability of PARITY^up on the six directed graphs
                 (onestep/<Dataset>-onestep-dir.pdf)
    large-und    PARITY on S-br, random and METIS partition (large/S-br.pdf)
    large-dir    PARITY on Twitter and Gplus (large/Twitter-Gplus.pdf)
"""
import argparse
import os

import numpy as np
import seaborn as sns

from datasets import BENCHMARK
from onestep_metrics import plot_onestep_metrics
from plot_style import (ALGO_COLOR, FIGURES_DIR, RAW_DIR, clean_axes, order_present, plt,
                        save_legend, style_for, use_paper_style)
from result_io import latest_versioned, load_latest

MARKERS = ['.', 'v', '^', 's', 'p', '<', 'h', 'd', 'H', '>', '1', '2', '3', '4', '8', '*', '+', 'x', 'D']
FIVE = ["guns", "math_tech", "tech_mil", "abortion", "polblogs"]


def fig_objund(raw, out):
    for data in FIVE:
        dataname = BENCHMARK[data]
        agg = os.path.join(raw, data, "fullRes-seedagg.json")
        if os.path.exists(agg):
            import json
            with open(agg) as f:
                res = json.load(f)
        else:
            res = load_latest(os.path.join(raw, data, "fullRes.json"))
        fig, axs = plt.subplots(2, 1, figsize=(2.5, 6))
        x_ax = None
        for i, algo in enumerate(order_present(res["All-Algos"])):
            algo_res = res[algo]
            if i == 0:
                x_ax = algo_res["kvect"]
            color, marker, label = style_for(algo)
            avgs, maxes = algo_res["averages"], algo_res["maxVec"]
            axs[0].plot(x_ax, avgs, color=color, markerfacecolor="none", markeredgecolor=color,
                        label=label, marker=marker)
            axs[1].plot(x_ax, maxes, color=color, markerfacecolor="none", markeredgecolor=color,
                        marker=marker)
            for ax, m, vals in ((axs[0], "averages", avgs), (axs[1], "maxVec", maxes)):
                if m + "_std" in algo_res:  # seeded runs: mean +- std
                    mu, sd = np.array(vals), np.array(algo_res[m + "_std"])
                    ax.fill_between(x_ax, mu - sd, mu + sd, color=color, alpha=0.2, linewidth=0)
        axs[0].set_title('\\texttt{' + dataname + "}", ha='center', fontsize=19)
        axs[0].set_ylabel('Average $T_i$ ($f_{\\text{avg}}$)', fontsize=18)
        axs[1].set_ylabel('Maximum $T_i$ ($f_{\\text{max}}$)', fontsize=18)
        axs[1].set_xlabel('Link insertions ($b$)', fontsize=19)
        for ax in axs:
            clean_axes(ax)
        path = os.path.join(out, "objund", dataname + ".pdf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, format='pdf', bbox_inches='tight')
        print("wrote", path)
        save_legend(fig, *axs[0].get_legend_handles_labels(), 7, os.path.join(out, "objund", "legend.pdf"))
        plt.close(fig)


def fig_runtime(raw, out):
    # the bar of PARITY^up (directed graph, PageRank walk) has its own color
    extra_color = sns.color_palette("viridis", n_colors=len(ALGO_COLOR) + 1)[-1:]
    for data in FIVE:
        dataname = BENCHMARK[data]
        res = load_latest(os.path.join(raw, data, "fullRes.json"))
        res_dir = load_latest(os.path.join(raw, data, "fullResBig-dir.json"))
        ours = float(res["OPT"]["runtime"])
        labels, times, speedups, colors = [], [], [], []
        for algo in order_present(res["All-Algos"]):
            color, _, label = style_for(algo)
            labels.append(label)
            times.append(float(res[algo]["runtime"]))
            colors.append(color)
            speedups.append("" if algo.lower() == "opt"
                            else str(round(res[algo]["runtime"] / ours, 1)) + "$\\times$")
        labels.append("$\\mathsf{PARITY}^{\\uparrow}$")
        times.append(res_dir["OPT"]["runtime"])
        speedups.append("")
        colors += extra_color

        fig, ax = plt.subplots(1, 1, figsize=(2.5, 2))
        ax.barh(labels, times, color=colors, height=1.0)
        for index, value in enumerate(times):
            ax.text(value + 0.01, index, speedups[index], va='center', fontsize=12)
        ax.set_title('Dataset: \\texttt{' + dataname + "}", ha='center', fontsize=12)
        ax.set_ylabel('Algorithm', fontsize=16)
        ax.set_xlabel('Runtime (sec)', fontsize=18)
        ax.grid(linestyle='--', alpha=0.7)
        for s, vis in (('top', False), ('right', False), ('bottom', False), ('left', True)):
            ax.spines[s].set_visible(vis)
        ax.xaxis.grid(True)
        ax.yaxis.grid(False)
        ax.set_xscale('log')
        path = os.path.join(out, "runtime", dataname + ".pdf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, format='pdf', bbox_inches='tight')
        print("wrote", path)
        plt.close(fig)


def fig_onestep(raw, out):
    for data in FIVE:
        dataname = BENCHMARK[data]
        path = os.path.join(raw, data, "edgeAdditions.json")
        if latest_versioned(path) is None:
            print("skipped", dataname + ": no", path)
            continue
        plot_onestep_metrics(latest_versioned(path), dataname,
                             os.path.join(out, "onestep", dataname + "-onestep.pdf"))


def fig_onestep_dir(raw, out):
    clrs = sns.color_palette("tab10")
    metrics = [("s_max", clrs[0], MARKERS[4], "$s_{\\max}(\\mathbf{x})$"),
               ("s_min", clrs[1], MARKERS[5], "$s_{\\min}(\\mathbf{x})$"),
               ("escape", clrs[2], MARKERS[6], "$\\Phi(\\mathbf{x})$")]
    fig = axs = None
    for data, dataname in BENCHMARK.items():
        algo_res = load_latest(os.path.join(raw, data, "fullResBig-dir.json"))["OPT"]
        rt = float(algo_res["runtime"])
        x_ax = algo_res["kvect"]
        fig, axs = plt.subplots(1, 1, figsize=(2.5, 2))
        for key, color, marker, label in metrics:
            axs.plot(x_ax, algo_res[key], color=color, markerfacecolor="none",
                     markeredgecolor=color, linestyle="-", marker=marker, label=label)
        axs.set_title('\\texttt{' + dataname + "}, $t=" + str(round(rt, 1)) + "\\mathrm{s}$",
                      ha='center', fontsize=14)
        axs.set_ylabel('Objective values', fontsize=15)
        axs.set_xlabel('Link insertions ($b$)', fontsize=15)
        clean_axes(axs)
        path = os.path.join(out, "onestep", dataname + "-onestep-dir.pdf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, format='pdf', bbox_inches='tight')
        print("wrote", path)
    save_legend(fig, *axs.get_legend_handles_labels(), 3,
                os.path.join(out, "onestep", "legend-onestep-dir.pdf"))


def _large_panels(series, title):
    """Two panels: s_max and s_min of every series (left) and the escape probability (right).
    series: [(result of PARITY, label)]."""
    clrs = sns.color_palette("tab10")
    metrics = [("s_max", MARKERS[4], "$s_{\\max}$"), ("s_min", MARKERS[5], "$s_{\\min}$")]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(3.3, 1.3), sharex=True)
    combo = 0
    for idx, (algo_res, label) in enumerate(series):
        x_ax = algo_res["kvect"]
        for key, marker, mlabel in metrics:
            color = clrs[combo]
            combo += 1
            ax_l.plot(x_ax, algo_res[key], color=color, markerfacecolor="none", markeredgecolor=color,
                      linestyle="-", marker=marker, label=mlabel + " (" + label + ")")
        color = clrs[4 + idx]
        ax_r.plot(x_ax, algo_res["escape"], color=color, markerfacecolor="none", markeredgecolor=color,
                  linestyle="-", marker=MARKERS[6],
                  label=r"$\Phi_{\mathbf{\alpha}}(\mathbf{x})$ (" + label + ")")
    fig.suptitle(title, ha='center', fontsize=9, y=0.98)
    ax_l.set_ylabel('Metric values', fontsize=9)
    ax_r.set_ylabel('Escape objective', fontsize=9)
    return fig, ax_l, ax_r


def _finish_large(fig, ax_l, ax_r, out, out_name, legend_name, xlabel_size):
    fig.supxlabel('Link insertions ($b$)', fontsize=xlabel_size, y=-0.12)
    for ax in (ax_l, ax_r):
        ax.tick_params(labelsize=7)
        clean_axes(ax)
    fig.subplots_adjust(wspace=0.55)
    path = os.path.join(out, "large", out_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, format='pdf', bbox_inches='tight')
    print("wrote", path)
    hl, ll = ax_l.get_legend_handles_labels()
    hr, lr = ax_r.get_legend_handles_labels()
    save_legend(fig, hl + hr, ll + lr, 3, os.path.join(out, "large", legend_name))
    plt.close(fig)


def fig_large_und(raw, out):
    parts = [("rand", "\\mathrm{rnd}"), ("met", "\\textsc{met}")]
    series, runtimes = [], []
    for key, label in parts:
        res = load_latest(os.path.join(raw, "large", "soc-brightkite-largeRes-" + key + ".json"))["OPT"]
        series.append((res, "$" + label + "$"))
        runtimes.append(float(res["runtime"]))
    title = ('\\texttt{S-br}, ' + "$t_{" + parts[0][1] + "}=" + str(round(runtimes[0], 1)) +
             "\\mathrm{s}, t_{" + parts[1][1] + "}=" + str(round(runtimes[1], 1)) + "\\mathrm{s}$")
    fig, ax_l, ax_r = _large_panels(series, title)
    _finish_large(fig, ax_l, ax_r, out, "S-br.pdf", "legend.pdf", 9)


def fig_large_dir(raw, out):
    graphs = [("twitter_combined", "Twitter"), ("gplus_combined", "Gplus")]
    series, runtimes = [], []
    for key, label in graphs:
        res = load_latest(os.path.join(raw, "large", key + "-largeRes-dir-rand.json"))["OPT"]
        series.append((res, "$\\texttt{" + label + "}$"))
        runtimes.append(float(res["runtime"]))
    title = ("$t_{\\texttt{" + graphs[0][1] + "}}=" + str(round(runtimes[0], 1)) +
             "\\mathrm{(s)}, t_{\\texttt{" + graphs[1][1] + "}}=" + str(round(runtimes[1], 1)) + "\\mathrm{(s)}$")
    fig, ax_l, ax_r = _large_panels(series, title)
    _finish_large(fig, ax_l, ax_r, out, "Twitter-Gplus.pdf", "legend-dir.pdf", 8)


FIGURES = {"objund": fig_objund, "runtime": fig_runtime, "onestep": fig_onestep,
           "onestep-dir": fig_onestep_dir, "large-und": fig_large_und, "large-dir": fig_large_dir}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", required=True, choices=list(FIGURES))
    ap.add_argument("--raw-dir", default=RAW_DIR)
    ap.add_argument("--out", default=FIGURES_DIR)
    a = ap.parse_args()
    use_paper_style(serif=(a.figure == "onestep"))
    FIGURES[a.figure](a.raw_dir, a.out)
