"""One-step quantities of a sequence of link insertions, recomputed from
<dataset>/edgeAdditions_<stamp>.json (written by run_experiments.py).

Under the simple random walk the stay probability of red node i after the insertions x is
deg_R(i) / (deg_G(i) + x_i): it depends only on the number of links that i received. So s_max(x),
s_min(x), kappa(x) and the escape probability Phi_alpha(x) = 1 - Psi_alpha(x) (alpha = u_R) of
every method that returns an ordered sequence (PARITY, Greedy+, RePBubLik, ROV) follow from
the logged sequence alone. PR, N-RCN and N-RWCN return a pool of candidate links from which the
evaluation draws at random, so they have no sequence to evaluate here.
"""
import json
import os

import networkx as nx

from plot_style import clean_axes, order_present, plt, save_legend, style_for

METRICS = [
    ("s_max", r"$s_{\max}(\mathbf{x})$"),
    ("s_min", r"$s_{\min}(\mathbf{x})$"),
    ("escape", r"$\Phi_{\mathbf{\alpha}}(\mathbf{x})$"),
]
NOT_SEQUENCES = {"Graph", "R", "B", "baseline", "RC", "WRC"}


def compute_onestep_metrics(edge_additions_path):
    """{method: {"kvect", "s_max", "s_min", "kappa", "f_uniform", "escape"}} at 0, b/10, ..., b,
    on the largest connected component of the red subgraph (the set over which PARITY
    optimizes). kappa is +inf where s_max = 1."""
    with open(edge_additions_path) as f:
        data = json.load(f)
    G = nx.Graph()
    G.add_nodes_from(data["R"])
    G.add_nodes_from(data["B"])
    G.add_edges_from(data["Graph"])
    G_R = nx.induced_subgraph(G, data["R"])
    R = max(nx.connected_components(G_R), key=len)
    deg_G = dict(G.degree())
    deg_R = dict(nx.induced_subgraph(G, R).degree())
    alpha = 1. / len(R)

    results = {}
    for algo, links in data.items():
        if algo in NOT_SEQUENCES:
            continue
        max_len = len(links)
        step = max(1, max_len // 10)
        kvect, s_max_v, s_min_v, kappa_v, f_uniform_v, escape_v = [], [], [], [], [], []
        for t in range(0, max_len + step, step):
            t = min(t, max_len)
            x_counts = {}
            for link in links[:t]:
                if link[0] in deg_R:
                    x_counts[link[0]] = x_counts.get(link[0], 0) + 1
            stay = [deg_R[r] / (deg_G[r] + x_counts.get(r, 0)) for r in R]
            s_max, s_min = max(stay), min(stay)
            f_uniform = alpha * sum(stay)
            kvect.append(t)
            s_max_v.append(s_max)
            s_min_v.append(s_min)
            kappa_v.append((1 - s_min) / (1 - s_max) if s_max < 1 else float('inf'))
            f_uniform_v.append(f_uniform)
            escape_v.append(1 - f_uniform)
        results[algo] = {"kvect": kvect, "s_max": s_max_v, "s_min": s_min_v,
                         "kappa": kappa_v, "f_uniform": f_uniform_v, "escape": escape_v}
    return results


def _finite(values):
    return [v if v != float('inf') else float('nan') for v in values]


def plot_onestep_metrics(edge_additions_path, dataname, save_path):
    """Writes save_path (s_max and s_min, side by side), its "-escape" companion (the escape
    probability) and legend.pdf next to them."""
    results = compute_onestep_metrics(edge_additions_path)

    fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.4), constrained_layout=True)
    for algo in order_present(results.keys()):
        color, marker, label = style_for(algo)
        for ax, (key, _) in zip(axs, METRICS[:2]):
            ax.plot(results[algo]["kvect"], _finite(results[algo][key]), color=color,
                    markerfacecolor="none", markeredgecolor=color, marker=marker, label=label)
    for ax, (_, ylab) in zip(axs, METRICS[:2]):
        ax.set_ylabel(ylab, fontsize=9)
        ax.tick_params(labelsize=7)
        clean_axes(ax)
        ax.margins(y=0.15)  # room for the markers at s_max = 1
    fig.supxlabel('Link insertions ($b$)', fontsize=8)
    fig.suptitle('\\texttt{' + dataname + '}', fontsize=9)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, format='pdf', bbox_inches='tight')
    print("wrote", save_path)
    save_legend(fig, *axs[0].get_legend_handles_labels(), len(results),
                os.path.join(os.path.dirname(save_path), "legend.pdf"), anchor=(0, 0, 1, 1))
    plt.close(fig)

    efig, eax = plt.subplots(1, 1, figsize=(1.7, 1.4), constrained_layout=True)
    for algo in order_present(results.keys()):
        color, marker, label = style_for(algo)
        eax.plot(results[algo]["kvect"], _finite(results[algo]["escape"]), color=color,
                 markerfacecolor="none", markeredgecolor=color, marker=marker, label=label)
    eax.set_ylabel(METRICS[2][1], fontsize=9)
    eax.set_xlabel('Link insertions ($b$)', fontsize=8)
    eax.tick_params(labelsize=7)
    clean_axes(eax)
    eax.margins(y=0.15)
    efig.suptitle('\\texttt{' + dataname + '}', fontsize=9)
    base, ext = os.path.splitext(save_path)
    efig.savefig(base + "-escape" + ext, format='pdf', bbox_inches='tight')
    print("wrote", base + "-escape" + ext)
    plt.close(efig)
