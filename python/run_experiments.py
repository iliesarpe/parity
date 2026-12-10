"""Experiments of the paper on real graphs (Q1-Q3).

    python run_experiments.py --type small --mode undirected [--dataset guns,math_tech] [--seed K]
    python run_experiments.py --type small --mode directed
    python run_experiments.py --type large --mode undirected     # S-br, random and METIS partition
    python run_experiments.py --type large --mode directed       # Twitter and Gplus

--type small: the six benchmark datasets of Table 2 with their budgets (SMALL_BUDGETS).
  * undirected: PARITY with the uniform importance distribution and every baseline
    (Greedy+, RePBubLik, ROV, PR, N-RCN, N-RWCN) under the simple random walk. Each method is
    evaluated by its exact f_avg and f_max at the budgets 0, b/10, ..., b. Writes
    <dataset>/fullRes_<stamp>.json (the scores and runtimes), <dataset>/edgeAdditions_<stamp>.json
    (the inserted links of every method that returns an ordered sequence) and
    <dataset>/statistics_<stamp>.json.
  * directed: PARITY alone (PARITY^up in the paper) under the personalized PageRank walk, with
    its exact f_avg/f_max and its one-step objective. Writes <dataset>/fullResBig-dir_<stamp>.json.
--type large: PARITY alone on the large graphs, evaluated by its one-step objective (no matrix
  inversion). Writes large/<graph>-largeRes<suffix>_<stamp>.json and the statistics.

Every output file name carries the start time of the run, so a rerun never overwrites a
previous one; the report scripts read the most recent file. With --seed K the Python, NumPy and
C random generators of the baselines are seeded and the files are named <name>-seed<K>_<stamp>.
PARITY itself is deterministic.

Outputs go to --out-dir (default results/raw at the root of the repository), which is also the working directory of the
baselines (they write intermediate pickles to <dataset>/). The baselines are the code of
Adriaens et al. in python/baselines/upstream (fetched by scripts/fetch_baselines.sh).
"""
import argparse
import json
import math
# imported before main() changes the working directory: with the spawn start method (macOS),
# the workers of the baselines locate this script relative to the directory of that import
import multiprocessing  # noqa: F401
import os
import random
import sys
import time
from types import SimpleNamespace

import networkx as nx
import numpy as np
from scipy.sparse import diags

HERE = os.path.dirname(os.path.abspath(__file__))
UPSTREAM = os.path.join(HERE, "baselines", "upstream")
sys.path.insert(0, UPSTREAM)

from datasets import DATA_DIR, LARGE, LargeGraph, colors_of, load_benchmark  # noqa: E402
from evaluation import (dataset_statistics, escape_radius, exact_scores,  # noqa: E402
                        greedy_plus_scores, one_step_objective, perron_root_R)
from parity import parity, personalization_vector, resolve_imp_dist  # noqa: E402

# Budget b of every benchmark dataset (Section 6).
SMALL_BUDGETS = {
    'guns': 600,
    'math_tech': 300,
    'tech_mil': 100,
    'abortion': 5000,
    'polblogs': 5000,
    'sociology': 5000,
}
LARGE_BUDGET = 40000
LARGE_UNDIRECTED = ['soc-brightkite']
LARGE_DIRECTED = ['twitter_combined', 'gplus_combined']
# lambda(0) by ARPACK on S-br; by the power method on the two larger directed graphs
LARGE_EXACT_PERRON = {'soc-brightkite'}

# Personalized PageRank walk of the directed experiments: damping factor gamma and the
# personalization vector a (person=3: proportional to the degree, see parity.personalization_vector).
DAMPING = 0.85
PERSON = 3

# Parameters of the baselines: the defaults of the code of Adriaens et al. (config.py there).
# t: length of the random walks, b: threshold on the bubble radius for the "bad" nodes,
# topk: percentage of the most central red nodes considered by N-RCN, N-RWCN and RePBubLik.
BASELINE_ARGS = dict(t=15, b=2, topk=10, iter=10, epsilon=0.1, unweighted='false', proc='radius')
# number of random walks per node: t^2 / eps^2 log(1/delta)
WALKS_DELTA, WALKS_EPS = 0.05, 1

RUN_STAMP = time.strftime('%Y%m%d-%H%M%S')


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


def dated(path, tag):
    """'guns/fullRes.json' -> 'guns/fullRes<tag>_<RUN_STAMP>.json'."""
    base, ext = os.path.splitext(path)
    return "{}{}_{}{}".format(base, tag, RUN_STAMP, ext)


def write_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, 'w') as fil:
        json.dump(obj, fil, cls=NpEncoder)
    print("wrote", path)


def select(names, requested):
    if not requested:
        return names
    requested = requested.split(',')
    unknown = [d for d in requested if d not in names]
    if unknown:
        raise ValueError('--dataset {} not in {}'.format(unknown, names))
    return [n for n in names if n in requested]


def red_core(Adjacency, R, directed):
    """The graph as networkx, the red subgraph, its largest (strongly) connected component and
    the sizes of the components of the red subgraph."""
    if not directed:
        G = nx.from_scipy_sparse_matrix(Adjacency, create_using=nx.Graph())
        G_R = nx.induced_subgraph(G, R)
        comps = list(nx.connected_components(G_R))
    else:
        G = nx.from_scipy_sparse_matrix(Adjacency, create_using=nx.DiGraph())
        G_R = nx.induced_subgraph(G, R)
        comps = list(nx.strongly_connected_components(G_R))
    largest = max(comps, key=len)
    return G, G_R, G_R.subgraph(largest).copy(), [len(c) for c in comps]


# ---------------------------------------------------------------------------------------------
# Large graphs
# ---------------------------------------------------------------------------------------------

def run_large(names, directed, budget, out_dir, tag):
    parts = [0] if directed else [0, 1]  # METIS is used on the undirected graph only
    for name in names:
        for part in parts:
            data = LargeGraph(os.path.join(DATA_DIR, 'large', LARGE[name]), directed=directed, part=part)
            _, index_node, _, colors = colors_of(data)
            n = len(data.G.nodes)
            Adjacency = nx.adjacency_matrix(data.G)
            R = [i for i in range(n) if colors[i] == 'red']
            B = [i for i in range(n) if colors[i] == 'blue']
            G, _G_R, G_core, comp_sizes = red_core(Adjacency, R, directed)
            deg_G = dict(G.out_degree()) if directed else dict(G.degree())
            deg_R = dict(G_core.out_degree()) if directed else dict(G_core.degree())
            suffix = ('-dir' if directed else '') + ('-met' if part == 1 else '-rand')

            stats = dataset_statistics(data.G, R, B, are_ids=True, id_of=index_node)
            stats["comps"] = comp_sizes
            stats["hor_R"], stats["hor_R_unreachable"] = escape_radius(G, R, B, directed=directed)
            stats["lambda0"] = perron_root_R(Adjacency, R, exact=(name in LARGE_EXACT_PERRON))
            write_json(stats, dated(os.path.join(out_dir, 'large', name + '-statistics' + suffix + '.json'), tag))

            print('large:', name, 'partition', part, 'directed', directed, 'b', budget)
            results = {}
            if directed:
                # personalized PageRank walk, uniform importance distribution
                a_full = personalization_vector(G, person=PERSON)
                pers_R_mass = sum(a_full[node] for node in R)
                st = time.time()
                links, _ = parity(Adjacency, colors, budget, directed=True, pagerank=True,
                                  person=PERSON, damping=DAMPING, imp_dist='uniform')
                runtime = time.time() - st
                alpha = resolve_imp_dist('uniform', G_core, directed=True)
                res = one_step_objective(deg_G, deg_R, alpha, links, budget, damping=DAMPING,
                                         pers_R_mass=pers_R_mass)
                res["runtime"] = runtime
                results["OPT"] = res
            else:
                for imp_dist in ['uniform', 'stationary']:
                    st = time.time()
                    links, _ = parity(Adjacency, colors, budget, directed=False, imp_dist=imp_dist)
                    runtime = time.time() - st
                    alpha = resolve_imp_dist(imp_dist, G_core)
                    res = one_step_objective(deg_G, deg_R, alpha, links, budget)
                    res["runtime"] = runtime
                    results["OPT" if imp_dist == 'uniform' else "OPT-stationary"] = res
                    print('PARITY', imp_dist, 'runtime', runtime)
            results["Dataset"] = name
            results["partMode"] = part
            write_json(results, dated(os.path.join(out_dir, 'large', name + '-largeRes' + suffix + '.json'), tag))


# ---------------------------------------------------------------------------------------------
# Benchmark datasets
# ---------------------------------------------------------------------------------------------

def bubble_radius_and_centralities(topic, A, labels, colors, walks, id_color, index_node,
                                   node_index, args):
    """Bubble radius of every node and walk centralities of the "bad" red and blue nodes
    (RePBubLik of Haddadan et al.), through the code of Adriaens et al. Returns the time spent
    on the red nodes, which is part of the runtime of RePBubLik, N-RCN and N-RWCN."""
    import pickle
    import parallel_centrality
    import parallel_walks
    from utils import get_bad_and_good_nodes, load_bubble_diameter

    print("Number of walks per node: ", walks)
    os.makedirs(topic, exist_ok=True)
    runtime = 0
    st = time.time()
    chunks = parallel_walks.parallelization(A, labels, args.t, colors, walks)
    runtime += time.time() - st
    with open(topic + '/bubble_diameters.pickle', 'wb') as f:
        pickle.dump(chunks, f)

    bubble = load_bubble_diameter(topic, index_node, args.t)
    _red_bd, _blue_bd, bad_red, bad_blue = get_bad_and_good_nodes(bubble, id_color, args.b, args.t)

    nodes = np.array([node_index[n] for n in bad_blue])
    chunks = parallel_centrality.parallelization(A, labels, args.t, colors, walks, nodes)
    with open(topic + '/blue_centralities.pickle', 'wb') as f:
        pickle.dump(chunks, f)

    st = time.time()
    nodes = np.array([node_index[n] for n in bad_red])
    chunks = parallel_centrality.parallelization(A, labels, args.t, colors, walks, nodes)
    runtime += time.time() - st
    with open(topic + '/red_centralities.pickle', 'wb') as f:
        pickle.dump(chunks, f)
    return runtime


def run_small(topics, directed, budget_override, out_dir, tag, seed):
    for topic in topics:
        budget = budget_override or SMALL_BUDGETS[topic]
        args = SimpleNamespace(topic=topic, maxedges=budget, **BASELINE_ARGS)
        data = load_benchmark(topic, directed=directed)
        id_color = data.id_color
        G = data.G
        node_index, index_node, labels, colors = colors_of(data)
        n = len(G.nodes)

        Adjacency = nx.adjacency_matrix(G)
        A = Adjacency.T.dot(diags(1 / np.asarray(Adjacency.sum(axis=1)).ravel())).T  # D^-1 Adj
        walks = int((args.t ** 2) / (WALKS_EPS ** 2) * np.log(1 / WALKS_DELTA))

        R = [i for i in range(n) if colors[i] == 'red']
        B = [i for i in range(n) if colors[i] == 'blue']
        G_full, G_R, G_core, comp_sizes = red_core(Adjacency, R, directed)
        if not directed:
            # stationary distribution of the simple walk on the red core, deg / 2m
            deg_vec = [v[1] for v in G_core.degree()]
            pi_R = [deg / (1. * sum(deg_vec)) for deg in deg_vec]
        else:
            A_R = nx.adjacency_matrix(G_core).toarray()
            P_R = A_R / A_R.sum(axis=1, keepdims=True)
            evals, evecs = np.linalg.eig(P_R.T)
            evec1 = evecs[:, np.isclose(evals, 1)][:, 0]
            pi_R = (evec1 / evec1.sum()).real

        def stats_with_diagnostics(stats):
            stats["comps"] = comp_sizes
            stats["hor_R"], stats["hor_R_unreachable"] = escape_radius(G_full, R, B, directed=directed)
            stats["lambda0"] = perron_root_R(Adjacency, R, exact=True)
            return stats

        with_baselines = not directed  # the baselines run on undirected graphs only
        if with_baselines:
            os.makedirs(topic, exist_ok=True)
            runtime_centr = bubble_radius_and_centralities(topic, A, labels, colors, walks, id_color,
                                                           index_node, node_index, args)
            from utils import get_bad_and_good_nodes, load_bubble_diameter
            bubble = load_bubble_diameter(topic, index_node, args.t)
            _red_bd, blue_bd, bad_red, bad_blue = get_bad_and_good_nodes(bubble, id_color, args.b, args.t)
            # |R| and |B| in this file count the red and blue nodes returned by
            # get_bad_and_good_nodes, as in the dataset table
            stats = stats_with_diagnostics(dataset_statistics(G, bad_red.keys(), bad_blue.keys(), are_ids=False))
        else:
            stats = stats_with_diagnostics(dataset_statistics(G, R, B, are_ids=True, id_of=index_node))
            write_json(stats, dated(os.path.join(topic, 'statistics-dir.json'), tag))

        # ---- PARITY ----
        print('PARITY on', topic, 'b =', budget)
        st = time.time()
        if directed:
            a_full = personalization_vector(G_full, person=PERSON)
            pers_R_mass = sum(a_full[node] for node in R)
            links, _ = parity(Adjacency, colors, budget, directed=True, pagerank=True, person=PERSON,
                              damping=DAMPING, imp_dist='uniform')
        else:
            links, _ = parity(Adjacency, colors, budget, directed=False, imp_dist='uniform')
        runtime = time.time() - st
        assert all(u in set(R) and v in set(B) for u, v in links)
        print("PARITY runtime", runtime)
        if directed:
            res = exact_scores(Adjacency, colors, budget, links, G_core, pi_R, pagerank=True,
                               person=PERSON, directed=True, damping=DAMPING)
            alpha_uniform = resolve_imp_dist('uniform', G_R, directed=True)
            res.update(one_step_objective(dict(G_full.out_degree()), dict(G_R.out_degree()),
                                          alpha_uniform, links, budget, damping=DAMPING,
                                          pers_R_mass=pers_R_mass))
        else:
            res = exact_scores(Adjacency, colors, budget, links, G_core, pi_R)
        res["runtime"] = runtime
        results = {"OPT": res}

        if not with_baselines:
            write_json(results, dated(os.path.join(topic, 'fullResBig-dir.json'), tag))
            continue

        # ---- baselines (code of Adriaens et al.) ----
        from algo import Algorithms
        from controversy_for_edges import compute_ROV_candidate_edge
        from utils import HittingTime_sample, get_centralities

        st = time.time()
        rov_links = compute_ROV_candidate_edge(data, G, A, node_index, index_node, args)
        rt_rov = time.time() - st

        nodes = np.array([node_index[v] for v in bad_red])
        alg = Algorithms(bad_red, blue_bd, labels, args.t, colors, walks, nodes, node_index,
                         list(G.edges()), 1)
        st = time.time()
        pr_pool = alg._compute_candidate_edge(algorithm='baseline', top_k=100, centrality=[])
        rt_pr = time.time() - st

        centrality = get_centralities(index_node, topic, 'red', args.t, old=False)
        st = time.time()
        top_k = int(len(centrality) / 100 * args.topk)
        # N-RCN, N-RWCN and RePBubLik pick links between the top_k red nodes and all blue nodes;
        # top_k is raised so that this pool has at least b links when R allows it.
        if len(blue_bd) > 0:
            top_k = min(len(centrality), max(top_k, math.ceil(budget / len(blue_bd))))
        rcn_pool = alg._compute_candidate_edge('rand_central', top_k, centrality)
        rt_rcn = runtime_centr + (time.time() - st)

        stats["Steady-dist-nodes"] = list(G_core.nodes)
        stats["Steady-dist-vec"] = pi_R
        write_json(stats, dated(os.path.join(topic, 'statistics.json'), tag))

        st = time.time()
        rwcn_pool = alg._compute_candidate_edge('w_rand_central', top_k, centrality, G)
        rt_rwcn = runtime_centr + (time.time() - st)

        st = time.time()
        rep_links = alg._compute_candidate_edge('w_pen_central', top_k, centrality, G)[:budget]
        rt_rep = runtime_centr + (time.time() - st)

        # Key of each method in the output files: baseline = PR, RC = N-RCN, WRC = N-RWCN,
        # Reppublik = RePBubLik, Greedy = Greedy+, OPT = PARITY.
        baselines = [('baseline', pr_pool, rt_pr), ('ROV', rov_links, rt_rov), ('RC', rcn_pool, rt_rcn),
                     ('WRC', rwcn_pool, rt_rwcn), ('Reppublik', rep_links, rt_rep)]
        for name, links_bl, rt in baselines:
            print(name, 'links', len(links_bl))
            # PR, N-RCN and N-RWCN return a pool of candidate links, from which
            # HittingTime_sample draws b/10, 2b/10, ... links at random
            kvect, avg_ht, max_ht, steady_ht = HittingTime_sample(Adjacency, links_bl, R, B, colors,
                                                                  name, budget, G_core, pi_R)
            results[name] = {"kvect": kvect, "averages": avg_ht, "maxVec": max_ht,
                             "steadyVec": steady_ht, "algo": name, "runtime": rt}

        greedy_links = []
        results["Greedy"] = greedy_plus_scores(Adjacency, colors, budget, G_core, pi_R, greedy_links)
        results["All-Algos"] = ['baseline', 'ROV', 'RC', 'WRC', 'Reppublik', 'Greedy', 'OPT']
        results["Dataset"] = topic
        results["seed"] = seed
        write_json(results, dated(os.path.join(topic, 'fullRes.json'), tag))

        # The ordered links of every method that returns a sequence (not the pools of PR,
        # N-RCN and N-RWCN), with the graph and the partition: enough to recompute any
        # one-step quantity later (analysis.py --type onestep).
        additions = {"Graph": list(nx.from_numpy_array(Adjacency.toarray(), create_using=nx.Graph()).edges),
                     "R": R, "B": B, "Greedy": greedy_links, "OPT": links,
                     "ROV": rov_links, "Reppublik": rep_links}
        write_json(additions, dated(os.path.join(topic, 'edgeAdditions.json'), tag))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--type', choices=['small', 'large'], required=True)
    ap.add_argument('--mode', choices=['directed', 'undirected'], required=True)
    ap.add_argument('--budget', type=int, default=None,
                    help='budget b for every dataset (default: SMALL_BUDGETS, or 40000 for --type large)')
    ap.add_argument('--dataset', default=None,
                    help='comma-separated subset of the datasets, e.g. guns,math_tech or twitter_combined')
    ap.add_argument('--seed', type=int, default=None,
                    help='seed of the random generators of the baselines (Python, NumPy and the C '
                         'rand() of the random walks); stored in fullRes')
    ap.add_argument('--out-dir', default=os.environ.get('PARITY_RAW_DIR', os.path.join(os.path.dirname(HERE), 'results', 'raw')))
    cli = ap.parse_args()

    tag = ''
    if cli.seed is not None:
        from random_walks import seed_c_rng  # compiled from python/baselines/upstream
        random.seed(cli.seed)
        np.random.seed(cli.seed)
        seed_c_rng(cli.seed)
        tag = '-seed{}'.format(cli.seed)

    os.makedirs(cli.out_dir, exist_ok=True)
    os.chdir(cli.out_dir)
    directed = cli.mode == 'directed'
    if cli.type == 'large':
        names = select(LARGE_DIRECTED if directed else LARGE_UNDIRECTED, cli.dataset)
        run_large(names, directed, cli.budget or LARGE_BUDGET, '.', tag)
    else:
        run_small(select(list(SMALL_BUDGETS), cli.dataset), directed, cli.budget, '.', tag, cli.seed)


if __name__ == '__main__':
    main()
