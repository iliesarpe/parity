#!/usr/bin/env python
"""Cross-check the C++ driver against the Python implementation on a real instance.

Three comparisons, in increasing order of how much they would hurt if they failed:

  1. the insertion sequence: python/parity.py vs `parity run --edges-out`, link by link. The
     C++ heap reproduces the tie-breaking of heapq, so the sequences must be identical, not
     only of the same objective value.
  2. the one-step quantities: evaluation.one_step_objective vs the escape/s_max/s_min/kappa
     arrays of the C++ output.
  3. the hitting times: compute_exact_HT_rtoB (scipy linprog on the Laplacian, as in the
     Python experiments) vs the C++ solve.

Usage, from the root of the repository, after make -C cpp and scripts/fetch_baselines.sh:
    python cpp/tools/validate_vs_python.py --topic guns --budget 200
    python cpp/tools/validate_vs_python.py --edges inst/guns.edges --colors inst/guns.colors --budget 200
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import networkx as nx

HERE = os.path.dirname(os.path.abspath(__file__))
CPP = os.path.normpath(os.path.join(HERE, '..'))
PYTHON_DIR = os.path.normpath(os.path.join(HERE, '..', '..', 'python'))


def read_instance(edges_path, colors_path, directed):
    colors = [l.split()[0] for l in open(colors_path) if l.strip() and not l.startswith('#')]
    n = len(colors)
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(n))
    for line in open(edges_path):
        if not line.strip() or line.startswith('#') or line.startswith('%'):
            continue
        u, v = line.split()[:2]
        u, v = int(u), int(v)
        if u != v:
            G.add_edge(u, v)
    color_nodes = np.array(['red' if c.lower().startswith('r') else 'blue' for c in colors])
    return G, color_nodes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--topic', help='export this topic first via export_instance.py')
    ap.add_argument('--edges')
    ap.add_argument('--colors')
    ap.add_argument('--budget', type=int, required=True)
    ap.add_argument('--directed', action='store_true')
    ap.add_argument('--impdist', default='uniform',
                    help="uniform is the deterministic choice; 'stationary' on a directed graph "
                         "goes through a power method on both sides and will only match loosely")
    ap.add_argument('--checkpoints', type=int, default=10)
    ap.add_argument('--skip-hitting', action='store_true',
                    help='skip comparison 3 (linprog is slow on anything but the small graphs)')
    ap.add_argument('--binary', default=os.path.join(CPP, 'parity'))
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix='parity-validate-')
    if args.topic:
        prefix = os.path.join(tmp, args.topic)
        cmd = [sys.executable, os.path.join(HERE, 'export_instance.py'), '--topic', args.topic,
               '--out', prefix]
        if args.directed:
            cmd.append('--directed')
        subprocess.run(cmd, check=True)
        edges_path, colors_path = prefix + '.edges', prefix + '.colors'
    else:
        if not (args.edges and args.colors):
            ap.error('need --topic or both --edges and --colors')
        edges_path, colors_path = args.edges, args.colors

    # ---- the C++ side -------------------------------------------------------------------
    out_json = os.path.join(tmp, 'cpp.json')
    cmd = [args.binary, 'run', '--edges', edges_path, '--colors', colors_path,
           '--budget', str(args.budget), '--impdist', args.impdist,
           '--checkpoints', str(args.checkpoints), '--edges-out', '--out', out_json]
    if args.directed:
        cmd.append('--directed')
    if args.skip_hitting:
        cmd += ['--hitting', 'none']
    subprocess.run(cmd, check=True)
    cpp = json.load(open(out_json))
    cpp_edges = [tuple(e) for e in cpp['edgeAdditions']]

    # ---- the Python side ----------------------------------------------------------------
    sys.path.insert(0, PYTHON_DIR)
    sys.path.insert(0, os.path.join(PYTHON_DIR, 'baselines', 'upstream'))
    from parity import parity  # noqa: E402
    from evaluation import one_step_objective  # noqa: E402

    G, color_nodes = read_instance(edges_path, colors_path, args.directed)
    A = nx.adjacency_matrix(G, nodelist=range(G.number_of_nodes()))
    py_edges, _alpha = parity(A, color_nodes, args.budget, directed=args.directed,
                              imp_dist=args.impdist)
    py_edges = [tuple(e) for e in py_edges]

    failures = 0

    def check(ok, what, detail=''):
        nonlocal failures
        print(('  ok   ' if ok else '  FAIL ') + what + (('  ' + detail) if detail else ''))
        if not ok:
            failures += 1

    print('\n1. insertion sequence')
    check(len(py_edges) == len(cpp_edges), 'same number of insertions',
          'python %d, cpp %d' % (len(py_edges), len(cpp_edges)))
    first_diff = next((i for i, (a, b) in enumerate(zip(py_edges, cpp_edges)) if a != b), None)
    check(first_diff is None, 'identical edge sequence',
          '' if first_diff is None else 'first difference at %d: python %s, cpp %s'
          % (first_diff, py_edges[first_diff], cpp_edges[first_diff]))
    # A weaker but still meaningful fallback: the per-node allocation vector x.
    def counts(edges):
        d = {}
        for r, _ in edges:
            d[r] = d.get(r, 0) + 1
        return d
    check(counts(py_edges) == counts(cpp_edges), 'identical allocation vector x')

    print('\n2. one-step quantities (evaluation.one_step_objective)')
    # deg_G, deg_R and alpha over the red nodes that PARITY optimizes over
    R = [i for i in range(G.number_of_nodes()) if color_nodes[i] == 'red']
    if args.directed:
        G_R = nx.induced_subgraph(G, R)
        deg_G = dict(G.out_degree())
    else:
        G_R = nx.induced_subgraph(G, R)
        deg_G = dict(G.degree())
    blues = set(i for i in range(G.number_of_nodes()) if color_nodes[i] == 'blue')
    cand = [r for r in R if len(blues - set(G[r])) > 0]
    G_c = nx.induced_subgraph(G, cand)
    keep = [n for n, d in dict(G_c.degree()).items() if d > 0]
    G_scc = nx.induced_subgraph(G, keep)
    deg_R = dict(G_scc.out_degree()) if args.directed else dict(G_scc.degree())
    alpha = {r: 1.0 / len(deg_R) for r in deg_R} if args.impdist == 'uniform' else None
    if alpha is None:
        print('  (skipped: only --impdist uniform is reconstructed here)')
    else:
        py_diag = one_step_objective(deg_G, deg_R, alpha, py_edges, len(py_edges))
        for key_py, key_cpp in (('escape', 'escape'), ('s_max', 's_max'), ('s_min', 's_min'),
                                ('kappa', 'kappa')):
            a = np.array(py_diag[key_py], dtype=float)
            b = np.array([np.inf if v == 'inf' else float(v) for v in cpp[key_cpp]], dtype=float)
            m = min(len(a), len(b))
            same = np.allclose(a[:m], b[:m], rtol=1e-9, atol=1e-12, equal_nan=True)
            check(same, 'curve %s matches' % key_py,
                  '' if same else 'python %s vs cpp %s' % (a[:m], b[:m]))

    if not args.skip_hitting and 'averages' in cpp:
        print('\n3. hitting times (compute_exact_HT_rtoB, scipy linprog)')
        from KDD_algo import compute_exact_HT_rtoB  # python/baselines/upstream
        B = [i for i in range(G.number_of_nodes()) if color_nodes[i] == 'blue']
        G2 = G.copy()
        placed = 0
        for i, num in enumerate(cpp['kvect']):
            while placed < num and placed < len(py_edges):
                G2.add_edge(*py_edges[placed])
                placed += 1
            if i not in (0, len(cpp['kvect']) - 1):
                continue  # the LP is slow: check the endpoints only
            HT = compute_exact_HT_rtoB(G2, R, B)
            f_avg = float(np.sum(np.array(HT)[R]) / len(R))
            f_max = float(np.max(np.array(HT)[R]))
            c_avg = float(cpp['averages'][i])
            c_max = float(cpp['maxVec'][i])
            check(abs(f_avg - c_avg) <= 1e-5 * max(1.0, abs(f_avg)),
                  'f_Avg at k=%d' % num, 'python %.10f vs cpp %.10f' % (f_avg, c_avg))
            check(abs(f_max - c_max) <= 1e-5 * max(1.0, abs(f_max)),
                  'f_Max at k=%d' % num, 'python %.10f vs cpp %.10f' % (f_max, c_max))

    print('\n%s' % ('FAILED: %d check(s)' % failures if failures else 'all checks passed'))
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
