#!/usr/bin/env python
"""Write one of the graphs of the paper in the two-file format read by cpp/parity.

The graph is loaded by the same code as the Python experiments (python/datasets.py: the
largest component, the removal of nodes without neighbours, the random or METIS partition of
the large graphs), and written as

    <prefix>.edges    "u v", 0-indexed in the order of list(G.nodes())
    <prefix>.colors   'r' or 'b' on line i for node i
    <prefix>.nodemap  node index and the label of the node in the dataset

This is the indexing seen by the Python implementation (nx.adjacency_matrix(G)), so a C++ run
and a Python run can be compared node by node.

Examples (from the root of the repository)
    python cpp/tools/export_instance.py --topic guns --out results/raw/instances/guns
    python cpp/tools/export_instance.py --large soc-brightkite --part 1 --out results/raw/instances/sbr-met
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON_DIR = os.path.normpath(os.path.join(HERE, '..', '..', 'python'))
sys.path.insert(0, PYTHON_DIR)
sys.path.insert(0, os.path.join(PYTHON_DIR, 'baselines', 'upstream'))

from datasets import DATA_DIR, LARGE, LargeGraph, load_benchmark  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--topic', help='a benchmark dataset: guns, math_tech, tech_mil, abortion, polblogs, sociology')
    src.add_argument('--large', choices=sorted(LARGE), help='a large graph (in data/large/)')
    ap.add_argument('--directed', action='store_true')
    ap.add_argument('--part', type=int, default=0, help='partition of --large: 0 random, 1 METIS')
    ap.add_argument('--out', required=True, help='output prefix (writes .edges, .colors and .nodemap)')
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    if args.topic:
        data = load_benchmark(args.topic, directed=args.directed)
    else:
        data = LargeGraph(os.path.join(DATA_DIR, 'large', LARGE[args.large]), directed=args.directed,
                          part=args.part)
    G = data.G
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + '.edges', 'w') as f:
        f.write('# %s directed=%d n=%d m=%d\n' % (args.topic or args.large, int(args.directed),
                                                 G.number_of_nodes(), G.number_of_edges()))
        for u, v in G.edges():
            f.write('%d %d\n' % (idx[u], idx[v]))
    reds = 0
    with open(out + '.colors', 'w') as f:
        for n in nodes:
            c = 'r' if data.id_color[n] == 'red' else 'b'
            reds += (c == 'r')
            f.write(c + '\n')
    with open(out + '.nodemap', 'w') as f:
        for i, n in enumerate(nodes):
            f.write('%d\t%s\n' % (i, n))
    print('wrote %s.edges/.colors/.nodemap: n=%d m=%d |R|=%d |B|=%d directed=%s'
          % (out, G.number_of_nodes(), G.number_of_edges(), reds, G.number_of_nodes() - reds,
             args.directed))


if __name__ == '__main__':
    main()
