"""PARITY against exhaustive enumeration on small random graphs.

For a budget b, PARITY must reach the minimum of
    Psi_alpha(x) = sum_i alpha_i * deg_R(i) / (deg(i) + x_i)
over all allocations x with sum_i x_i <= b and x_i at most the number of blue nodes that i is
not linked to. Run with: python -m unittest discover -s python -p 'test_*.py'
"""
import itertools
import random
import unittest

import networkx as nx
import numpy as np

from evaluation import one_step_objective
from parity import parity


def random_instance(rng, n_red, n_blue, p, directed):
    """A random graph in which every red node has a red neighbour and misses some blue node."""
    while True:
        G = nx.gnp_random_graph(n_red + n_blue, p, seed=rng.randrange(10 ** 9), directed=directed)
        colors = np.array(['red'] * n_red + ['blue'] * n_blue)
        R, B = list(range(n_red)), list(range(n_red, n_red + n_blue))
        deg_R = (lambda i: sum(1 for j in G.successors(i) if j in R)) if directed else \
                (lambda i: sum(1 for j in G.neighbors(i) if j in R))
        ok = all(deg_R(i) > 0 for i in R) and all(any(not G.has_edge(i, j) for j in B) for i in R)
        if ok:
            return G, colors, R, B


def stay(G, R, B, directed):
    """deg_R(i), deg(i) and the capacity of every red node."""
    out = {}
    for i in R:
        nbrs = list(G.successors(i)) if directed else list(G.neighbors(i))
        out[i] = (sum(1 for j in nbrs if j in R), len(nbrs), sum(1 for j in B if not G.has_edge(i, j)))
    return out


def psi(x, info):
    return sum(dR / (d + x[i]) for i, (dR, d, _cap) in info.items()) / len(info)


def brute_force(info, budget):
    nodes = sorted(info)
    best = float('inf')
    for xs in itertools.product(*[range(min(info[i][2], budget) + 1) for i in nodes]):
        if sum(xs) <= budget:
            best = min(best, psi(dict(zip(nodes, xs)), info))
    return best


def allocation(links, R):
    x = {i: 0 for i in R}
    for u, _v in links:
        x[u] += 1
    return x


class TestParity(unittest.TestCase):

    def check(self, directed, pagerank=False, trials=25):
        rng = random.Random(7)
        for _ in range(trials):
            n_red, n_blue = rng.randint(3, 5), rng.randint(2, 4)
            G, colors, R, B = random_instance(rng, n_red, n_blue, 0.5, directed)
            A = nx.adjacency_matrix(G, nodelist=range(G.number_of_nodes()))
            info = stay(G, R, B, directed)
            for budget in range(1, 6):
                links, _ = parity(A, colors, budget, directed=directed, pagerank=pagerank,
                                  damping=0.85, imp_dist='uniform')
                self.assertTrue(all(u in R and v in B and not G.has_edge(u, v) for u, v in links))
                self.assertEqual(len(set(links)), len(links))
                value = psi(allocation(links, R), info)
                self.assertAlmostEqual(value, brute_force(info, budget), places=12)

    def test_undirected_simple_walk(self):
        self.check(directed=False)

    def test_directed_simple_walk(self):
        self.check(directed=True)

    def test_directed_pagerank(self):
        # the PageRank walk adds the same constant to every stay probability: same minimizer
        self.check(directed=True, pagerank=True)

    def test_one_step_objective(self):
        rng = random.Random(3)
        G, colors, R, B = random_instance(rng, 5, 3, 0.5, False)
        A = nx.adjacency_matrix(G, nodelist=range(G.number_of_nodes()))
        links, _ = parity(A, colors, 10, imp_dist='uniform')
        info = stay(G, R, B, False)
        deg_G = {i: info[i][1] for i in R}
        deg_R = {i: info[i][0] for i in R}
        alpha = {i: 1. / len(R) for i in R}
        res = one_step_objective(deg_G, deg_R, alpha, links, 10)
        self.assertEqual(res["kvect"][0], 0)
        self.assertAlmostEqual(res["f_alpha"][0], psi({i: 0 for i in R}, info), places=12)
        self.assertAlmostEqual(res["f_alpha"][-1], psi(allocation(links, R), info), places=12)
        self.assertTrue(all(a >= b - 1e-15 for a, b in zip(res["f_alpha"], res["f_alpha"][1:])))
        for e, f in zip(res["escape"], res["f_alpha"]):
            self.assertAlmostEqual(e, 1 - f, places=15)


if __name__ == '__main__':
    unittest.main()
