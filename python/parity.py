"""PARITY: the exact greedy algorithm for maximizing the expected one-step escape probability
of a random walk from the group R to the group B through link insertions.

For a budget b, PARITY returns the b links (i, j), i in R and j in B, that minimize the
expected one-step stay probability  Psi_alpha(x) = sum_{i in R} alpha_i (P_R(x) 1)_i,  where
x_i is the number of links inserted at the red node i and alpha is the importance
distribution over R. The objective is separable and every term is convex in x_i, so the greedy
allocation by largest marginal decrease is optimal. A max-heap over the nodes of R keeps the
cost of each insertion logarithmic.

Entry point: `parity(A, colors, budget, ...)`. It returns the ordered list of inserted links
(red node, blue node) and the importance distribution it used, as an array over the sorted
nodes of the red subgraph.

Walk models:
  * undirected graphs: the simple random walk;
  * directed graphs: the simple random walk, or the personalized PageRank walk
    (`pagerank=True`, damping factor `damping`, personalization vector chosen by `person`).

Importance distributions (`imp_dist`): 'uniform' (u_R), 'stationary' (the stationary
distribution of the walk restricted to R), 'triangle' (proportional to triangle counts), or an
explicit {node: weight} dictionary.
"""
import heapq

import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------------------------
# Transition matrices
# ---------------------------------------------------------------------------------------------

def normalize_rows(matrix):
    """Row-normalize a dense matrix (the transition matrix of the simple random walk)."""
    row_sums = matrix.sum(axis=1, keepdims=True)
    return matrix / row_sums


def personalize_adj(matrix, v, damping):
    """damping * P_SW + (1 - damping) * 1 v^T, the personalized PageRank transition matrix."""
    row_sums = matrix.sum(axis=1, keepdims=True)
    mat = matrix / row_sums
    return damping * mat + (1 - damping) * v


def power_method(x0, P, iters):
    """x0 P^iters."""
    x = x0
    for _ in range(iters):
        x = x @ P
    return x


# ---------------------------------------------------------------------------------------------
# Importance distributions over R
# ---------------------------------------------------------------------------------------------
# The importance distribution alpha weights the nodes of R in the objective. It is independent
# of the walk model P, which only enters through the stay probabilities.

def uniform_imp_dist(graph):
    nodes = list(graph.nodes)
    weight = 1. / len(nodes)
    return {node: weight for node in nodes}


def stationary_imp_dist_undirected(graph):
    """deg_R(i) / 2|E(R)|, the stationary distribution of the simple walk on the red subgraph."""
    degs = dict(graph.degree())
    two_m = sum(degs.values())
    return {node: deg / two_m for node, deg in degs.items()}


def stationary_imp_dist_directed(graph, power=False, pr=False, damping=0.75, personalization=None):
    """Stationary distribution of the walk restricted to the red subgraph `graph`.

    With pr=True the walk is the personalized PageRank walk. `personalization` is the
    restriction to R of the personalization vector a over V = R u B, so its mass is generally
    below 1 and every row of P_R has the same sum damping + (1 - damping) * mass. The stationary
    distribution of the walk conditioned on staying in R is that of a row-stochastic matrix with
    personalization / mass and the rescaled damping factor below.
    With power=True the distribution is estimated by 30 steps of the power method from the
    uniform distribution, instead of an eigendecomposition.
    """
    A_R = nx.adjacency_matrix(graph).toarray()
    if not pr:
        P = normalize_rows(A_R)
    else:
        if personalization is None:
            n = A_R.shape[0]
            personalization = np.ones(n) / n
        mass = personalization.sum()
        eff_damping = damping / (damping + (1 - damping) * mass)
        P = personalize_adj(A_R, personalization / mass, eff_damping)
    nodes = list(graph.nodes)
    if not power:
        # left eigenvector of P for the eigenvalue 1
        evals, evecs = np.linalg.eig(P.T)
        evec1 = evecs[:, np.isclose(evals, 1)][:, 0]
        pi_R = (evec1 / evec1.sum()).real
    else:
        x0 = np.ones(len(nodes)) / len(nodes)
        pi_R = power_method(x0, P, 30)
    return dict(zip(nodes, pi_R))


def triangle_imp_dist(graph):
    """Proportional to the number of triangles of each node (on the underlying undirected graph
    if `graph` is directed); uniform if the graph has no triangle."""
    g_und = graph.to_undirected() if graph.is_directed() else graph
    tri = nx.triangles(g_und)
    total = sum(tri.values())
    if total == 0:
        return uniform_imp_dist(graph)
    return {node: tri[node] / total for node in graph.nodes}


def resolve_imp_dist(imp_dist, graph, directed=False, power=False, pr=False, damping=0.75,
                     personalization=None):
    """The importance distribution {node: alpha_i} over the nodes of `graph`."""
    if isinstance(imp_dist, dict):
        return imp_dist
    if imp_dist == 'uniform':
        return uniform_imp_dist(graph)
    if imp_dist == 'triangle':
        return triangle_imp_dist(graph)
    if imp_dist == 'stationary':
        if directed:
            return stationary_imp_dist_directed(graph, power, pr, damping, personalization)
        return stationary_imp_dist_undirected(graph)
    raise ValueError("Unknown importance distribution: {}".format(imp_dist))


# ---------------------------------------------------------------------------------------------
# Personalization vectors of the PageRank walk
# ---------------------------------------------------------------------------------------------

def personalization_vector(G, person=0):
    """The personalization vector a over the whole graph V = R u B, as {node: a_i}.

    person=0: uniform, 1/n;
    person=1: proportional to the size of the strongly connected component of the node;
    person=2: half degree-proportional, half proportional to the component size;
    person=3: proportional to the total degree (in + out) of the node.
    The same vector must be used to select the links (parity) and to evaluate them
    (evaluation.exact_scores), so both call this function.
    """
    n = G.number_of_nodes()
    if person == 0:
        return {node: 1. / n for node in G.nodes}
    comps = list(nx.strongly_connected_components(G))
    comp_size = {}
    for comp in comps:
        for node in comp:
            comp_size[node] = len(comp)
    sigma_G = sum(len(comp) ** 2 for comp in comps)
    if person == 1:
        return {node: comp_size[node] / sigma_G for node in G.nodes}
    if person == 2:
        degs = {node: G.out_degree(node) + G.in_degree(node) for node in G.nodes}
        two_m = sum(degs.values())
        return {node: 0.5 * degs[node] / two_m + 0.5 * comp_size[node] / sigma_G for node in G.nodes}
    if person == 3:
        degs = {node: G.out_degree(node) + G.in_degree(node) for node in G.nodes}
        two_m = sum(degs.values())
        return {node: degs[node] / two_m for node in G.nodes}
    raise ValueError("Unknown personalization: {}".format(person))


# ---------------------------------------------------------------------------------------------
# PARITY
# ---------------------------------------------------------------------------------------------

class MaxHeap:
    """Max-heap of (node, gain) pairs, ordered by gain. Ties are broken by heapq on the node."""

    def __init__(self):
        self.heap = []

    def push(self, item):
        heapq.heappush(self.heap, (-item[1], item))

    def pop(self):
        return heapq.heappop(self.heap)[1]

    def is_empty(self):
        return len(self.heap) == 0


def parity(A, colors, budget, directed=False, power=False, pagerank=False, person=0,
           damping=0.75, imp_dist='stationary'):
    """Run PARITY on the graph with adjacency matrix A (scipy sparse) and node colors
    `colors` ('red'/'blue', indexed like the rows of A), for `budget` link insertions.

    Returns (links, alpha): the inserted links (i, j), i in R and j in B, in insertion order,
    and the importance distribution used, as an array over the sorted red nodes.
    A red node is a candidate while it has a blue node it is not yet linked to; its candidate
    blue nodes are taken in increasing order of index.
    """
    matrixA = A.toarray()
    if not directed:
        G = nx.from_numpy_array(matrixA, create_using=nx.Graph())
    else:
        G = nx.from_numpy_array(matrixA, create_using=nx.DiGraph())
    n = len(G.nodes)
    R = [i for i in range(n) if colors[i] == 'red']
    B = [i for i in range(n) if colors[i] == 'blue']

    # candidate blue endpoints of each red node: the blue nodes it is not linked to
    r_bngbs = {r: [b for b in B if b not in G[r]] for r in R}
    r_bngbs = {r: r_bngbs[r] for r in r_bngbs if len(r_bngbs[r]) > 0}

    r_degs = {r: G.degree(r) for r in r_bngbs}
    r_ids = list(r_bngbs.keys())
    G_R = nx.induced_subgraph(G, r_ids)
    # red nodes with no red neighbour have stay probability 0 and are left out
    zero_deg = [node for node, degree in dict(G_R.degree()).items() if degree < 1]
    G.remove_nodes_from(zero_deg)
    if not directed:
        G_R = nx.induced_subgraph(G, r_ids)
        # The stationary distribution needs an irreducible walk, so only imp_dist='stationary'
        # restricts R to the largest connected component of the red subgraph.
        if imp_dist == 'stationary':
            largest = max(nx.connected_components(G_R), key=len)
            G_core = G_R.subgraph(largest).copy()
        else:
            G_core = G_R
        return optimize(G_core, r_bngbs, r_degs, budget, imp_dist=imp_dist)

    G_R = nx.induced_subgraph(G_R, r_ids)
    if not pagerank:
        if imp_dist == 'stationary':
            comps = sorted(nx.strongly_connected_components(G_R), key=len, reverse=True)
            G_core = G_R.subgraph(comps[0]).copy()
        else:
            G_core = G_R
        # the denominator of the stay probability is the out-degree in the whole graph
        out_degs = {r: G.out_degree(r) for r in G_core.nodes}
        return optimize_directed(G_core, r_bngbs, out_degs, budget, power, pr=False, imp_dist=imp_dist)

    # PageRank walk: a is defined over the whole graph V = R u B (before the removal above),
    # and P_R uses its restriction to R.
    G_pristine = nx.from_numpy_array(matrixA, create_using=nx.DiGraph())
    a_full = personalization_vector(G_pristine, person)
    G_core = nx.induced_subgraph(G, R).copy()
    out_degs = {r: G.out_degree(r) for r in G_core.nodes}
    pers_R = np.array([a_full[r] for r in G_core.nodes])
    return optimize_directed(G_core, r_bngbs, out_degs, budget, power, pr=True,
                             personalization=pers_R, damping=damping, imp_dist=imp_dist)


def _greedy(graph, M_diag, node_index, candidates, out_degs, budget):
    """Greedy allocation: repeatedly insert a link at the red node with the largest decrease
    M_ii / (d_i + x_i) - M_ii / (d_i + x_i + 1) of the objective."""
    links = []
    x = np.zeros(len(node_index))
    heap = MaxHeap()
    for node in list(graph.nodes):
        if len(candidates.get(node, ())) > 0:
            M_val = M_diag[node_index[node]]
            d = out_degs[node]
            heap.push((node, (M_val / (1. * d)) - (M_val / (d + 1.))))
    for _ in range(budget):
        if heap.is_empty():
            break
        node, _gain = heap.pop()
        d = out_degs[node]
        idx = node_index[node]
        M_val = M_diag[idx]
        links.append((node, candidates[node][0]))
        x[idx] = x[idx] + 1
        del candidates[node][0]
        if len(candidates[node]) == 0:  # linked to every blue node
            del candidates[node]
            continue
        heap.push((node, (M_val / (1. * d + x[idx])) - (M_val / (d + 1. + x[idx]))))
    return links


def optimize(graph, candidates, degs, budget, imp_dist='stationary'):
    """PARITY under the simple random walk on an undirected graph.

    graph: the red subgraph; candidates: {red node: [blue nodes]}; degs: degree in the whole
    graph (the denominator of the stay probability)."""
    alpha = resolve_imp_dist(imp_dist, graph)
    deg_R = dict(graph.degree())
    nodes = sorted(graph.nodes)
    node_index = {nod: i for i, nod in enumerate(nodes)}
    alpha_vec = np.array([alpha[nod] for nod in nodes])
    M_diag = [alpha[nod] * deg_R[nod] for nod in nodes]
    links = _greedy(graph, M_diag, node_index, candidates, degs, budget)
    return links, alpha_vec


def optimize_directed(graph, candidates, out_degs, budget, power, pr=False, damping=0.75,
                      personalization=None, imp_dist='stationary'):
    """PARITY on a directed graph, under the simple walk or (pr=True) the personalized PageRank
    walk. The PageRank walk adds the same constant (1 - damping) * mass(a_R) to every stay
    probability, so the minimizer is the same as for the simple walk with the same alpha."""
    alpha = resolve_imp_dist(imp_dist, graph, directed=True, power=power, pr=pr, damping=damping,
                             personalization=personalization)
    nodes = sorted(graph.nodes)
    node_index = {nod: i for i, nod in enumerate(nodes)}
    alpha_vec = np.array([alpha[nod] for nod in nodes])
    deg_R = dict(graph.out_degree())
    M_diag = [alpha[nod] * deg_R[nod] for nod in nodes]
    links = _greedy(graph, M_diag, node_index, candidates, out_degs, budget)
    return links, alpha_vec
