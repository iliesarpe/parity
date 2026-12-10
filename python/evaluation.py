"""Evaluation of a sequence of link insertions.

* `exact_scores`: the exact hitting times T_i from every red node to B (matrix inversion), at
  11 evenly spaced budgets 0, b/10, ..., b. Reports f_avg (the average over R), f_max (the
  maximum over R) and the hitting time weighted by the stationary distribution of the red
  subgraph. Under the simple walk on an undirected graph the hitting times are computed with
  `compute_exact_HT_rtoB` of the code of Adriaens et al. (the same function that evaluates
  their Greedy+), under the PageRank walk by a dense solve of (I - P_RR) h = 1.
* `greedy_plus_scores`: runs Greedy+ (Adriaens et al.) and evaluates it in the same way.
* `one_step_objective`: s_max(x), s_min(x), kappa(x), Psi_alpha(x) and the escape probability
  Phi_alpha(x) = 1 - Psi_alpha(x) at 11 evenly spaced budgets. These depend only on the degrees
  and on how many links each red node received, so no matrix inversion is needed; this is the
  evaluation used on the large graphs.
* `escape_radius`, `perron_root_R`, `dataset_statistics`: the statistics of Table 2.
"""
import time
from collections import deque

import networkx as nx
import numpy as np
import scipy
import scipy.sparse.linalg
from scipy.sparse import diags

from parity import personalization_vector


def checkpoints(budget):
    """0, b/10, 2b/10, ..., b (the budgets at which every method is evaluated)."""
    step = int(budget / 10)
    return np.arange(0, budget + step, step)


def personalize_matrix(G, a_full, damping):
    """Dense personalized PageRank transition matrix of G: damping * P_SW + (1 - damping) 1 a^T,
    with a defined over the whole graph."""
    A = nx.to_numpy_array(G)
    row_sums = A.sum(axis=1, keepdims=True)
    mat = A / row_sums
    a_vec = np.array([a_full[node] for node in G.nodes()])
    return damping * mat + (1 - damping) * a_vec


def hitting_times_pagerank(P, R, B):
    """Exact hitting times to B of the walk with dense transition matrix P, as {red node: T_i}."""
    Q = P[np.ix_(R, R)]
    h = np.linalg.solve(np.eye(len(R)) - Q, np.ones(len(R)))
    return {node: h[i] for i, node in enumerate(R)}


def _red_blue(colors):
    n = len(colors)
    R = [i for i in range(n) if colors[i] == 'red']
    B = [i for i in range(n) if colors[i] == 'blue']
    return R, B


def exact_scores(A, colors, budget, links, G_core, pi_R, pagerank=False, person=0,
                 directed=False, damping=0.75):
    """f_avg, f_max and the stationary-weighted hitting time after inserting the first
    0, b/10, ..., b links of `links` into the graph with adjacency matrix A.

    G_core is the largest connected component of the red subgraph and pi_R the stationary
    distribution over its nodes (in the order of G_core.nodes); they only enter the
    stationary-weighted value. f_avg and f_max are over all of R."""
    from KDD_algo import compute_exact_HT_rtoB  # code of Adriaens et al. (python/baselines)

    matrixA = A.toarray()
    G = nx.from_numpy_array(matrixA, create_using=nx.DiGraph() if directed else nx.Graph())
    G2 = G.copy()
    core_nodes = list(G_core.nodes)
    R, B = _red_blue(colors)
    if pagerank:
        a_full = personalization_vector(G, person)

    kvect, avg_ht, max_ht, steady_ht = [], [], [], []
    prev = 0
    for num in checkpoints(budget):
        j = 0
        while prev + j < num and prev + j < len(links):
            G2.add_edge(links[prev + j][0], links[prev + j][1])
            j = j + 1
        if pagerank:
            HT = hitting_times_pagerank(personalize_matrix(G2, a_full, damping), R, B)
            HT_core = list(HT.values())
            HT_R = HT_core
        else:
            HT = compute_exact_HT_rtoB(G2, R, B)
            HT_core = np.array(HT)[core_nodes].tolist()
            HT_R = np.array(HT)[R].tolist()
        steady_ht.append(sum(w * ht for (w, ht) in zip(pi_R, HT_core)))
        avg_ht.append(sum(HT_R) / len(R))
        max_ht.append(max(HT_R))
        kvect.append(num)
    res = {"kvect": kvect, "averages": avg_ht, "maxVec": max_ht, "steadyVec": steady_ht}
    if pagerank:
        res.update({"algo": "OPT-PR", "personalization": person, "directed": directed,
                    "damping": damping})
    else:
        res["algo"] = "OPT"
    return res


def greedy_plus_scores(A, colors, budget, G_core, pi_R, added):
    """Run Greedy+ of Adriaens et al. with budget b and evaluate it at 0, b/10, ..., b.
    The inserted links are appended to `added`, in order."""
    from KDD_algo import Greedy_plus, compute_exact_HT_rtoB

    G = nx.from_numpy_array(A.toarray(), create_using=nx.Graph())
    core_nodes = list(G_core.nodes)
    R, B = _red_blue(colors)
    budgets = checkpoints(budget)

    st = time.time()
    graphs = Greedy_plus(G, R, B, budgets, added=added)
    runtime = time.time() - st

    kvect, avg_ht, max_ht, steady_ht = [], [], [], []
    for i, num in enumerate(budgets):
        HT = compute_exact_HT_rtoB(graphs[i], R, B)
        HT_core = np.array(HT)[core_nodes].tolist()
        HT_R = np.array(HT)[R].tolist()
        steady_ht.append(sum(w * ht for (w, ht) in zip(pi_R, HT_core)))
        avg_ht.append(sum(HT_R) / len(R))
        max_ht.append(max(HT_R))
        kvect.append(num)
    return {"kvect": kvect, "averages": avg_ht, "maxVec": max_ht, "steadyVec": steady_ht,
            "runtime": runtime, "algo": "Greedy"}


def one_step_objective(deg_G, deg_R, alpha, links, budget, damping=None, pers_R_mass=None):
    """s_max(x), s_min(x), kappa(x), Psi_alpha(x) ("f_alpha") and Phi_alpha(x) ("escape") after
    the first 0, b/10, ..., b links of `links`.

    Under the simple walk the stay probability of red node i is deg_R(i) / (deg_G(i) + x_i).
    With `damping` and `pers_R_mass` (the mass of the personalization vector on R) the walk is
    the personalized PageRank walk, whose stay probability is
    damping * deg_R(i) / (deg_G(i) + x_i) + (1 - damping) * pers_R_mass.
    `alpha` and `deg_R` are keyed by the same red nodes."""
    step = max(1, budget // 10)
    ckpts = list(range(0, budget + step, step))
    kvect, s_max_v, s_min_v, kappa_v, f_alpha_v, escape_v = [], [], [], [], [], []
    x_counts = {}
    prev = 0
    for num in ckpts:
        num = min(num, len(links))
        for link in links[prev:num]:
            r_node = link[0]
            if r_node in deg_R:
                x_counts[r_node] = x_counts.get(r_node, 0) + 1
        prev = num
        stay = {r: deg_R[r] / (deg_G[r] + x_counts.get(r, 0)) for r in deg_R}
        if damping is not None:
            stay = {r: damping * v + (1 - damping) * pers_R_mass for r, v in stay.items()}
        vals = list(stay.values())
        s_max, s_min = max(vals), min(vals)
        kappa = (1 - s_min) / (1 - s_max) if s_max < 1 else float('inf')
        f_alpha = sum(alpha[r] * stay[r] for r in deg_R)
        kvect.append(num)
        s_max_v.append(s_max)
        s_min_v.append(s_min)
        kappa_v.append(kappa)
        f_alpha_v.append(f_alpha)
        escape_v.append(1 - f_alpha)
    return {"kvect": kvect, "s_max": s_max_v, "s_min": s_min_v, "kappa": kappa_v,
            "f_alpha": f_alpha_v, "escape": escape_v}


def escape_radius(G, R, B, directed=False):
    """hor_R = max_{i in R} d(i, B), by one multi-source BFS from B on the reversed graph.
    Also returns the number of red nodes from which B is unreachable."""
    H_rev = G.reverse(copy=False) if directed else G
    dist = {b: 0 for b in set(B)}
    dq = deque(dist)
    while dq:
        u = dq.popleft()
        for v in H_rev.neighbors(u):
            if v not in dist:
                dist[v] = dist[u] + 1
                dq.append(v)
    R_dists = [dist[i] for i in R if i in dist]
    unreachable = sum(1 for i in R if i not in dist)
    hor_R = max(R_dists) if R_dists else float('inf')
    return hor_R, unreachable


def perron_root_R(A, R, exact=True):
    """lambda(0): the Perron root of P_R(0), the block of the simple-walk transition matrix on R
    before any insertion. exact=True uses ARPACK; otherwise (or if ARPACK fails) it is estimated
    by 50 steps of the power method, as the decay rate of the L1 norm."""
    rowsum = np.asarray(A.sum(axis=1)).ravel()
    rowsum[rowsum == 0] = 1.0
    P = diags(1.0 / rowsum).dot(A).tocsr()
    P_RR = P[R, :][:, R]
    if exact:
        try:
            evals, _ = scipy.sparse.linalg.eigs(P_RR, k=1, which='LR')
            return float(np.real(evals[0]))
        except Exception:
            pass
    n = P_RR.shape[0]
    x = np.ones(n) / n
    prev_norm = 1.0
    lam = 0.0
    for _ in range(50):
        x = x @ P_RR
        norm = np.linalg.norm(x, 1)
        lam = norm / prev_norm if prev_norm > 0 else 0.0
        prev_norm = norm
        if norm > 0:
            x = x / norm
    return lam


def dataset_statistics(G, red, blue, are_ids=True, id_of=None):
    """|V|, |R|, |B|, |E| and the number of links between R and B ("RxB").

    red/blue are node labels of G (are_ids=False) or matrix indices mapped to labels by id_of."""
    to_label = (lambda i: id_of[i]) if are_ids else (lambda i: i)
    crossing = 0
    for i in red:
        for j in blue:
            u, v = to_label(i), to_label(j)
            if (u, v) in G.edges or (v, u) in G.edges():
                crossing += 1
    return {"num of node": len(G.nodes), "num of Red node": len(red),
            "num of blue node": len(blue), "RxB": crossing, "num of all edges": len(G.edges)}
