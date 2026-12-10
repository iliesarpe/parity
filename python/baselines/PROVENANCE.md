# Provenance of the baselines

The baselines of the paper are run with the code of Adriaens, Wang and Gionis,
*Minimizing Hitting Time between Disparate Groups with Shortcut Edges* (KDD 2023):

- repository: <https://github.com/HonglianWang/Minimizing-Hitting-Time-between-Disparate-Groups-with-Shortcut-Edges>
- commit: `ffe2ef8741d26e0542f5837c48806bf588ea84e7` (17 December 2024)

That code extends the code of RePBubLik by Haddadan et al. (WSDM 2021,
<https://github.com/CriMenghini/RePBubLik>). Neither repository has a license, so this
repository does not redistribute their code. `scripts/fetch_baselines.sh` clones the repository
at the commit above into `python/baselines/upstream/`, applies `upstream.patch` and compiles the
Cython random walks.

## What each baseline is in that code

| Paper | Key in the result files | Function |
|---|---|---|
| Greedy+ (Adriaens et al.) | `Greedy` | `KDD_algo.Greedy_plus` |
| RePBubLik (Haddadan et al.) | `Reppublik` | `algo.Algorithms._compute_candidate_edge('w_pen_central', ...)` |
| N-RCN | `RC` | `algo.Algorithms._compute_candidate_edge('rand_central', ...)` |
| N-RWCN | `WRC` | `algo.Algorithms._compute_candidate_edge('w_rand_central', ...)` |
| PR | `baseline` | `algo.Algorithms._compute_candidate_edge('baseline', ...)` |
| ROV (Garimella et al., WSDM 2017) | `ROV` | `controversy_for_edges.compute_ROV_candidate_edge` |

RePBubLik, N-RCN and N-RWCN use the bubble radius and the random-walk centralities computed by
`parallel_walks` and `parallel_centrality`. PR, N-RCN and N-RWCN return a pool of candidate
links, from which `utils.HittingTime_sample` draws b/10, 2b/10, ..., b links at random. The
parameters are the defaults of the code (`config.py`): walks of length t = 15, threshold b = 2
on the bubble radius, and the top 10% most central red nodes.

The exact hitting times of every method on the undirected graphs are computed by
`KDD_algo.compute_exact_HT_rtoB` (a linear system solved by `scipy.optimize.linprog`), and the
six benchmark datasets are read by `load_data.LoadData`.

## What `upstream.patch` changes

| File | Change | Why |
|---|---|---|
| `KDD_algo.py` | `Greedy_plus` takes an optional list `added` and appends every inserted link to it | to record the sequence of Greedy+ (`edgeAdditions_*.json`) for the one-step quantities |
| `utils.py` | `HittingTime_sample` takes the red core and its stationary distribution and also returns the hitting time weighted by it; it draws at most as many links as the pool has; `nx.from_numpy_matrix` and `.A` replaced by the equivalent `nx.from_numpy_array` and `.toarray()` | the stationary-weighted value; pools with fewer links than the budget |
| `random_walks_all.pyx` | new function `seed_c_rng(seed)` that calls `srand` | to seed the C random walks (`run_experiments.py --seed`) |
| `controversy_for_edges.py` | ROV runs on one process instead of one per core | as in the runs of the paper |
| `load_data.py` | `LoadData` takes `directed`, `retainOrig` and `data_dir`: a directed graph keeps its largest strongly connected component | the directed experiments; datasets outside the working directory |

Nothing else changes; in particular, every baseline runs with its default parameters.

`load_data.LoadData` builds the graph from a Python `set` of edges. The node labels of Math and
Tech are strings (ISBNs), whose hash changes between Python processes, so the order of the nodes,
and with it the tie-breaking of every method, changes between runs unless `PYTHONHASHSEED` is
fixed. `scripts/common.sh` and `scripts/experiment.sh` set `PYTHONHASHSEED=0`.
