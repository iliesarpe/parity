# Implementation notes

**[Back to the README](../README.md)** | **[Reproducing the paper](../REPRODUCE.md)** | **[Provenance of the baselines](../python/baselines/PROVENANCE.md)**

The notation follows the paper: R and B are the two groups, b the budget, x the link-insertion
vector (x_i links inserted at the red node i), α the importance distribution over R,
Ψ_α(x) = Σ_i α_i (P_R(x) 1)_i the expected one-step stay probability and Φ_α(x) = 1 − Ψ_α(x)
the expected one-step escape probability. f_avg and f_max are the average and the maximum
hitting time from R to B.

```
python/parity.py            PARITY: parity(), the importance distributions, the personalization vectors
python/evaluation.py        exact hitting times, Greedy+ and its evaluation, the one-step quantities,
                            hor_R, lambda(0), the dataset statistics
python/datasets.py          the benchmark datasets (through the loader of Adriaens et al.) and the large graphs
python/run_experiments.py   the experiments on real graphs (benchmark, seeds, directed, scalability)
python/onestep_metrics.py   the one-step quantities of a logged sequence of links
python/plotting.py          the figures; python/analysis.py the tables; python/aggregate_seeds.py the seeded runs
python/download_data.py     the datasets
python/test_parity.py       PARITY against exhaustive enumeration
python/baselines/           upstream.patch and PROVENANCE.md (the code itself is fetched)
cpp/src/                    the C++ PARITY (see below)
cpp/experiments/            decoy, large_hitting_time, factors: one run.sh each
cpp/tools/                  export of the instances, the comparison with Python, the factors and rho(0)
```

## PARITY (`python/parity.py`)

`parity(A, colors, budget, directed, power, pagerank, person, damping, imp_dist)` takes the
adjacency matrix of the graph (scipy sparse, nodes indexed 0, ..., n−1) and the color
(`'red'`/`'blue'`) of every node, and returns the inserted links (i, j), i ∈ R, j ∈ B, in
insertion order, and α as an array over the sorted red nodes.

1. **Candidates.** A red node is a candidate while there is a blue node it is not linked to.
   Its candidate blue endpoints are those blue nodes in increasing order of index: the objective
   does not depend on the blue endpoint (only on x), so PARITY always takes the first one.
2. **Red core.** The red subgraph is induced by the candidate red nodes; red nodes with no red
   neighbour have stay probability 0 at every x and are left out. With `imp_dist='stationary'`
   the core is the largest (strongly) connected component, where the stationary distribution
   is defined; otherwise it is the whole red subgraph. Under the PageRank walk the core is the
   subgraph induced by all of R.
3. **Greedy allocation.** With M_ii = α_i deg_R(i) and d_i the (out-)degree of i in the whole
   graph, Ψ_α(x) = Σ_i M_ii / (d_i + x_i) under the simple walk. Each term is convex and
   decreasing in x_i, so inserting the next link at the node with the largest decrease
   M_ii/(d_i + x_i) − M_ii/(d_i + x_i + 1) is optimal. A max-heap (`heapq`) holds one entry per
   node; ties are broken by the node index. The cost is O(n_R log n_R + b log n_R) after the
   candidates are listed.
4. **PageRank walk.** P_R^PR = γ P_R^SW + (1 − γ) 1 a_R^T, so every stay probability is
   γ deg_R(i)/(d_i + x_i) + (1 − γ) Σ_{j∈R} a_j: the same minimizer as the simple walk with the
   same α. The personalization vector a is defined on the whole graph: `person=0` uniform,
   `1` proportional to the size of the strongly connected component of the node, `2` half and
   half, `3` proportional to the degree (the directed experiments of the paper use `3`).

deg_R(i) counts the red neighbours of i in the red core. A red node already linked to every
blue node is not a candidate and is not in the core, so its red neighbours do not count it.
None of the six benchmark datasets has such a node, no node of S-br has as many neighbours as
|B|, and under the PageRank walk (Twitter, Gplus) the core contains all of R.
`python/test_parity.py` compares PARITY with exhaustive enumeration on graphs without such nodes.

## Evaluation (`python/evaluation.py`)

- `exact_scores` inserts the first 0, b/10, ..., b links and computes the hitting time of every
  red node: by `compute_exact_HT_rtoB` of Adriaens et al. under the simple walk (the function
  that also evaluates every baseline), by a dense solve of (I − P_RR) h = 1 under the PageRank
  walk. f_avg and f_max are over all of R; `steadyVec` weights the red core by its stationary
  distribution.
- `one_step_objective` computes s_max(x), s_min(x), κ(x) = (1 − s_min)/(1 − s_max), Ψ_α(x)
  (`f_alpha`) and Φ_α(x) (`escape`) from the degrees and the counts x_i alone.
- `escape_radius` is hor_R = max_{i∈R} d(i, B), by one breadth-first search from B on the
  reversed graph; `perron_root_R` is λ(0), the Perron root of P_R(0).

## Result files (`results/raw/`)

| File | Content |
|---|---|
| `<dataset>/fullRes[-seed<K>]_<stamp>.json` | per method: `kvect` (budgets), `averages` (f_avg), `maxVec` (f_max), `steadyVec`, `runtime` (seconds) |
| `<dataset>/edgeAdditions[-seed<K>]_<stamp>.json` | the graph (`Graph`, `R`, `B`) and the ordered links of PARITY, Greedy+, RePBubLik and ROV |
| `<dataset>/fullResBig-dir_<stamp>.json` | PARITY^↑: f_avg, f_max and the one-step quantities |
| `<dataset>/statistics[-dir]_<stamp>.json` | the statistics of Table 2 |
| `large/<graph>-largeRes-{rand,met,dir-rand}_<stamp>.json` | PARITY on the large graphs: the one-step quantities and the runtime |
| `factors/<dataset>.json`, `large_hitting_time/<instance>_<stamps>.json`, `decoy/` | outputs of `cpp/parity run` |

The keys of the methods are `OPT` (PARITY), `OPT-stationary` (PARITY with α the stationary
distribution), `Greedy` (Greedy+), `Reppublik` (RePBubLik), `ROV`, `baseline` (PR), `RC`
(N-RCN) and `WRC` (N-RWCN). The runtime of RePBubLik, N-RCN and N-RWCN includes the bubble
radius and the centralities of the red nodes. The runtime of PARITY includes the listing of
the candidates and the conversion of the adjacency matrix.

## The C++ implementation (`cpp/`)

A dependency-free C++17 program, `cpp/parity`, used for the experiments on synthetic graphs, for
the approximation factors and for the Monte Carlo estimates on the large graphs.

| File | Content |
|---|---|
| `src/graph.hpp` | CSR graph, instance I/O, connected and strongly connected components, multi-source BFS for hor_R |
| `src/parity.hpp` | the walk models, the red core (the three cases of `parity()` above), α, the greedy allocation with the tie-breaking of `heapq` |
| `src/diagnostics.hpp` | s_max, s_min, κ, Φ_α; the ℓ-step escape β^(ℓ) and ρ; hor_R; λ(0); the approximation factors |
| `src/hitting.hpp` | exact hitting times (conjugate gradient, BiCGSTAB, fixed point, dense solve), the walk sampler, the Monte Carlo estimate of f_avg, greedy on the hitting time and exhaustive enumeration as references |
| `src/gen.hpp` | the instance families `gateway`, `chain`, `twoscale` and `decoy` |
| `src/main.cpp` | `parity gen`, `parity run`, `parity selftest` |

`parity run --edges F --colors F` reads an instance written by `cpp/tools/export_instance.py`:
one link `u v` per line, and one color `r`/`b` per line, the node index being the line number.
The node indices are those of the Python implementation, so the two can be compared node by
node: `cpp/tools/validate_vs_python.py` checks that they insert the same links in the same order
and give the same one-step quantities and hitting times. `parity selftest` checks the program
against the statements of the paper on generated instances.

A solution is the vector x, and inserting a link between R and B changes only the degree of its
red endpoint. The graph is therefore never modified: evaluating a solution only changes the
degrees, which makes the exhaustive enumeration of the Decoy experiment feasible.

## Changes with respect to the code that produced the paper

The experiments were run with the research version of this code. This repository reorganizes
it and changes nothing in the computation: on Math and Tech with `--seed 0` and
`PYTHONHASHSEED=0`, both versions give the same `fullRes`, `fullResBig-dir` and `statistics`
files, except for the runtimes. Two outputs differ:

- In the research version, the log of the links of Greedy+ was not reset between datasets, so
  when one run processed several datasets the log of each dataset was preceded by the links of
  the previous ones; the figures used the last b links of the log. Here each dataset has its own
  log.
- The key `pesonalization` of `fullResBig-dir` is now `personalization`.
