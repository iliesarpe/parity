<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo-dark.svg">
    <img src="docs/logo-light.svg" width="300" alt="PARITY logo: two hexagonal groups of nodes, R and B, colored along the viridis colormap, and the three links that PARITY inserts from R into B">
  </picture>
</p>

# PARITY: optimal link insertions for random-walk escape

[![tests](https://github.com/iliesarpe/parity/actions/workflows/tests.yml/badge.svg)](https://github.com/iliesarpe/parity/actions/workflows/tests.yml)
[![KDD 2027](https://img.shields.io/badge/KDD-2027-4b44ce.svg)](#citation)
[![arXiv](https://img.shields.io/badge/arXiv-2612.26490-b31b1b.svg)](https://arxiv.org/abs/2612.26490)
[![Python 3.8](https://img.shields.io/badge/python-3.8-3776AB.svg?logo=python&logoColor=white)](container/environment.yml)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus)](cpp/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**[Reproducing the paper](REPRODUCE.md)** | **[Implementation notes](docs/IMPLEMENTATION.md)** | **[Citation](#citation)**

Code of the paper **"Optimizing Expected Random-Walk Escape via Link Insertions"**
(Gionis, Mazzetto and Sarpe, KDD 2027).

Given a graph $G$ whose nodes are partitioned into two groups $R$ and $B$, a random walk and a
budget $b$, the *expected one-step escape problem* (OSEP) asks for at most $b$ links in
$R \times B$ that maximize the expected one-step escape probability from $R$ to $B$. 
Where each node is weighted by an importance distribution $\mathbf{q}$ over $R$ (e.g., PageRank). 
In our work, we design **PARITY**: an optimal greedy algorithm for the new formulation. 
PARITY works on directed and undirected graphs and for a broad class of random-walk models.
The repository implements PARITY in Python (`python/parity.py`) and C++ (`cpp/`). 
The code provides the implementation of the experiments performed in our the paper.

## Citation

```bibtex
@inproceedings{gionis2027parity,
  title     = {Optimizing Expected Random-Walk Escape via Link Insertions},
  author    = {Gionis, Aristides and Mazzetto, Alessio and Sarpe, Ilie},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '27)},
  year      = {2027},
  doi       = {10.1145/3862868.3871297}
}
```

## Simple example

```sh
conda env create -f container/environment.yml && conda activate parity
cd python
python -c "
import networkx as nx
from parity import parity
G = nx.karate_club_graph()
colors = ['red' if G.nodes[v]['club'] == 'Mr. Hi' else 'blue' for v in G]
links, alpha = parity(nx.adjacency_matrix(G), colors, 5, imp_dist='uniform')
print(links)"
```

The command processes the two clubs of Zachary's Karate Club as $R$ and $B$ and prints the 5 link insertions
(red node, blue node) that maximize the expected one-step escape probability under the simple random walk,
with $\mathbf{q}$ uniform over $R$:

```
[(11, 9), (12, 9), (16, 9), (17, 9), (21, 9)]
```

## Methods included

| Method | Where | Description |
|---|---|---|
| PARITY | `python/parity.py`, `parity(A, colors, budget, ...)` | simple random walk (`directed=False/True`) or personalized PageRank walk (`pagerank=True`, `damping`, `person`); importance distribution `imp_dist` = `'uniform'`, `'stationary'`, `'triangle'` or a dictionary |
| PARITY (C++) | `cpp/parity run` | the same algorithm, with exact hitting times (`--hitting exact`), Monte Carlo estimates of $f_{\mathrm{avg}}$ (`--mc`), the one-step and $\ell$-step approximation factors, and an exhaustive reference optimum (`--reference brute`) |
| Baselines | `python/run_experiments.py` | Greedy+, RePBubLik, ROV, PR, N-RCN and N-RWCN, run with the code of Adriaens et al. (KDD 2023); see [python/baselines/PROVENANCE.md](python/baselines/PROVENANCE.md) |

`cpp/parity --help` lists all the options of the C++ program; `cpp/parity selftest` performs unit
tests on small synthetic graphs (not part of the experiments of the paper).

## Installation

The Python code requires Python 3.8 with NetworkX 2.1, NumPy, SciPy, pandas, Matplotlib,
seaborn, Cython and pymetis (`container/environment.yml`). The C++ code requires only a C++17
compiler:

```sh
make -C cpp && cpp/parity selftest
```

The experiments also require LaTeX for the figures and `git` for the baselines; the Apptainer
image `container/parity.def` provides everything:

```sh
./reproduce.sh container    # builds parity.sif
./reproduce.sh test         # unit tests and the self-test of cpp/parity
./reproduce.sh smoke        # small end-to-end run
```

Set `PARITY_NO_CONTAINER=1` (and `PYTHON=...`) to run the same commands on the host.

## Reproducing the paper

```sh
./reproduce.sh data             # datasets and baselines
./reproduce.sh run small        # benchmark datasets and synthetic graphs
./reproduce.sh submit large     # large graphs (SLURM)
./reproduce.sh report all       # every figure and table, in results/paper/
```

[REPRODUCE.md](REPRODUCE.md) lists which experiment produces which figure or table, the
datasets, the parameters, and the hardware of the paper.

## License

MIT, see [LICENSE](LICENSE). The code of Adriaens et al., which contains the baselines, has no
license and is not redistributed: `scripts/fetch_baselines.sh` downloads it from its authors and
applies `python/baselines/upstream.patch`
(see [python/baselines/PROVENANCE.md](python/baselines/PROVENANCE.md)).
