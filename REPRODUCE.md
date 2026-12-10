# Reproducing the paper

**[Back to the README](README.md)** | **[Implementation notes](docs/IMPLEMENTATION.md)** | **[Provenance of the baselines](python/baselines/PROVENANCE.md)**

This guide describes how to reproduce every figure and table of the paper **"Optimizing
Expected Random-Walk Escape via Link Insertions"**. All the steps are run with `./reproduce.sh`
from the root of the repository.

```sh
./reproduce.sh container            # build the Apptainer image parity.sif
./reproduce.sh data [NAME...]       # datasets into data/, baselines into python/baselines/upstream/
./reproduce.sh test                 # unit tests and the self-test of cpp/parity
./reproduce.sh smoke                # a small end-to-end run to test the setup
./reproduce.sh run    EXP|small|large   # the steps of an experiment, on this machine
./reproduce.sh submit EXP|small|large   # an experiment as a SLURM job
./reproduce.sh report EXP|all       # its figures and tables, written to results/paper/
```

`small` stands for the experiments on the benchmark datasets and on synthetic graphs
(`benchmark seeds directed factors decoy`) and `large` for those on the large graphs
(`scalability hitting-time`). The commands of each experiment are listed in
`scripts/experiment.sh`, and the commands that write its figures and tables in
`scripts/report.sh`. Raw results are written to `results/raw/`.

## Requirements

- [Apptainer](https://apptainer.org/), to build and run the image `container/parity.def`. The
  image contains Python 3.8.0 with the packages of `container/environment.yml` (NetworkX 2.1),
  `g++`, `git` and TeX Live (the figures are typeset with Libertine). Every command of
  `reproduce.sh` runs inside the image, with the repository mounted at `/workspace`. The
  variable `PARITY_SIF` specifies a different image.
- **Without Apptainer**, set `PARITY_NO_CONTAINER=1` to run on the host, with a Python
  environment created from `container/environment.yml`, a C++17 compiler, `git` and a LaTeX
  installation with the packages `libertine`, `zi4` and `newtx`. The variable `PYTHON` specifies
  the interpreter:
  ```sh
  conda env create -f container/environment.yml
  PARITY_NO_CONTAINER=1 PYTHON=$(conda run -n parity which python) ./reproduce.sh smoke
  ```
- Network access for `./reproduce.sh data`. Compute nodes of a cluster often have no outbound
  network: run `./reproduce.sh data` on a login node before `submit`.
- For `submit`: SLURM. Partition and account come from the environment
  (`export SBATCH_PARTITION=... SBATCH_ACCOUNT=...`); `reproduce.sh` sets the memory of each job
  (`mem()` in `reproduce.sh`).

## Figures and tables of the paper

Numbers refer to the extended version of the paper, including the appendix. Outputs are in
`results/paper/`.

| Figure or table | Experiment | Output |
|---|---|---|
| Fig. 1 and 6: s_max and s_min of the inserted links | `benchmark` | `figures/onestep/<Dataset>-onestep.pdf`, `legend.pdf` |
| Fig. 2 and 7: escape probability Φ_α | `benchmark` | `figures/onestep/<Dataset>-onestep-escape.pdf` |
| Fig. 3: f_avg and f_max | `benchmark`, `seeds` | `figures/objund/<Dataset>.pdf`, `legend.pdf` |
| Fig. 4 and 9: runtime | `benchmark`, `directed` | `figures/runtime/<Dataset>.pdf` |
| Fig. 5: Twitter and Gplus | `scalability` | `figures/large/Twitter-Gplus.pdf`, `legend-dir.pdf` |
| Fig. 8: PARITY on the directed graphs | `directed` | `figures/onestep/<Dataset>-onestep-dir.pdf`, `legend-onestep-dir.pdf` |
| Fig. 10: S-br | `scalability` | `figures/large/S-br.pdf`, `legend.pdf` |
| Fig. 11: approximation factors | `factors`, `hitting-time` | `figures/factors/factors.pdf`, `legend-factors.pdf` |
| Fig. 13: f_avg on the large graphs | `hitting-time` | `figures/large_hitting_time/favg.pdf`, `legend.pdf` |
| Table 2: datasets | `benchmark`, `scalability`, `factors` | `tables/tab_datasets.tex`, `tables/rho0.tex` (the column ρ(0)) |
| Table 3: the Decoy family | `decoy` | `tables/decoyExact.tex` |
| number of seeded runs (Section 6) | `seeds` | `tables/seedvar.tex` |

Fig. 12 (the Decoy construction) is a drawing. On Guns, Math and Tech, Fig. 3 shows the mean
and the standard deviation over the seeded runs (`seeds`); the other figures use the single run
of `benchmark`. Some reports read the outputs of several experiments: run `report all` after all
of them, or `report` each experiment after those it reads.

## Experiments

**Benchmark datasets and synthetic graphs.**

- `benchmark` (Q1, Q2): PARITY with the uniform importance distribution α = u_R and the
  baselines Greedy+, RePBubLik, ROV, PR, N-RCN and N-RWCN, on the six benchmark datasets as
  undirected graphs under the simple random walk, with budgets b = 600 (Guns), 300 (Math), 100
  (Tech) and 5000 (Abortion, PolBlog, Sociology). Every method is evaluated at
  b/10, 2b/10, ..., b by the exact hitting times (f_avg, f_max); PARITY, Greedy+, RePBubLik and
  ROV also by their one-step quantities (s_max, s_min, Φ_α), recomputed from the logged
  sequences of links. The baselines run with the default parameters of their code (walks of
  length t = 15, threshold 2 on the bubble radius, the top 10% most central red nodes).
- `seeds`: the same on Guns, Math and Tech with the seeds 0, ..., 9 of the random generators of
  the baselines (`PARITY_SEEDS` changes the number of runs). PARITY is deterministic.
- `directed` (PARITY^↑): PARITY on the six datasets as directed graphs, on their largest strongly
  connected component, under the personalized PageRank walk with damping factor γ = 0.85 and the
  personalization vector proportional to the degree of the nodes (`PERSON = 3` in
  `python/run_experiments.py`), with α = u_R and the budgets above.
- `factors`: the C++ PARITY on the six datasets with the budgets above, under the simple random
  walk, evaluated at b/10, ..., b with the exact f_avg and the certified approximation factors
  of the one-step and the ℓ-step analysis, ℓ = hor_R. Also gives ρ(0) for Table 2.
- `decoy` (Q4): the 30 instances of the Decoy family in `cpp/experiments/decoy/instances/`
  (k ∈ {2, 4, 6} decoys, classes `hub` and `blob`, seeds 0-4; blob of 5 nodes of degree 3, one
  link to B, |B| = 60). Stage 2 runs PARITY up to b = 40 to find b*, the first budget with
  s_max(x*) < 1 (`bstar.tsv`); stage 3 computes the exact optimum of f_avg by exhaustive
  enumeration at every b ≤ b* + 4, except for k = 6, class `blob`. The instances are shipped
  because the generator uses `std::uniform_int_distribution`, whose output depends on the C++
  standard library; `cpp/experiments/decoy/run.sh --regen` regenerates them from their seeds.

**Large graphs** (the paper used one machine with 4× Intel Xeon Gold 6252N CPUs and 3 TB RAM, in
the Apptainer image).

- `scalability` (Q3): PARITY with b = 40,000 on S-br with the random and with the METIS
  partition (simple random walk; α = u_R, and α equal to the stationary distribution, which the
  figures do not show), and on Twitter and Gplus as directed graphs (personalized PageRank walk
  as in `directed`, α = u_R). Every run is evaluated by its one-step quantities at
  b/10, ..., b; no hitting time is computed. PARITY converts the adjacency matrix to a dense one,
  which takes 8 n² bytes (about 26 GB on S-br and 39 GB on Gplus).
- `hitting-time` (Q5): the C++ PARITY on the same four instances with b = 40,000 and a Monte Carlo
  estimate of f_avg at 11 budgets: 3 runs of |R| walks started uniformly in R, cut after 10⁶
  steps, at the solution of PARITY and at 3 random allocations of the same budget.

The random partition of the large graphs assigns each node to R with probability 0.8 in the
order in which the nodes appear in the edge list, after `random.seed(1000)`; the METIS
partition is the bipartition of `pymetis.part_graph(2, ...)`. Both are computed by
`python/datasets.py` and give the |R| and |B| of Table 2.

In the paper every run was single-threaded, with a limit of 20 GB of memory and 2 hours, and of
100 GB and 6 hours on the large graphs.

**Determinism.** `PYTHONHASHSEED` is fixed to 0: the node labels of Math and Tech are strings,
and the loader of the benchmark datasets builds each graph from a Python set, so without a fixed
hash seed the order of the nodes changes between runs, and with it the tie-breaking of every
method. With a fixed hash seed and `--seed`, two runs give the same f_avg and f_max for every
method; the order of a few links of RePBubLik with the same score may still differ. Without
`--seed` (the experiment `benchmark`) the randomized baselines change between runs; the spread
over 10 seeds is in `tables/seedvar.tex`. Runtimes depend on the hardware.

## Datasets

`./reproduce.sh data` runs `scripts/fetch_baselines.sh` and `python/download_data.py`, which
writes the datasets to `data/`.

| Dataset | Source | Used by |
|---|---|---|
| Guns, Math, Tech, Abortion, PolBlog, Sociology | Haddadan et al. (WSDM 2021), [Google Drive folder of the authors](https://drive.google.com/drive/folders/18XEFWgdx50lSlRY5EtnOzYToQt0j9f4W) | `benchmark`, `seeds`, `directed`, `factors` |
| S-br (soc-brightkite) | [Network Repository](https://nrvis.com/download/data/soc/soc-brightkite.zip) | `scalability`, `hitting-time` |
| Twitter (twitter_combined) | [SNAP](https://snap.stanford.edu/data/twitter_combined.txt.gz) | `scalability`, `hitting-time` |
| Gplus (gplus_combined) | [SNAP](https://snap.stanford.edu/data/gplus_combined.txt.gz) | `scalability`, `hitting-time` |

The benchmark datasets come with the partition R/B (`<topic>_red_pre_labeled_nodes.tsv`,
`<topic>_blue_pre_labeled_nodes.tsv`); the download needs the package `gdown`. If it fails,
download the folder by hand and place the six folders `guns`, `math_tech`, `tech_mil`,
`abortion`, `polblogs` and `sociology` in `data/`. Every graph is restricted to its largest
(strongly) connected component, and nodes without neighbours are removed.
