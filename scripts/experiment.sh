#!/bin/bash
# Runs all the steps of one experiment, from the root of the repository. Called through par by
# reproduce.sh and slurm/experiment.slurm; REPRODUCE.md lists what each experiment computes and
# which figures and tables it feeds.
#
#   scripts/experiment.sh EXP      EXP is one of the experiments listed below
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib}
RUN="$PY python/run_experiments.py"
SEEDS=${PARITY_SEEDS:-10}

case ${1:-} in
   # --- benchmark datasets and synthetic graphs -------------------------------------------
   benchmark)   # PARITY and every baseline, undirected, the six benchmark datasets
      $RUN --type small --mode undirected ;;
   seeds)       # repeated runs of the baselines on Guns, Math and Tech, seeds 0 .. SEEDS-1
      for ((s = 0; s < SEEDS; s++)); do
         $RUN --type small --mode undirected --dataset guns,math_tech,tech_mil --seed "$s"
      done ;;
   directed)    # PARITY^up: PARITY on the directed graphs, personalized PageRank walk
      $RUN --type small --mode directed ;;
   factors)     # approximation factors and rho(0) on the benchmark datasets (C++)
      PYTHON=$PY cpp/experiments/factors/run.sh ;;
   decoy)       # the Decoy family (C++)
      PYTHON=$PY cpp/experiments/decoy/run.sh ;;
   # --- large graphs ------------------------------------------------------------------------
   scalability) # PARITY on S-br (random and METIS partition), Twitter and Gplus
      $RUN --type large --mode undirected
      $RUN --type large --mode directed ;;
   hitting-time) # Monte Carlo estimate of f_avg on the large graphs (C++)
      for inst in sbr-rnd sbr-met twitter gplus; do
         PYTHON=$PY cpp/experiments/large_hitting_time/run.sh "$inst"
      done ;;
   *)
      sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'
      echo "experiments: benchmark seeds directed factors decoy scalability hitting-time" >&2
      exit 2 ;;
esac
