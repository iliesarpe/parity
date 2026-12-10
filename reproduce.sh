#!/bin/bash
# Reproduces the experiments of the paper. See REPRODUCE.md.
#
#   ./reproduce.sh container            build the Apptainer image parity.sif
#   ./reproduce.sh data [NAME...]       download the datasets into data/ and the baselines
#                                       into python/baselines/upstream/
#   ./reproduce.sh test                 unit tests and the self-test of cpp/parity
#   ./reproduce.sh smoke                a small end-to-end run to test the setup
#   ./reproduce.sh run    EXP|small|large   the steps of EXP on this machine
#   ./reproduce.sh submit EXP|small|large   EXP as a SLURM job
#   ./reproduce.sh report EXP|all       figures and tables, written to results/paper/
#
#   small: benchmark seeds directed factors decoy
#   large: scalability hitting-time
#
# Every command runs in the image (PARITY_SIF, default ./parity.sif); set
# PARITY_NO_CONTAINER=1 (and PYTHON) to run on the host instead.
set -e
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$REPO"
source scripts/common.sh

SMALL="benchmark seeds directed factors decoy"
LARGE="scalability hitting-time"
# memory of each SLURM job (the paper: 20 GB per run, 100 GB for the large graphs)
mem() {
   case $1 in
      scalability|hitting-time) echo 120G ;;
      *) echo 20G ;;
   esac
}

usage() { sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }

run() {
   case $1 in
      small) for e in $SMALL; do run "$e"; done ;;
      large) for e in $LARGE; do run "$e"; done ;;
      *) par bash scripts/experiment.sh "$1" ;;
   esac
}

submit() {
   mkdir -p logs
   case $1 in
      small) for e in $SMALL; do submit "$e"; done ;;
      large) for e in $LARGE; do submit "$e"; done ;;
      *) sbatch --job-name="parity-$1" --mem="$(mem "$1")" slurm/experiment.slurm "$1" ;;
   esac
}

data() {
   par bash scripts/fetch_baselines.sh
   par $PY python/download_data.py "$@"
}

tests() {
   par make -C cpp parity
   par cpp/parity selftest
   par $PY -m unittest discover -s python -p 'test_*.py' -v
}

smoke() {
   # PARITY in C++ and in Python on a fixed Decoy instance, link by link; then, if the
   # benchmark datasets and the baselines are present, the whole pipeline on Tech with b = 20
   tests
   local inst=cpp/experiments/decoy/instances/DECOY-k2-hub-s0
   par $PY cpp/tools/validate_vs_python.py --edges $inst.edges --colors $inst.colors \
      --budget 15 --skip-hitting
   if [ -d data/tech_mil ] && [ -d python/baselines/upstream ]; then
      par $PY python/run_experiments.py --type small --mode undirected --dataset tech_mil \
         --budget 20 --seed 0 --out-dir results/smoke
      echo "smoke run complete: results/smoke/tech_mil/"
   else
      echo "smoke run complete (run ./reproduce.sh data for the run on Tech)"
   fi
}

cmd=${1:-}; shift || true
case $cmd in
   container) apptainer build --fakeroot "$IMAGE" container/parity.def ;;
   data) data "$@" ;;
   test) tests ;;
   smoke) smoke ;;
   run) run "${1:?EXP required}" ;;
   submit) submit "${1:?EXP required}" ;;
   report) par bash scripts/report.sh "${@:-all}" ;;
   *) usage ;;
esac
