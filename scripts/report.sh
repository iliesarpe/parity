#!/bin/bash
# Writes the figures and tables of the paper from the outputs of the experiments, from the root
# of the repository. Called through par by reproduce.sh.
#
#   scripts/report.sh EXP...       EXP as in scripts/experiment.sh, or all
#
# Figures go to results/paper/figures/ (PARITY_FIGURES_DIR), tables to results/paper/tables/
# (PARITY_TABLES_DIR). With all, an experiment whose outputs are missing is reported and skipped.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-python}
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/matplotlib}
export PARITY_FIGURES_DIR=${PARITY_FIGURES_DIR:-$PWD/results/paper/figures}
export PARITY_TABLES_DIR=${PARITY_TABLES_DIR:-$PWD/results/paper/tables}
F=$PARITY_FIGURES_DIR
T=$PARITY_TABLES_DIR
mkdir -p "$F" "$T"

ALL="seeds benchmark directed factors decoy scalability hitting-time"

report() {
   case $1 in
      seeds)
         (cd python && $PY aggregate_seeds.py && $PY analysis.py --type seed-var) ;;
      benchmark)   # objund uses the aggregated seeds of Guns, Math and Tech if present
         (cd python && $PY plotting.py --figure objund && $PY plotting.py --figure onestep &&
          $PY analysis.py --type datasets) ;;
      directed)    # the runtime figure also needs benchmark
         (cd python && $PY plotting.py --figure onestep-dir && $PY plotting.py --figure runtime) ;;
      scalability)
         (cd python && $PY plotting.py --figure large-und && $PY plotting.py --figure large-dir) ;;
      decoy)
         $PY cpp/experiments/decoy/summarize.py results/raw/decoy "$T/decoyExact.tex" ;;
      hitting-time)
         $PY cpp/experiments/large_hitting_time/summarize.py results/raw/large_hitting_time \
            "$T/tab_large_hitting_time.tex" "$F/large_hitting_time/favg.pdf" ;;
      factors)     # also needs hitting-time (the large graphs)
         $PY cpp/tools/plot_factors.py "$F/factors/factors.pdf" &&
         $PY cpp/tools/rho_column.py "$T/rho0.tex" ;;
      *) echo "unknown experiment: $1 (one of: $ALL)" >&2; return 2 ;;
   esac
}

[ $# -gt 0 ] || set -- all
if [ "$1" = all ]; then
   failed=""
   for e in $ALL; do
      echo "== report $e"
      report "$e" || failed="$failed $e"
   done
   [ -z "$failed" ] || echo "skipped (outputs missing or incomplete):$failed"
else
   for e in "$@"; do report "$e" || exit 1; done
fi
echo "figures in $F, tables in $T"
