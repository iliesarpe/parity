#!/usr/bin/env bash
# Certified approximation factors (Appendix, figure of the factors) and the column rho(0) of
# Table 2 on the six benchmark datasets: PARITY with the budgets of the experiments of Section 6
# (python/run_experiments.py, SMALL_BUDGETS), evaluated every b/10 on the largest connected
# component under the simple random walk, with ell = hor_R and the exact f_avg (dense solve).
# The large graphs use the results of cpp/experiments/large_hitting_time/run.sh.
#
#   cpp/experiments/factors/run.sh [extra options of parity run]
#
# Writes results/raw/factors/<dataset>.json. REUSE=1 skips the export of the instances.
# PYTHON selects the interpreter, CXX the compiler.
set -euo pipefail
CPP="$(cd "$(dirname "$0")/../.." && pwd)"
REPO="$(cd "$CPP/.." && pwd)"
cd "$CPP"

PYTHON=${PYTHON:-python3}
CXX=${CXX:-c++}
RESDIR="$REPO/results/raw/factors"
mkdir -p "$RESDIR/instances" "$RESDIR/bin"

TOPICS=(guns math_tech tech_mil abortion polblogs sociology)
BUDGETS=(600 300 100 5000 5000 5000)

BIN="$RESDIR/bin/parity-${SLURM_JOB_ID:-local}"
"$CXX" -std=c++17 -O3 -Wall src/main.cpp -o "$BIN" -pthread
trap 'rm -f "$BIN"' EXIT

echo "Table 2 (|V|/|R|/|B|/|E|_RB): guns 251/134/117/132, math_tech 171/160/11/16, tech_mil 88/25/63/56,"
echo "  abortion 604/208/396/232, polblogs 1222/636/586/1575, sociology 3236/648/2588/430"
for i in "${!TOPICS[@]}"; do
  TOPIC=${TOPICS[$i]}
  PREFIX="$RESDIR/instances/$TOPIC"
  if [[ "${REUSE:-0}" != 1 || ! -s "$PREFIX.edges" ]]; then
    "$PYTHON" tools/export_instance.py --topic "$TOPIC" --out "$PREFIX"
  fi
  RB=$(awk 'NR==FNR{c[NR-1]=$1; next} !/^#/{if (c[$1] != c[$2]) rb++} END{print rb+0}' \
         "$PREFIX.colors" "$PREFIX.edges")
  echo "$TOPIC: |V|=$(wc -l < "$PREFIX.colors" | tr -d ' ') |R|=$(grep -c '^r' "$PREFIX.colors")" \
       "|B|=$(grep -c '^b' "$PREFIX.colors") |E|_RB=$RB"
  "$BIN" run --edges "$PREFIX.edges" --colors "$PREFIX.colors" --walk sw --impdist uniform \
      --budget "${BUDGETS[$i]}" --checkpoints 10 --hitting exact --solver dense \
      "$@" --out "$RESDIR/$TOPIC.json"
done
echo "wrote $RESDIR/<dataset>.json"
