#!/usr/bin/env bash
# The Decoy experiment (Appendix, synthetic experiments), from the build to the table.
#
#   cpp/experiments/decoy/run.sh [OUT_DIR] [JOBS] [--regen]
#
#   OUT_DIR  output directory (default: results/raw/decoy at the root of the repository).
#            A rerun into the same directory recomputes only what is missing.
#   JOBS     parallel jobs for stage 3 (default 10)
#   --regen  regenerate the instances from their seeds instead of copying the fixed ones in
#            cpp/experiments/decoy/instances/. The generator uses std::uniform_int_distribution,
#            whose output depends on the C++ standard library, so another platform may give
#            other graphs than the ones of the paper.
#
# Steps: build, self-test, instances, stage 2 (PARITY alone, b*), stage 3 (exhaustive optimum of
# f_avg up to b* + 4), summary (decoyExact.tex in OUT_DIR). Stops at the first failure.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CPP="$(cd "$HERE/../.." && pwd)"
cd "$CPP"

REGEN=0
ARGS=()
for a in "$@"; do
  if [ "$a" = "--regen" ]; then REGEN=1; else ARGS+=("$a"); fi
done
OUT=${ARGS[0]:-$CPP/../results/raw/decoy}
JOBS=${ARGS[1]:-10}
case $OUT in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT"
LOG="$OUT/run.log"
echo "output: $OUT"
step() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

step "build"
make >> "$LOG" 2>&1

step "self-test"
./parity selftest > "$OUT/selftest.txt" 2>&1
tail -1 "$OUT/selftest.txt" | tee -a "$LOG"
grep -q "(0 failures)" "$OUT/selftest.txt" || { echo "self-test failed, see $OUT/selftest.txt" >&2; exit 1; }

export DECOY_DIR="$OUT"
if [ $REGEN -eq 1 ]; then
  step "stage 1: generate the instances"
  "$HERE/pipeline.sh" 1 >> "$LOG" 2>&1
else
  step "stage 1: copy the fixed instances from cpp/experiments/decoy/instances/"
  mkdir -p "$OUT/inst"
  cp "$HERE"/instances/*.edges "$HERE"/instances/*.colors "$OUT/inst/"
fi
echo "  $(ls "$OUT"/inst/*.edges | wc -l | tr -d ' ') instances" | tee -a "$LOG"

step "stage 2: PARITY alone, b*"
"$HERE/pipeline.sh" 2 >> "$LOG" 2>&1
tee -a "$LOG" < "$OUT/bstar.tsv"
if [ $REGEN -eq 0 ] && ! diff -q "$OUT/bstar.tsv" "$HERE/bstar.tsv" > /dev/null; then
  echo "warning: b* differs from the one of the paper (cpp/experiments/decoy/bstar.tsv)" | tee -a "$LOG"
fi

step "stage 3: exhaustive optimum up to b* + 4 ($JOBS jobs)"
"$HERE/pipeline.sh" 3 "$JOBS" >> "$LOG" 2>&1

step "summary"
"${PYTHON:-python3}" "$HERE/summarize.py" "$OUT" | tee "$OUT/summary.txt" | tee -a "$LOG"
step "done: results in $OUT/res, summary in $OUT/summary.txt"
