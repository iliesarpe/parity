#!/usr/bin/env bash
# Average hitting time on the large graphs (Appendix): a Monte Carlo estimate of f_avg at the
# solutions of PARITY on the four large instances of Table 2, and at random allocations of the
# same budget (the control).
#
#   cpp/experiments/large_hitting_time/run.sh <instance> [extra options of parity run]
#   instance: sbr-rnd | sbr-met | twitter | gplus
#
# Steps: (1) build cpp/parity; (2) export the instance with cpp/tools/export_instance.py (the
# partition of the Python experiments: random from random.seed(1000), or METIS) to
# results/raw/large_hitting_time/instances/<instance>_<stamp>; (3) run PARITY up to b = 40000 and
# estimate f_avg at 11 budgets, 3 Monte Carlo runs each, with 3 random allocations.
# REUSE=1 skips the export and uses the latest one. The result is
# results/raw/large_hitting_time/<instance>_<export stamp>_<run stamp>.json.
# PYTHON selects the interpreter, CXX the compiler, MC_FRAC the number of walks per Monte Carlo run
# (N = ceil(MC_FRAC * |R|), default 1).
set -euo pipefail
CPP="$(cd "$(dirname "$0")/../.." && pwd)"
REPO="$(cd "$CPP/.." && pwd)"
cd "$CPP"

INST=${1:?usage: run.sh sbr-rnd|sbr-met|twitter|gplus [parity options]}
shift
PYTHON=${PYTHON:-python3}
CXX=${CXX:-c++}
MC_FRAC=${MC_FRAC:-1.0}
RESDIR="$REPO/results/raw/large_hitting_time"
mkdir -p "$RESDIR/instances" "$RESDIR/bin"

case "$INST" in
  sbr-rnd) SRC=(--large soc-brightkite);   PART=0; DIR="";           WALK=(--walk sw) ;;
  sbr-met) SRC=(--large soc-brightkite);   PART=1; DIR="";           WALK=(--walk sw) ;;
  twitter) SRC=(--large twitter_combined); PART=0; DIR="--directed"; WALK=(--walk ppr --damping 0.85 --person 3) ;;
  gplus)   SRC=(--large gplus_combined);   PART=0; DIR="--directed"; WALK=(--walk ppr --damping 0.85 --person 3) ;;
  *) echo "unknown instance '$INST'" >&2; exit 1 ;;
esac

# (1) one binary per job, so that concurrent jobs on a shared file system do not overwrite
# each other; no -march=native, since the build and the compute nodes may differ.
BIN="$RESDIR/bin/parity-${SLURM_JOB_ID:-local}"
"$CXX" -std=c++17 -O3 -Wall src/main.cpp -o "$BIN" -pthread
trap 'rm -f "$BIN"' EXIT

# (2) export, then use the latest export
if [[ "${REUSE:-0}" != 1 ]]; then
  "$PYTHON" tools/export_instance.py "${SRC[@]}" --part "$PART" $DIR \
      --out "$RESDIR/instances/${INST}_$(date +%Y%m%d-%H%M%S)"
fi
PREFIX=$( (ls -1 "$RESDIR/instances/${INST}"_*.colors 2>/dev/null || true) | sort | tail -n 1)
PREFIX=${PREFIX%.colors}
if [[ -z "$PREFIX" || ! -s "$PREFIX.edges" ]]; then
  echo "no export of $INST in $RESDIR/instances/ (run without REUSE=1)" >&2; exit 1
fi
STAMP=${PREFIX##*_}
# |R|, |B| and the links between R and B, to compare with Table 2
RB=$(awk 'NR==FNR{c[NR-1]=$1; next} !/^#/{if (c[$1]=="r" && c[$2]=="b") rb++; if (c[$1]=="b" && c[$2]=="r") br++}
          END{print rb+0, br+0}' "$PREFIX.colors" "$PREFIX.edges")
set -- $RB "$@"; RtoB=$1; BtoR=$2; shift 2
if [[ -n "$DIR" ]]; then RBMSG="R->B=$RtoB B->R=$BtoR"; else RBMSG="|E|_RB=$((RtoB + BtoR))"; fi
echo "using $PREFIX: |R|=$(grep -c '^r' "$PREFIX.colors") |B|=$(grep -c '^b' "$PREFIX.colors") $RBMSG"
echo "  Table 2 (|R|/|B|/|E|_RB): sbr-rnd 45246/11493/67755, sbr-met 28369/28370/18178, twitter 54737/13676/410554, gplus 55565/13936/2509144"

# (3) PARITY and the Monte Carlo estimates; f_avg is not solved exactly (--hitting none)
RES="$RESDIR/${INST}_${STAMP}_$(date +%Y%m%d-%H%M%S).json"
"$BIN" run --edges "$PREFIX.edges" --colors "$PREFIX.colors" $DIR "${WALK[@]}" --impdist uniform \
    --budget 40000 --checkpoints 10 --hitting none \
    --mc --mc-frac "$MC_FRAC" --mc-runs 3 --max-steps 1000000 --random-control --control-seeds 3 \
    "$@" --out "$RES"
echo "wrote $RES"
