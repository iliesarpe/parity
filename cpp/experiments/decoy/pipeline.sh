#!/usr/bin/env bash
# DECOY, exact references only. Three stages, run one at a time:
#   1  generate the instances and fix them on disk (inst/)
#   2  run PARITY alone, measure b* = first budget with s_max(x*) < 1, fix b_max = b* + 4
#      per configuration (largest b* over the seeds) and the enumeration cost (bstar.tsv)
#   3  exhaustive optimum of f_Avg at every b <= b_max, plus all PARITY statistics (res/)
# Usage: make -C cpp && cpp/experiments/decoy/pipeline.sh <stage> [jobs]
# Output goes to $DECOY_DIR (default results/raw/decoy at the root of the repository). Every
# stage keeps the files already there, so a rerun into the same directory recomputes nothing.
# Instances are generated with std::mt19937_64 + std::uniform_int_distribution, whose output is
# implementation-defined: another standard library (e.g. libstdc++ on the cluster vs libc++ on
# macOS) can give different graphs for the same seed. To reproduce the reported numbers, run
# stages 2-3 on the fixed instances in cpp/experiments/decoy/instances/ (run.sh copies them).
set -euo pipefail
cd "$(dirname "$0")/../.."
STAGE=${1:?stage 1, 2 or 3}
JOBS=${2:-10}
D=${DECOY_DIR:-$PWD/../results/raw/decoy}
mkdir -p "$D/inst" "$D/parity" "$D/res"

KS="2 4 6"; VARIANTS="hub blob"; SEEDS="0 1 2 3 4"
# Fixed parameters: s=5, d=3, c_x=1, |B|=60.
GEN=(--family decoy --blob 5 --deg-blob 3 --cross 1 --nb 60)
RUN=(--impdist uniform --walk sw --solver dense)
BPROBE=40   # stage 2 budget; b* must lie below it
# Stage 3 skips these: b* = 22-25 needs b_max = 29, i.e. ~8e9 points per instance (k=6 is kept
# for class hub only).
EXCLUDE="DECOY-k6-blob"

case $STAGE in
1)
  for k in $KS; do for at in $VARIANTS; do for s in $SEEDS; do
    name=DECOY-k$k-$at-s$s
    [ -s "$D/inst/$name.edges" ] && { echo "exists, kept: $name"; continue; }
    ./parity gen "${GEN[@]}" --decoys "$k" --decoy-at "$at" --seed "$s" \
        --out "$D/inst/$name" > /dev/null
  done; done; done
  ls "$D/inst"/*.edges | wc -l ;;
2)
  for f in "$D/inst"/*.edges; do
    name=$(basename "$f" .edges)
    ./parity run --edges "$f" --colors "$D/inst/$name.colors" "${RUN[@]}" \
        --budget $BPROBE --checkpoints $BPROBE --hitting none --reference none \
        --out "$D/parity/$name.json" > /dev/null
  done
  python3 - "$D" <<'EOF'
import json, glob, math, re, sys
D = sys.argv[1]
cfg = {}
for f in sorted(glob.glob(f"{D}/parity/*.json")):
    g = json.load(open(f))
    assert g["core_size"] == g["n_red"], f"{f}: core != R"
    assert not g["capacity_bound"], f"{f}: capacity binds"
    bs = [k for k, s in zip(g["kvect"], g["s_max"]) if s < 1.0]
    if not bs: sys.exit(f"{f}: b* not reached within the probe budget")
    c = re.sub(r"-s\d+\.json$", "", f.split("/")[-1])
    cfg.setdefault(c, []).append((bs[0], g["n_red"], g["hor_R"]))
with open(f"{D}/bstar.tsv", "w") as out:
    out.write("config\t|R|\thor_R\tb*_per_seed\tb_max\tpoints_per_instance\n")
    for c, v in cfg.items():
        nR = v[0][1]; bmax = max(b for b, _, _ in v) + 4
        pts = math.comb(nR + bmax, bmax)  # all x with |x|_1 <= b_max, ignoring capacity
        line = f"{c}\t{nR}\t{sorted({h for _,_,h in v})}\t{[b for b,_,_ in v]}\t{bmax}\t{pts:.2e}"
        out.write(line + "\n"); print(line)
EOF
  ;;
3)
  [ -s "$D/bstar.tsv" ] || { echo "run stage 2 first"; exit 1; }
  one() {
    name=$1; bmax=$2
    for b in $(seq 1 "$bmax"); do
      [ -s "$D/res/$name-b$b.json" ] && continue
      ./parity run --edges "$D/inst/$name.edges" --colors "$D/inst/$name.colors" \
          --impdist uniform --walk sw --solver dense --budget "$b" \
          --reference brute --ref-objective avg --max-evals 1000000000 \
          --out "$D/res/$name-b$b.json" > /dev/null
    done
    echo "done $name"
  }
  export -f one; export D
  tail -n +2 "$D/bstar.tsv" | while IFS=$'\t' read -r c nR hor bs bmax pts; do
    case " $EXCLUDE " in *" $c "*) continue ;; esac
    for s in $SEEDS; do echo "$c-s$s $bmax"; done
  done | xargs -P "$JOBS" -L 1 bash -c 'one "$@"' _ ;;
*) echo "stage must be 1, 2 or 3"; exit 1 ;;
esac
