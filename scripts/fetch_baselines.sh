#!/bin/bash
# Downloads the code of Adriaens et al. (KDD 2023), which contains the baselines Greedy+,
# RePBubLik, ROV, PR, N-RCN and N-RWCN and the loader of the benchmark datasets, at the commit
# used in the paper, applies python/baselines/upstream.patch and compiles its Cython random
# walks. The code is not redistributed here: it has no license. See
# python/baselines/PROVENANCE.md for what the patch changes.
#
#   scripts/fetch_baselines.sh          writes python/baselines/upstream/
#
# PYTHON selects the interpreter that compiles the extension (default: python3).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
URL=https://github.com/HonglianWang/Minimizing-Hitting-Time-between-Disparate-Groups-with-Shortcut-Edges.git
COMMIT=ffe2ef8741d26e0542f5837c48806bf588ea84e7
DEST="$REPO/python/baselines/upstream"
PY=${PYTHON:-python3}

if [ -d "$DEST/.git" ] && [ "$(git -C "$DEST" rev-parse HEAD)" = "$COMMIT" ] \
      && git -C "$DEST" apply --reverse --check "$REPO/python/baselines/upstream.patch" 2>/dev/null; then
   echo "baselines already in $DEST (commit $COMMIT, patched)"
else
   rm -rf "$DEST"
   git clone --quiet "$URL" "$DEST"
   git -C "$DEST" -c advice.detachedHead=false checkout --quiet "$COMMIT"
   git -C "$DEST" apply "$REPO/python/baselines/upstream.patch"
   echo "baselines cloned into $DEST (commit $COMMIT) and patched"
fi
(cd "$DEST" && "$PY" setup.py > build.log 2>&1) || { cat "$DEST/build.log" >&2; exit 1; }
ls "$DEST"/random_walks*.so > /dev/null
echo "compiled $DEST/random_walks"
