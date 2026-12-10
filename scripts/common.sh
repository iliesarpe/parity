# Sourced by reproduce.sh and slurm/experiment.slurm, with REPO set to the root of the
# repository. Defines par, which runs a command from the root of the repository inside the
# Apptainer image (or on the host when PARITY_NO_CONTAINER=1), and PY, the Python interpreter
# to call through it.
#
#   PARITY_SIF            the image (default: <repo>/parity.sif)
#   PARITY_NO_CONTAINER   1 to run on the host instead of in the image
#   PYTHON                the host interpreter when PARITY_NO_CONTAINER=1 (default: python3)
#
# PYTHONHASHSEED is fixed: the node labels of the benchmark datasets are strings, and the
# loader of the code of Adriaens et al. builds the graph from a Python set, so without a fixed
# seed the order of the nodes (and with it the tie-breaking of every method) changes between runs.

: "${REPO:?REPO must be set to the root of the repository}"
IMAGE=${PARITY_SIF:-$REPO/parity.sif}
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}

if [ "${PARITY_NO_CONTAINER:-0}" = "1" ]; then
   PY=${PYTHON:-python3}
   par() { (cd "$REPO" && PY="$PY" MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}" "$@"); }
else
   PY=python
   par() {
      if [ ! -f "$IMAGE" ]; then
         echo "no image at $IMAGE: run ./reproduce.sh container, set PARITY_SIF," \
              "or set PARITY_NO_CONTAINER=1 to run on the host" >&2
         return 1
      fi
      APPTAINERENV_PY=python APPTAINERENV_PYTHONHASHSEED=$PYTHONHASHSEED \
         apptainer exec --bind "$REPO:/workspace" --pwd /workspace "$IMAGE" "$@"
   }
fi
