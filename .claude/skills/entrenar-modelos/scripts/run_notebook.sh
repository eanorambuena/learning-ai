#!/bin/bash
# Uso (dentro de WSL): run_notebook.sh <notebook.ipynb> <log> [args de papermill, p. ej. -p EPOCHS 1]
# Corre el notebook in-place desde notebooks/nlp con el entorno tfenv y el asignador async de CUDA.
source "$(dirname "$0")/config.sh"
NB=$1; LOG=$2; shift 2
eval "$TFENV_ACTIVATE"
cd "$REPO/notebooks/nlp"
export TF_GPU_ALLOCATOR=cuda_malloc_async
papermill "$NB" "$NB" -k tfenv --log-output --execution-timeout -1 "$@" > "$LOG" 2>&1
echo "=== END $NB rc=$? $(date +%T)" >> "$LOG"
