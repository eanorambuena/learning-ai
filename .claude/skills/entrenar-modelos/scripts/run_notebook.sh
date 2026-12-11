#!/bin/bash
# Uso (dentro de WSL): run_notebook.sh <notebook.ipynb> <log> [args de papermill, p. ej. -p EPOCHS 1]
# Corre el notebook in-place desde notebooks/nlp con el venv tfenv y el asignador async de CUDA.
NB=$1; LOG=$2; shift 2
source ~/tfenv/bin/activate
cd /mnt/c/Users/eanorambuena/Documents/repos/learning-ai/notebooks/nlp
export TF_GPU_ALLOCATOR=cuda_malloc_async
papermill "$NB" "$NB" --log-output "$@" > "$LOG" 2>&1
echo "=== END $NB rc=$? $(date +%T)" >> "$LOG"
