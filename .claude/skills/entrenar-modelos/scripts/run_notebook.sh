#!/bin/bash
# Uso (dentro de WSL): run_notebook.sh <notebook.ipynb> <log> [args de papermill, p. ej. -p EPOCHS 1]
# Corre el notebook desde notebooks/nlp con el entorno tfenv y el asignador async de CUDA.
# La salida va a un archivo NUEVO por corrida: runs/<notebook sin .ipynb>/run_NNN.ipynb. El notebook original
# no se toca: papermill reescribe la salida cada ~30 s sin escritura atómica, y si el proceso muere a mitad de
# una escritura el archivo queda truncado (pasó con Schiphol v2). Así un corte solo puede dañar la corrida en curso.
# Para juntar las salidas de todas las corridas en el original: python join_runs.py <notebook.ipynb>
source "$(dirname "$0")/config.sh"
NB=$1; LOG=$2; shift 2
eval "$TFENV_ACTIVATE"
cd "$REPO/notebooks/nlp"
export TF_GPU_ALLOCATOR=cuda_malloc_async
RUNS="runs/${NB%.ipynb}"
mkdir -p "$RUNS"
N=1; while [ -e "$(printf '%s/run_%03d.ipynb' "$RUNS" $N)" ]; do N=$((N+1)); done
OUT=$(printf '%s/run_%03d.ipynb' "$RUNS" $N)
echo "=== START $NB -> $OUT $(date '+%F %T')" > "$LOG"
papermill "$NB" "$OUT" -k tfenv --log-output --execution-timeout -1 "$@" >> "$LOG" 2>&1
echo "=== END $NB rc=$? $(date +%T) salida $OUT" >> "$LOG"
