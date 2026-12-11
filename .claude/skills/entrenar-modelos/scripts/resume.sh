#!/bin/bash
# Uso (Git Bash): bash .claude/skills/entrenar-modelos/scripts/resume.sh <notebook.ipynb> <log> [ckpt_name] [--no-commit]
# Reanuda (o lanza) un entrenamiento en segundo plano y, si se da ckpt_name, arranca el loop que commitea resume/.
# 1. Verifica que la GPU esté libre (no mata nada).  2. Hace pull (los resume/ commiteados desde otro PC llegan así).
# 3. Muestra desde dónde se retomará.  4. Lanza run_notebook.sh con nohup setsid (sobrevive al cerrar la terminal).
set -e
NB=$1; LOG=$2; CK=${3:-}; NOCOMMIT=${4:-}
R=/c/Users/eanorambuena/Documents/repos/learning-ai; S=$R/.claude/skills/entrenar-modelos/scripts
cd $R
bash $S/gpu_free.sh || { echo 'GPU ocupada: esperar, no matar procesos'; exit 1; }
bash $S/fetch.sh && git rebase -q --autostash origin/main
if [ -n "$CK" ]; then
  D=notebooks/nlp/checkpoints/$CK
  if [ -d $D/backup ]; then echo "Retoma desde backup local (con optimizador): $D/backup"
  elif [ -f $D/resume/progress.json ]; then echo "Retoma desde git (sin optimizador):"; cat $D/resume/progress.json
  else echo "Sin checkpoints: empieza de cero"; fi
fi
MSYS_NO_PATHCONV=1 wsl.exe bash -c "nohup setsid bash /mnt/c/Users/eanorambuena/Documents/repos/learning-ai/.claude/skills/entrenar-modelos/scripts/run_notebook.sh $NB $LOG >/dev/null 2>&1 &"
echo "Lanzado: notebooks/nlp/$LOG"
if [ -n "$CK" ] && [ "$NOCOMMIT" != "--no-commit" ]; then
  nohup bash $S/commit_resume_loop.sh $CK $LOG > /tmp/commit_loop_$CK.log 2>&1 &
  echo "Loop de commits de resume/ en segundo plano (log: /tmp/commit_loop_$CK.log)"
fi
