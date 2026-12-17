#!/bin/bash
# Uso (Git Bash o WSL): bash .claude/skills/entrenar-modelos/scripts/resume.sh <notebook.ipynb> <log> [ckpt_name] [--no-commit]
# Reanuda (o lanza) un entrenamiento en segundo plano y, si se da ckpt_name, arranca el loop que commitea resume/.
# 1. Verifica que la GPU esté libre (no mata nada).  2. Hace pull (los resume/ commiteados desde otro PC llegan así).
# 3. Muestra desde dónde se retomará.  4. Lanza run_notebook.sh con nohup setsid (sobrevive al cerrar la terminal).
set -e
S=$(cd "$(dirname "$0")" && pwd); source "$S/config.sh"
NB=$1; LOG=$2; CK=${3:-}; NOCOMMIT=${4:-}
cd "$REPO"
bash "$S/gpu_free.sh" || { echo 'GPU ocupada: esperar, no matar procesos'; exit 1; }
bash "$S/fetch.sh" && git -c safe.directory='*' rebase -q --autostash origin/main
if [ -n "$CK" ]; then
  D=notebooks/nlp/checkpoints/$CK
  if [ -d $D/backup ]; then echo "Retoma desde backup local (con optimizador): $D/backup"
  elif [ -f $D/resume/progress.json ]; then echo "Retoma desde git (sin optimizador):"; cat $D/resume/progress.json
  else echo "Sin checkpoints: empieza de cero"; fi
fi
# el sleep importa: si wsl.exe vuelve al instante, WSL mata al hijo antes de que setsid lo despegue
in_wsl <<EOS
nohup setsid bash "$WSL_REPO/.claude/skills/entrenar-modelos/scripts/run_notebook.sh" $NB $LOG >/dev/null 2>&1 &
sleep 8; pgrep -f 'papermill $NB' >/dev/null && echo 'Lanzado: notebooks/nlp/$LOG' || { echo 'ERROR: papermill no arrancó'; exit 1; }
EOS

# WSL apaga la VM (y mata el entrenamiento) cuando en Windows no queda ningún wsl.exe abierto, aunque haya
# procesos con nohup/setsid adentro: pasa al cerrarse la sesión de Claude Code o la terminal. Se deja un wsl.exe
# oculto en Windows, independiente de esta sesión, que vive mientras corra el papermill de este notebook.
# '[p]apermill' evita que pgrep encuentre la línea de comandos del propio sh y nunca termine.
NBPAT="[p]apermill.$NB"
KEEP="while pgrep -f $NBPAT >/dev/null; do sleep 60; done"
powershell.exe -NoProfile -Command "Start-Process wsl.exe -WindowStyle Hidden -ArgumentList '${WSL_DISTRO:+-d $WSL_DISTRO }-e sh -c \"$KEEP\"'" \
  && echo "Keepalive de WSL: wsl.exe oculto en Windows mientras corra $NB" \
  || echo "AVISO: no se pudo lanzar el keepalive de WSL; el entrenamiento muere si se cierran todas las sesiones de WSL"

if [ -n "$CK" ] && [ "$NOCOMMIT" != "--no-commit" ]; then
  # Desde Claude Code, un '&' muere al terminar la llamada: el agente debe correr este loop con run_in_background.
  # Desde una terminal humana sí basta con nohup.
  nohup bash "$S/commit_resume_loop.sh" $CK $LOG > /tmp/commit_loop_$CK.log 2>&1 &
  echo "Loop de commits de resume/ en segundo plano (log: /tmp/commit_loop_$CK.log). Agente: lanzarlo con run_in_background."
fi
