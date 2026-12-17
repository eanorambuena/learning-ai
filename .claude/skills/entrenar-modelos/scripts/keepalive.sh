#!/bin/bash
# Uso (Git Bash o WSL): bash .claude/skills/entrenar-modelos/scripts/keepalive.sh <notebook.ipynb>
# Mantiene WSL encendido mientras corra el papermill de <notebook>.
#
# Por qué: WSL apaga la distro cuando en Windows no queda ningún wsl.exe abierto (instanceIdleTimeout de
# .wslconfig, 15 s por defecto), aunque adentro haya procesos con nohup/setsid. Al cerrarse la sesión de
# Claude Code o la terminal, el entrenamiento muere sin dejar error en el log (pasó dos veces con Schiphol v2).
#
# Qué hace: abre en Windows un wsl.exe oculto (Start-Process -WindowStyle Hidden), independiente de la sesión
# que lo lanza, que revisa cada minuto si papermill sigue corriendo y se cierra solo cuando termina.
# '[p]apermill' evita que pgrep encuentre la línea de comandos del propio sh (si no, nunca terminaría).
# Es idempotente: si ya hay uno para este notebook, no abre otro. resume.sh lo llama solo; correrlo a mano
# solo si el entrenamiento se lanzó sin resume.sh.
S=$(cd "$(dirname "$0")" && pwd); source "$S/config.sh"
NB=${1:?uso: keepalive.sh <notebook.ipynb>}
KEEP="while pgrep -f [p]apermill.$NB >/dev/null; do sleep 60; done"

running_keepalive() {
  in_wsl <<EOS
pgrep -f '^sh -c while pgrep -f \[p\]apermill.$NB' >/dev/null
EOS
}

if running_keepalive; then
  echo "Keepalive de WSL: ya hay uno para $NB"; exit 0
fi
in_wsl <<EOS || { echo "AVISO: papermill $NB no está corriendo; no se abre el keepalive"; exit 1; }
pgrep -f 'papermill $NB' >/dev/null
EOS
powershell.exe -NoProfile -Command "Start-Process wsl.exe -WindowStyle Hidden -ArgumentList '${WSL_DISTRO:+-d $WSL_DISTRO }-e sh -c \"$KEEP\"'"
sleep 10
if running_keepalive; then
  echo "Keepalive de WSL: wsl.exe oculto en Windows mientras corra $NB"
else
  echo "AVISO: no se pudo abrir el keepalive de WSL: el entrenamiento muere si se cierran todas las sesiones de WSL"; exit 1
fi
