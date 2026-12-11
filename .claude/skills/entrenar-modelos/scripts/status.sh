#!/bin/bash
# Uso (Git Bash): bash .claude/skills/entrenar-modelos/scripts/status.sh [log en notebooks/nlp]
# Estado de un vistazo: procesos de entrenamiento, GPU (uso/VRAM/temperatura/throttling), RAM de WSL y últimas líneas del log.
LOG=${1:-}
MSYS_NO_PATHCONV=1 wsl.exe bash -s <<EOS | tr -d '\0'
echo '--- procesos (papermill/ipykernel) ---'
pgrep -af 'papermill|ipykernel' | grep -v pgrep | cut -c1-120 || echo 'ninguno'
echo '--- GPU ---'
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm,clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null
echo '(ojo: en WSL memory.used puede decir 0 MiB aunque haya un entrenamiento: fiarse de utilization y de los procesos)'
echo '--- RAM WSL ---'
free -g | head -2
if [ -n "$LOG" ]; then
  echo "--- $LOG ---"
  sed 's/\x1b\[[0-9;]*m//g' /mnt/c/Users/eanorambuena/Documents/repos/learning-ai/notebooks/nlp/$LOG | tr '\r' '\n' | grep -av '^\s*$' | tail -4 | cut -c1-200
fi
EOS
