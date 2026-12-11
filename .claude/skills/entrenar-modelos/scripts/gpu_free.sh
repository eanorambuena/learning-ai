#!/bin/bash
# Uso (Git Bash): bash .claude/skills/entrenar-modelos/scripts/gpu_free.sh  -> imprime LIBRE u OCUPADA (exit 0 / 1)
# La GPU está libre si no hay papermill/ipykernel vivo en WSL y la utilización es < 5 %.
# No usar memory.used: bajo WSL a veces marca 0 MiB con un entrenamiento corriendo. Nunca matar procesos para liberarla.
# (el script va por stdin: wsl.exe bash -c '...' rompe los '|' dentro de comillas)
out=$(wsl.exe bash -s <<'EOS' | tr -d '\0'
p=$(pgrep -f 'papermill|ipykernel' | wc -l)
u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
if [ "$p" = 0 ] && [ "${u:-0}" -lt 5 ]; then echo "LIBRE (util ${u}%)"; else echo "OCUPADA (procesos $p, util ${u}%)"; fi
EOS
)
echo "$out"; [[ $out == LIBRE* ]]
