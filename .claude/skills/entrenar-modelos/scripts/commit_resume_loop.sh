#!/bin/bash
# Uso (desde Git Bash, en segundo plano): bash .claude/skills/entrenar-modelos/scripts/commit_resume_loop.sh <ckpt_name> <log en notebooks/nlp>
S=$(cd "$(dirname "$0")" && pwd); source "$S/config.sh"
cd "$REPO"
CK=$1; LOG=$2
D=notebooks/nlp/checkpoints/$CK
P=$D/resume/progress.json
last=""
while true; do
  if [ -f $P ]; then
    m=$(stat -c %Y $P)
    if [ "$m" != "$last" ] && [ $(( $(date +%s) - m )) -gt 30 ]; then
      git -c safe.directory="*" add $D/resume/ $D/tokenizer.json
      ch=$(python -c "import json;p=json.load(open('$P'));print(f\"tramo {p['chunks_done']}/{p['total_chunks']}, val_loss {p['last_val_loss']:.4f}\")")
      git -c safe.directory="*" commit -q -m "wip: $CK resume checkpoint (no optimizer, sharded), $ch

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01CpAuys3P3j3LMX59u973f9" && echo "COMMIT $ch"
      for t in 1 2 3; do r=$(bash "$S/push.sh" 2>&1 | tail -1); [ "$r" = "0" ] && break; git -c safe.directory="*" rebase -q --autostash origin/main; done; echo "PUSH unpushed=$r"
      last=$m
    fi
  fi
  grep -q "=== END" notebooks/nlp/$LOG 2>/dev/null && { echo "TRAINING ENDED"; break; }
  sleep 60
done
