#!/bin/bash
# Uso (Git Bash o WSL): bash .claude/skills/entrenar-modelos/scripts/push.sh  -> imprime commits sin subir (0 = ok)
source "$(dirname "$0")/config.sh"
in_wsl <<EOS
REMOTE_URL="$REMOTE_URL"
$GFUNC
cd "$WSL_REPO"
g push "\$U" main:main 2>&1 | tail -3
g fetch "\$U" main:refs/remotes/origin/main 2>&1 | tail -2
g log --oneline origin/main..main | wc -l
EOS
