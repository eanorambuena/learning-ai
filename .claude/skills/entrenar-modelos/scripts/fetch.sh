#!/bin/bash
# Uso (Git Bash o WSL): bash .claude/skills/entrenar-modelos/scripts/fetch.sh && git rebase -q --autostash origin/main
source "$(dirname "$0")/config.sh"
in_wsl <<EOS
REMOTE_URL="$REMOTE_URL"
$GFUNC
cd "$WSL_REPO" && g fetch -q "\$U" main:refs/remotes/origin/main
EOS
