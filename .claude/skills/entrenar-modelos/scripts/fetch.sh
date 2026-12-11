#!/bin/bash
# Uso (desde Git Bash): bash .claude/skills/entrenar-modelos/scripts/fetch.sh && git rebase -q --autostash origin/main
MSYS_NO_PATHCONV=1 wsl.exe bash -c "cd /mnt/c/Users/eanorambuena/Documents/repos/learning-ai && git -c safe.directory='*' -c credential.helper= -c 'credential.helper=!gh auth git-credential' fetch -q https://github.com/eanorambuena/learning-ai.git main:refs/remotes/origin/main"
