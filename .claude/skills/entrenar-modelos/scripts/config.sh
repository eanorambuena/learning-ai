#!/bin/bash
# Configuración común de los scripts (se carga con `source`). Nada depende de un PC concreto:
# - REPO: raíz del repo, deducida de la ubicación de este archivo (funciona desde Git Bash o desde WSL).
# - WSL_REPO: la misma ruta vista desde WSL (/c/x → /mnt/c/x; //wsl.localhost/<distro>/x → /x).
# - REMOTE_URL: la URL de `origin`.
# - TFENV_ACTIVATE: script que activa el entorno `tfenv` (venv en ~/tfenv o conda en ~/miniconda|~/anaconda3).
# Para sobrescribir cualquiera en un PC: crear .claude/skills/entrenar-modelos/.env (ignorado por git), p. ej.
#   WSL_DISTRO=Ubuntu
#   TFENV_ACTIVATE="source ~/miniconda/bin/activate tfenv"
_CFG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$_CFG_DIR/../../../.." && pwd)
[ -f "$_CFG_DIR/../.env" ] && source "$_CFG_DIR/../.env"

if [ -z "$WSL_REPO" ]; then
  case "$REPO" in
    //wsl.localhost/*|//wsl\$/*) WSL_REPO=/$(echo "$REPO" | cut -d/ -f5-) ;;
    /[a-zA-Z]/*) WSL_REPO=/mnt/$(echo "${REPO:1:1}" | tr A-Z a-z)${REPO:2} ;;
    *) WSL_REPO=$REPO ;;   # ya estamos dentro de WSL
  esac
fi
REMOTE_URL=${REMOTE_URL:-$(git -C "$REPO" -c safe.directory='*' remote get-url origin)}
# Se evalúa dentro de WSL: elige el primer entorno tfenv que exista
TFENV_ACTIVATE=${TFENV_ACTIVATE:-'if [ -f ~/tfenv/bin/activate ]; then source ~/tfenv/bin/activate; else for c in ~/miniconda ~/miniconda3 ~/anaconda3; do [ -f $c/bin/activate ] && source $c/bin/activate tfenv && break; done; fi'}

# Corre un script bash (por stdin) dentro de WSL; si ya estamos en Linux, directo.
# (por stdin: `wsl.exe bash -c '...'` rompe los '|' dentro de comillas)
in_wsl() {
  if [ "$(uname -s)" = Linux ]; then bash -s "$@"
  else MSYS_NO_PATHCONV=1 wsl.exe ${WSL_DISTRO:+-d $WSL_DISTRO} bash -s "$@" | tr -d '\0'; fi
}
# Definición de g() para pegar al inicio de scripts que corren en WSL: git con gh como credencial si gh existe
# Con gh autenticado en WSL, push/fetch por HTTPS (en algunos PCs el SSH falla): U = URL a usar
GFUNC='U=$REMOTE_URL; if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then U=$(echo $U | sed "s#^git@github.com:#https://github.com/#"); fi
g() { if command -v gh >/dev/null && gh auth status >/dev/null 2>&1; then git -c safe.directory="*" -c credential.helper= -c "credential.helper=!gh auth git-credential" "$@"; else git -c safe.directory="*" "$@"; fi; }'
