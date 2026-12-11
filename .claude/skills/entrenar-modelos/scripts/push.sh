cd /mnt/c/Users/eanorambuena/Documents/repos/learning-ai
G="git -c safe.directory=* -c credential.helper= -c credential.helper=!gh\ auth\ git-credential"
URL=https://github.com/eanorambuena/learning-ai.git
git -c safe.directory='*' -c credential.helper= -c 'credential.helper=!gh auth git-credential' push $URL main:main 2>&1 | tail -3
git -c safe.directory='*' -c credential.helper= -c 'credential.helper=!gh auth git-credential' fetch $URL main:refs/remotes/origin/main 2>&1 | tail -2
git -c safe.directory='*' log --oneline origin/main..main | wc -l
