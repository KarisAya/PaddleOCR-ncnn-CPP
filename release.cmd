@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "version=v0.1.0"

git tag -a "%version%" -m "Release %version%" || exit /b 1
git push origin "refs/tags/%version%"