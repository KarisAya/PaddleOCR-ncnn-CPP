@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "version=%~1"
if not "%version:~0,1%"=="v" (
    echo Usage: release.cmd vX.Y.Z
    exit /b 1
)

git tag -a "%version%" -m "Release %version%" || exit /b 1
git push origin "refs/tags/%version%" || exit /b 1
