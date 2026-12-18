@echo off
setlocal

if not defined build_dir (
    set "build_dir=%~dp0build\gcc"
    call "%~dp0generate-compile-commands.cmd" || exit /b
)

cmake --build "%build_dir%" --parallel
exit /b %errorlevel%
