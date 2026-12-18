@echo off
setlocal

cmake --build "%build_dir%" --parallel
exit /b %errorlevel%
