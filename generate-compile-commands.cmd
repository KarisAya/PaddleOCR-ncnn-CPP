@echo off
call "%~dp0build.cmd" --configure-only
exit /b %errorlevel%
