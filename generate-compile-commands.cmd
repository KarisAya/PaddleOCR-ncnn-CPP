@echo off
setlocal

set "build_dir=%~dp0build\gcc"
cmake -S "%~dp0." -B "%build_dir%" -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON