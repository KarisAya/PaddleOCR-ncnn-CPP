@echo off
setlocal

set "build_dir=%~dp0build\gcc"

if not defined OpenCV_DIR if exist "%~dp0deps\opencv-5.1.0-gcc\OpenCVConfig.cmake" set "OpenCV_DIR=%~dp0deps\opencv-5.1.0-gcc"
if not defined ncnn_DIR if exist "%~dp0deps\ncnn-20261020-gcc\install\lib\cmake\ncnn\ncnnConfig.cmake" set "ncnn_DIR=%~dp0deps\ncnn-20261020-gcc\install\lib\cmake\ncnn"

cmake -S "%~dp0." -B "%build_dir%" -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON %*
exit /b %errorlevel%
