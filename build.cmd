@echo off
setlocal

if not defined build_dir (
    set "build_dir=%~dp0build\gcc"
    if not defined OpenCV_DIR (
        if not exist "%~dp0deps\opencv-5.1.0-gcc\lib\libopencv_imgproc510.a" (
            call "%~dp0build-opencv.cmd" || exit /b 1
        )
    )
    call "%~dp0generate-compile-commands.cmd" || exit /b
)

cmake --build "%build_dir%" --parallel
exit /b %errorlevel%
