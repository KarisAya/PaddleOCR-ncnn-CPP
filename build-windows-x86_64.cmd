@echo off
setlocal
pushd "%~dp0" || exit /b 1
call :build %*
set "build_status=%errorlevel%"
popd
exit /b %build_status%

:build
set "mingw_target="
for /f %%T in ('g++ -dumpmachine 2^>nul') do set "mingw_target=%%T"
if not "%mingw_target%"=="x86_64-w64-mingw32" (
    echo The x86-64 MinGW-w64 GCC toolchain must be on PATH. >&2
    exit /b 1
)

set "work=%CD%\build\windows-x86_64"
set "prefix=%work%\install"
set "deps=%CD%\deps"
if not exist "%work%" mkdir "%work%" || exit /b 1

if not defined ncnn_DIR (
    call :build_ncnn || exit /b 1
    set "ncnn_DIR=%prefix%\lib\cmake\ncnn"
)
if not defined OpenCV_DIR (
    call :build_opencv || exit /b 1
    set "OpenCV_DIR=%work%\opencv"
)

cmake -S . -B "%work%\ocr" -G Ninja -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_CXX_COMPILER=g++ -DCMAKE_EXPORT_COMPILE_COMMANDS=ON ^
      "-DCMAKE_RUNTIME_OUTPUT_DIRECTORY=%work%" ^
      "-DOpenCV_DIR=%OpenCV_DIR%" "-Dncnn_DIR=%ncnn_DIR%" %* || exit /b 1
cmake --build "%work%\ocr" --parallel --target ocr
exit /b %errorlevel%

:build_ncnn
set "ncnn_archive=ncnn-20261020-full-source"
set "ncnn_source=%work%\%ncnn_archive%"
set "ncnn_build=%work%\ncnn"
if not exist "%ncnn_source%\CMakeLists.txt" (
    if not exist "%ncnn_source%" mkdir "%ncnn_source%" || exit /b 1
    tar -xf "%deps%\%ncnn_archive%.zip" -C "%ncnn_source%" || exit /b 1
)
cmake -S "%ncnn_source%" -B "%ncnn_build%" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_C_COMPILER=gcc ^
      -DCMAKE_CXX_COMPILER=g++ ^
      -DCMAKE_CXX_FLAGS="-Wno-missing-field-initializers" ^
      "-DCMAKE_INSTALL_PREFIX=%prefix%" -DCMAKE_INSTALL_LIBDIR=lib ^
      -DNCNN_SHARED_LIB=OFF ^
      -DNCNN_BUILD_TESTS=OFF ^
      -DNCNN_BUILD_BENCHMARK=OFF ^
      -DNCNN_BUILD_EXAMPLES=OFF ^
      -DNCNN_BUILD_TOOLS=OFF ^
      -DNCNN_BENCHMARK=OFF ^
      -DNCNN_PYTHON=OFF ^
      -DNCNN_VULKAN=OFF ^
      -DNCNN_C_API=OFF ^
      -DNCNN_PLATFORM_API=OFF ^
      -DNCNN_BATCH=OFF ^
      -DNCNN_PIXEL_ROTATE=OFF ^
      -DNCNN_PIXEL_AFFINE=OFF ^
      -DNCNN_PIXEL_DRAWING=OFF
if errorlevel 1 exit /b %errorlevel%
cmake --build "%ncnn_build%" --parallel --target install
exit /b %errorlevel%

:build_opencv
set "opencv_archive=opencv-5.1.0"
set "opencv_source=%work%\%opencv_archive%"
set "opencv_build=%work%\opencv"
if not exist "%opencv_source%\CMakeLists.txt" (
    tar -xf "%deps%\%opencv_archive%.zip" -C "%work%" || exit /b 1
)
cmake -S "%opencv_source%" -B "%opencv_build%" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_C_COMPILER=gcc ^
      -DCMAKE_CXX_COMPILER=g++ ^
      -DCMAKE_CXX_FLAGS="-Wno-missing-field-initializers" ^
      -DBUILD_SHARED_LIBS=OFF ^
      -DBUILD_LIST=core,geometry,imgproc ^
      -DBUILD_TESTS=OFF ^
      -DBUILD_PERF_TESTS=OFF ^
      -DBUILD_EXAMPLES=OFF ^
      -DBUILD_DOCS=OFF ^
      -DBUILD_opencv_apps=OFF ^
      -DBUILD_JAVA=OFF ^
      -DBUILD_opencv_python3=OFF ^
      -DBUILD_opencv_js=OFF ^
      -DWITH_AVIF=OFF ^
      -DWITH_FFMPEG=OFF ^
      -DWITH_GSTREAMER=OFF ^
      -DWITH_WIN32UI=OFF ^
      -DWITH_DSHOW=OFF ^
      -DWITH_MSMF=OFF ^
      -DWITH_OBSENSOR=OFF ^
      -DWITH_JPEG=OFF ^
      -DWITH_PNG=OFF ^
      -DWITH_TIFF=OFF ^
      -DWITH_WEBP=OFF ^
      -DWITH_OPENJPEG=OFF ^
      -DWITH_JASPER=OFF ^
      -DWITH_OPENEXR=OFF ^
      -DWITH_HARFBUZZ=OFF ^
      -DWITH_PROTOBUF=OFF ^
      -DWITH_FLATBUFFERS=OFF ^
      -DWITH_LAPACK=OFF ^
      -DWITH_IPP=OFF ^
      -DWITH_OPENCL=OFF ^
      -DWITH_DIRECTX=OFF ^
      -DWITH_DIRECTML=OFF ^
      -DWITH_ITT=OFF ^
      -DCV_TRACE=OFF
if errorlevel 1 exit /b %errorlevel%
cmake --build "%opencv_build%" --parallel --target opencv_imgproc
exit /b %errorlevel%
