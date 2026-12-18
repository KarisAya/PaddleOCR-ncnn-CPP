@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "src=deps\ncnn-20261020-full-source"
set "work=deps\ncnn-20261020-gcc"

if not exist "%src%" mkdir "%src%" || exit /b 1
tar -xf "deps\ncnn-20261020-full-source.zip" -C "%src%" || exit /b 1
cmake -S "%src%" -B "%work%" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_C_COMPILER=gcc ^
      -DCMAKE_CXX_COMPILER=g++ ^
      -DCMAKE_CXX_FLAGS="-Wno-missing-field-initializers" ^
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
cmake --build "%work%" --parallel 10
exit /b %errorlevel%
