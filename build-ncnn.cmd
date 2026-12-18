@echo off
setlocal
set "work=deps\ncnn-20261020-gcc"

if not exist "%work%" mkdir "%work%"
tar -xf "deps\ncnn-20261020-full-source.zip" -C "deps\ncnn-20261020-full-source"
cmake -S "deps\ncnn-20261020-full-source" -B "%work%\out" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_C_COMPILER=gcc ^
      -DCMAKE_CXX_COMPILER=g++ ^
      -DCMAKE_CXX_FLAGS="-Wno-missing-field-initializers" ^
      -DNCNN_BUILD_TESTS=OFF ^
      -DNCNN_BUILD_BENCHMARK=OFF ^
      -DNCNN_BUILD_EXAMPLES=OFF ^
      -DNCNN_BUILD_TOOLS=OFF
cmake --build "%work%\out" --parallel 10