@echo off
setlocal
set "work=deps\opencv-5.1.0-gcc"


tar -xf "deps\opencv-5.1.0.zip" -C "deps"
if not exist "%work%" mkdir "%work%"
cmake -S "deps\opencv-5.1.0" -B "%work%" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_C_COMPILER=gcc ^
      -DCMAKE_CXX_COMPILER=g++ ^
      -DCMAKE_CXX_FLAGS="-Wno-missing-field-initializers" ^
      -DBUILD_TESTS=OFF ^
      -DBUILD_PERF_TESTS=OFF ^
      -DBUILD_JAVA=OFF ^
      -DBUILD_opencv_python3=OFF ^
      -DWITH_FFMPEG=OFF
cmake --build "%work%" --parallel 10