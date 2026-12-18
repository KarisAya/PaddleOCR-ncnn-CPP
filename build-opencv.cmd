@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "work=deps\opencv-5.1.0-gcc"

if not exist "deps\opencv-5.1.0\CMakeLists.txt" (
    tar -xf "deps\opencv-5.1.0.zip" -C "deps" || exit /b 1
)
cmake -S "deps\opencv-5.1.0" -B "%work%" -G Ninja ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_C_COMPILER=gcc ^
      -DCMAKE_CXX_COMPILER=g++ ^
      -DCMAKE_CXX_FLAGS="-Wno-missing-field-initializers" ^
      -DBUILD_SHARED_LIBS=OFF ^
      -DBUILD_LIST=core,imgproc ^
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
cmake --build "%work%" --parallel 10
exit /b %errorlevel%
