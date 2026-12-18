#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
arch=$1

out="$PWD/build/linux-$arch"
work="${OCR_BUILD_ROOT:-$PWD/build}/linux-$arch"
mkdir -p "$work" "$out"
work=$(realpath "$work")
prefix="$work/install"
jobs=${JOBS:-$(nproc)}
options=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON
         "-DCMAKE_INSTALL_PREFIX=$prefix" -DCMAKE_INSTALL_LIBDIR=lib)
case "$(uname -m)/$arch" in
    x86_64/arm64) options+=("-DCMAKE_TOOLCHAIN_FILE=$PWD/cmake/linux-arm64.cmake") ;;
    x86_64/x86_64|aarch64/arm64) options+=(-DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++) ;;
    *) echo "Unsupported host/target: $(uname -m)/$arch" >&2; exit 2 ;;
esac

deps="$PWD/deps"
ncnn=ncnn-20261020-full-source
opencv=opencv-5.1.0
if [[ ! -f "$work/$ncnn/CMakeLists.txt" ]]; then
    mkdir -p "$work/$ncnn"
    (cd "$work/$ncnn" && cmake -E tar xf "$deps/$ncnn.zip")
fi
if [[ ! -f "$work/$opencv/CMakeLists.txt" ]]; then
    (cd "$work" && cmake -E tar xf "$deps/$opencv.zip")
fi

cmake -S "$work/$ncnn" -B "$work/ncnn" "${options[@]}" \
    -DNCNN_SHARED_LIB=OFF \
    -DNCNN_VULKAN=OFF -DNCNN_OPENMP=ON \
    -DNCNN_BUILD_TESTS=OFF \
    -DNCNN_BUILD_BENCHMARK=OFF \
    -DNCNN_BUILD_EXAMPLES=OFF \
    -DNCNN_BUILD_TOOLS=OFF \
    -DNCNN_PYTHON=OFF \
    -DNCNN_C_API=OFF \
    -DNCNN_PLATFORM_API=OFF
cmake --build "$work/ncnn" --parallel "$jobs" --target install

cmake -S "$work/$opencv" -B "$work/opencv" "${options[@]}" \
    -DBUILD_SHARED_LIBS=OFF \
    -DENABLE_PIC=ON \
    -DBUILD_LIST=core,geometry,imgproc \
    -DBUILD_TESTS=OFF \
    -DBUILD_PERF_TESTS=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF \
    -DWITH_IPP=OFF \
    -DWITH_ITT=OFF \
    -DWITH_OPENCL=OFF \
    -DWITH_LAPACK=OFF \
    -DWITH_FFMPEG=OFF \
    -DWITH_GSTREAMER=OFF \
    -DWITH_GTK=OFF \
    -DWITH_ADE=OFF
    
cmake --build "$work/opencv" --parallel "$jobs" --target opencv_imgproc

cmake -S . -B "$work/ocr" "${options[@]}" "-DOpenCV_DIR=$work/opencv" "-Dncnn_DIR=$prefix/lib/cmake/ncnn" \
    "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=$out"
cmake --build "$work/ocr" --parallel "$jobs" --target ocr
