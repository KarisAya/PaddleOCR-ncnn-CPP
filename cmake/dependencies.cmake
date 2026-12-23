include(ExternalProject)

if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

if(OCR_PLATFORM STREQUAL "windows-x86_64")
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" -dumpmachine
        OUTPUT_VARIABLE compiler_target
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY
    )
    if(NOT WIN32 OR NOT compiler_target STREQUAL "x86_64-w64-mingw32")
        message(FATAL_ERROR "The windows-x86_64 preset requires x86-64 MinGW-w64 GCC.")
    endif()
elseif(OCR_PLATFORM STREQUAL "linux-x86_64")
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
        message(FATAL_ERROR "The linux-x86_64 preset requires x86-64 Linux.")
    endif()
elseif(OCR_PLATFORM STREQUAL "linux-arm64")
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
        message(FATAL_ERROR "The linux-arm64 preset requires an AArch64 Linux toolchain.")
    endif()
else()
    message(FATAL_ERROR "Select an OCR platform preset.")
endif()

set(OCR_DEPS_DIR "${CMAKE_SOURCE_DIR}/deps" CACHE PATH "Directory containing dependency source archives")
set(S "${CMAKE_SOURCE_DIR}/src" CACHE PATH "OCR source directory")
set(ncnn_DIR "" CACHE PATH "Directory containing an existing ncnnConfig.cmake")
set(OpenCV_DIR "" CACHE PATH "Directory containing an existing OpenCVConfig.cmake")
option(BUILD_TESTING "Build the OCR interface and decoder tests" ON)

set(common_args
    "-DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}"
    "-DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}"
    "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
    "-DCMAKE_MAKE_PROGRAM:FILEPATH=${CMAKE_MAKE_PROGRAM}"
    -DCMAKE_POSITION_INDEPENDENT_CODE:BOOL=ON
)
if(CMAKE_TOOLCHAIN_FILE)
    list(APPEND common_args "-DCMAKE_TOOLCHAIN_FILE:FILEPATH=${CMAKE_TOOLCHAIN_FILE}")
endif()

set(dependency_args ${common_args})
if(WIN32)
    list(APPEND dependency_args "-DCMAKE_CXX_FLAGS:STRING=-Wno-missing-field-initializers")
    set(ncnn_windows_args -DNCNN_BATCH=OFF -DNCNN_PIXEL_ROTATE=OFF
        -DNCNN_PIXEL_AFFINE=OFF -DNCNN_PIXEL_DRAWING=OFF)
endif()

set(dependency_targets)
if(NOT ncnn_DIR)
    set(ncnn_archive "${OCR_DEPS_DIR}/ncnn-20261020-full-source.zip")
    if(NOT EXISTS "${ncnn_archive}")
        message(FATAL_ERROR "Missing ${ncnn_archive}. See README.md for the dependency archives.")
    endif()
    ExternalProject_Add(ocr_ncnn
        URL "${ncnn_archive}"
        INSTALL_DIR "${CMAKE_BINARY_DIR}/install"
        CMAKE_ARGS ${dependency_args}
            "-DCMAKE_INSTALL_PREFIX:PATH=<INSTALL_DIR>"
            -DCMAKE_INSTALL_LIBDIR=lib
            -DNCNN_SHARED_LIB=OFF -DNCNN_OPENMP=ON -DNCNN_VULKAN=OFF
            -DNCNN_BUILD_TESTS=OFF -DNCNN_BUILD_BENCHMARK=OFF
            -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TOOLS=OFF
            -DNCNN_BENCHMARK=OFF -DNCNN_PYTHON=OFF
            -DNCNN_C_API=OFF -DNCNN_PLATFORM_API=OFF
            ${ncnn_windows_args}
    )
    set(ncnn_DIR "${CMAKE_BINARY_DIR}/install/lib/cmake/ncnn")
    list(APPEND dependency_targets ocr_ncnn)
endif()

if(NOT OpenCV_DIR)
    set(opencv_archive "${OCR_DEPS_DIR}/opencv-5.1.0.zip")
    if(NOT EXISTS "${opencv_archive}")
        message(FATAL_ERROR "Missing ${opencv_archive}. See README.md for the dependency archives.")
    endif()
    set(OpenCV_DIR "${CMAKE_BINARY_DIR}/opencv")
    ExternalProject_Add(ocr_opencv
        URL "${opencv_archive}"
        BINARY_DIR "${OpenCV_DIR}"
        CMAKE_ARGS ${dependency_args}
            -DBUILD_SHARED_LIBS=OFF -DENABLE_PIC=ON
            -DBUILD_LIST=core,geometry,imgproc
            -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF
            -DBUILD_DOCS=OFF -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF
            -DBUILD_opencv_python3=OFF -DBUILD_opencv_js=OFF
            -DWITH_AVIF=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF
            -DWITH_GTK=OFF -DWITH_ADE=OFF -DWITH_WIN32UI=OFF
            -DWITH_DSHOW=OFF -DWITH_MSMF=OFF -DWITH_OBSENSOR=OFF
            -DWITH_JPEG=OFF -DWITH_PNG=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF
            -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF -DWITH_OPENEXR=OFF
            -DWITH_HARFBUZZ=OFF -DWITH_PROTOBUF=OFF -DWITH_FLATBUFFERS=OFF
            -DWITH_LAPACK=OFF -DWITH_IPP=OFF -DWITH_OPENCL=OFF
            -DWITH_DIRECTX=OFF -DWITH_DIRECTML=OFF -DWITH_ITT=OFF -DCV_TRACE=OFF
        BUILD_COMMAND "${CMAKE_COMMAND}" --build <BINARY_DIR> --target opencv_imgproc
        INSTALL_COMMAND ""
    )
    list(APPEND dependency_targets ocr_opencv)
endif()

ExternalProject_Add(ocr
    SOURCE_DIR "${CMAKE_SOURCE_DIR}"
    BINARY_DIR "${CMAKE_BINARY_DIR}/ocr"
    DOWNLOAD_COMMAND ""
    CMAKE_ARGS ${common_args}
        -DOCR_SUPERBUILD:BOOL=OFF
        "-DBUILD_TESTING:BOOL=${BUILD_TESTING}"
        "-DS:STRING=${S}"
        "-Dncnn_DIR:PATH=${ncnn_DIR}"
        "-DOpenCV_DIR:PATH=${OpenCV_DIR}"
        "-DCMAKE_LIBRARY_OUTPUT_DIRECTORY:PATH=${OCR_OUTPUT_DIR}"
        "-DOCR_OUTPUT_DIR:PATH=${OCR_OUTPUT_DIR}"
        -DCMAKE_EXPORT_COMPILE_COMMANDS:BOOL=ON
    BUILD_ALWAYS ON
    INSTALL_COMMAND ""
    DEPENDS ${dependency_targets}
)
