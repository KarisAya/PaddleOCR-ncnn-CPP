cmake_minimum_required(VERSION 3.21)
project(ppocr_ncnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Prefer the static OpenMP runtime on MinGW and Apple Clang.
if(MINGW OR APPLE)
    list(PREPEND CMAKE_FIND_LIBRARY_SUFFIXES .a)
endif()

find_package(Clipper2 CONFIG REQUIRED)
find_package(OpenCV 4 CONFIG REQUIRED COMPONENTS core imgproc)
find_package(OpenMP REQUIRED)
find_package(ncnn CONFIG REQUIRED)

add_library(ppocr_ncnn SHARED
    bridge.cpp
    src/model.cpp
    src/db_net.cpp
    src/crnn_net.cpp
    src/ctc_decode.cpp
)
include(GenerateExportHeader)
generate_export_header(ppocr_ncnn EXPORT_MACRO_NAME PPOCR_API)
target_include_directories(ppocr_ncnn PUBLIC src PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(ppocr_ncnn PRIVATE
    Clipper2::Clipper2 opencv_core opencv_imgproc ncnn OpenMP::OpenMP_CXX
)

# Export the C API without exposing symbols from the static dependencies.
set(api_symbols ocr_* destroy_model det_predict rec_predict crop_rects
    free_det_results free_images free_tokens free_ocr_results)
if(MINGW)
    set_target_properties(ppocr_ncnn PROPERTIES PREFIX "")
    target_link_options(ppocr_ncnn PRIVATE -static)
elseif(APPLE)
    foreach(symbol IN LISTS api_symbols)
        target_link_options(ppocr_ncnn PRIVATE "LINKER:-exported_symbol,_${symbol}")
    endforeach()
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(export_map "${CMAKE_CURRENT_BINARY_DIR}/ppocr_ncnn.map")
    list(JOIN api_symbols "; " exports)
    file(CONFIGURE OUTPUT "${export_map}" CONTENT "{ global: ${exports}; local: *; };\n")
    target_link_options(ppocr_ncnn PRIVATE "LINKER:--version-script=${export_map}")
    set_property(TARGET ppocr_ncnn APPEND PROPERTY LINK_DEPENDS "${export_map}")
endif()

install(TARGETS ppocr_ncnn RUNTIME DESTINATION . LIBRARY DESTINATION .)
install(FILES src/ocr.h LICENSE DESTINATION .)
foreach(dep IN ITEMS clipper2 ncnn opencv4 zlib)
    install(FILES "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/share/${dep}/copyright"
        DESTINATION licenses RENAME "${dep}.txt")
endforeach()

option(BUILD_TESTING "Build the OCR API and CTC decoder tests" OFF)
if(BUILD_TESTING)
    enable_testing()
    add_executable(ctc_decode_test tests/ctc_decode.cpp src/ctc_decode.cpp)
    target_include_directories(ctc_decode_test PRIVATE src)
    add_test(NAME ctc_decode COMMAND ctc_decode_test)

    add_executable(ocr_api_test tests/ocr_api.cpp)
    target_link_libraries(ocr_api_test PRIVATE ppocr_ncnn)
    add_test(NAME ocr_api COMMAND ocr_api_test)
endif()
