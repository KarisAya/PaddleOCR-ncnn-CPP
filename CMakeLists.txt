cmake_minimum_required(VERSION 3.20)
project(ocr_bridge LANGUAGES CXX)

set(S "${CMAKE_CURRENT_SOURCE_DIR}/src" CACHE PATH "OCR source directory")
get_filename_component(ocr_source_dir "${S}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc)
find_package(ncnn CONFIG REQUIRED)

add_library(ocr SHARED
    bridge.cpp
    "${ocr_source_dir}/db_net.cpp"
    "${ocr_source_dir}/crnn_net.cpp"
    "${ocr_source_dir}/utils.cpp"
    "${ocr_source_dir}/3rdparty/clipper2/clipper.engine.cpp"
    "${ocr_source_dir}/3rdparty/clipper2/clipper.offset.cpp"
    "${ocr_source_dir}/3rdparty/clipper2/clipper.rectclip.cpp"
)
target_compile_features(ocr PRIVATE cxx_std_17)
if(WIN32)
    set_target_properties(ocr PROPERTIES PREFIX "")
endif()
if(MSVC)
    target_compile_options(ocr PRIVATE /utf-8)
endif()
target_include_directories(ocr PRIVATE "${ocr_source_dir}" "${ocr_source_dir}/3rdparty")
target_link_libraries(ocr PRIVATE ${OpenCV_LIBS} ncnn OpenMP::OpenMP_CXX)
