cmake_minimum_required(VERSION 3.20)

option(OCR_SUPERBUILD "Build OCR with the dependencies in deps/" OFF)
if(OCR_SUPERBUILD)
    project(ocr_dependencies LANGUAGES C CXX)
    include(cmake/dependencies.cmake)
    return()
endif()

project(ocr_bridge LANGUAGES CXX)

set(S "${CMAKE_CURRENT_SOURCE_DIR}/src" CACHE PATH "OCR source directory")
get_filename_component(ocr_source_dir "${S}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

set(static_mingw_runtime OFF)
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set(static_mingw_runtime ON)
    # FindOpenMP may otherwise select MinGW DLL import libraries.
    foreach(runtime IN ITEMS gomp pthread)
        execute_process(
            COMMAND "${CMAKE_CXX_COMPILER}" "-print-file-name=lib${runtime}.a"
            OUTPUT_VARIABLE runtime_archive
            OUTPUT_STRIP_TRAILING_WHITESPACE
            COMMAND_ERROR_IS_FATAL ANY
        )
        if(NOT IS_ABSOLUTE "${runtime_archive}" OR NOT EXISTS "${runtime_archive}")
            message(FATAL_ERROR "The MinGW compiler must provide lib${runtime}.a")
        endif()
        set(OpenMP_${runtime}_LIBRARY "${runtime_archive}")
    endforeach()
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(OpenCV CONFIG REQUIRED COMPONENTS core imgproc geometry)
find_package(ncnn CONFIG REQUIRED)

if(static_mingw_runtime)
    foreach(dependency IN ITEMS ${OpenCV_LIBS} ncnn)
        get_target_property(library_type "${dependency}" TYPE)
        if(NOT library_type STREQUAL "STATIC_LIBRARY")
            message(FATAL_ERROR "${dependency} must be static for ppocr_ncnn.dll. Use the windows-x86_64 preset to build the bundled dependencies.")
        endif()
    endforeach()
endif()

add_library(ocr SHARED
    bridge.cpp
    "${ocr_source_dir}/model.cpp"
    "${ocr_source_dir}/db_net.cpp"
    "${ocr_source_dir}/crnn_net.cpp"
    "${ocr_source_dir}/ctc_decode.cpp"
    "${ocr_source_dir}/utils.cpp"
    "${ocr_source_dir}/3rdparty/clipper2/clipper.engine.cpp"
    "${ocr_source_dir}/3rdparty/clipper2/clipper.offset.cpp"
    "${ocr_source_dir}/3rdparty/clipper2/clipper.rectclip.cpp"
)
include(GenerateExportHeader)
generate_export_header(ocr)
target_include_directories(ocr PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ocr PRIVATE cxx_std_17)
if(WIN32)
    set_target_properties(ocr PROPERTIES PREFIX "" OUTPUT_NAME "ppocr_ncnn")
endif()
if(OCR_OUTPUT_DIR)
    set_target_properties(ocr PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${OCR_OUTPUT_DIR}")
endif()
if(static_mingw_runtime)
    target_link_options(ocr PRIVATE -static)
endif()
if(MSVC)
    target_compile_options(ocr PRIVATE /utf-8)
endif()
target_include_directories(ocr PUBLIC "${ocr_source_dir}" PRIVATE "${ocr_source_dir}/3rdparty")
target_link_libraries(ocr PRIVATE ${OpenCV_LIBS} ncnn OpenMP::OpenMP_CXX)

include(CTest)
if(BUILD_TESTING)
    add_executable(ctc_decode_test tests/ctc_decode.cpp "${ocr_source_dir}/ctc_decode.cpp")
    target_include_directories(ctc_decode_test PRIVATE "${ocr_source_dir}")
    target_compile_features(ctc_decode_test PRIVATE cxx_std_17)
    add_test(NAME ctc_decode COMMAND ctc_decode_test)

    add_executable(ocr_api_test tests/ocr_api.cpp)
    target_link_libraries(ocr_api_test PRIVATE ocr)
    target_compile_features(ocr_api_test PRIVATE cxx_std_17)
    add_test(NAME ocr_api COMMAND ocr_api_test)
endif()
