cmake_minimum_required(VERSION 3.12)
project(go2_controller)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(unitree_sdk2 CONFIG REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(yaml-cpp REQUIRED)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set(ONNXRUNTIME_ARCH aarch64)
else()
  set(ONNXRUNTIME_ARCH x64)
endif()
set(ONNXRUNTIME_ROOT
    "${PROJECT_SOURCE_DIR}/../../thirdparty/onnxruntime-linux-${ONNXRUNTIME_ARCH}-1.22.0"
    CACHE PATH "ONNX Runtime installation directory")
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h" OR
   NOT EXISTS "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
  message(FATAL_ERROR "Set ONNXRUNTIME_ROOT to an ONNX Runtime package for ${CMAKE_SYSTEM_PROCESSOR}")
endif()

include_directories(
  /usr/include/eigen3
  include
  ${ONNXRUNTIME_ROOT}/include
  ${PROJECT_SOURCE_DIR}/../../include/
)

link_libraries(
  unitree_sdk2 rt
  libboost_program_options.a libyaml-cpp.a fmt
  ${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so
)

file(GLOB_RECURSE ADD_SRC_LIST
  src/*.cpp
)

add_library(${PROJECT_NAME}_lib ${ADD_SRC_LIST})
link_libraries(${PROJECT_NAME}_lib)

add_executable(go2_ctrl main.cpp)

# Read-only telemetry subscriber for the joint-position plotter.
add_executable(go2_joint_logger tools/joint_logger.cpp)
