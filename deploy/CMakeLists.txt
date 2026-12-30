cmake_minimum_required(VERSION 3.16)
project(go2_wild_locomotion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED)

# Locate ONNXRuntime C++ SDK (pass -DORT_ROOT=/path/to/onnxruntime or set env ORT_ROOT)
set(ORT_ROOT "" CACHE PATH "Path to ONNXRuntime C++ SDK (containing include/ and lib/)")
if(NOT ORT_ROOT AND DEFINED ENV{ORT_ROOT})
  set(ORT_ROOT "$ENV{ORT_ROOT}")
endif()
if(NOT ORT_ROOT)
  foreach(_cand
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
      "/usr/local")
    if(EXISTS "${_cand}/include/onnxruntime_cxx_api.h")
      set(ORT_ROOT "${_cand}")
      break()
    endif()
  endforeach()
endif()

if(NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR
    "ONNXRuntime C++ headers not found. Pass -DORT_ROOT=/path/to/onnxruntime-linux-aarch64-1.18.1 "
    "or place it under deploy/third_party/onnxruntime.")
endif()

find_library(ORT_LIB NAMES onnxruntime HINTS "${ORT_ROOT}/lib" REQUIRED)
set(ORT_INCLUDE_DIR "${ORT_ROOT}/include")
get_filename_component(ORT_LIB_DIR "${ORT_LIB}" DIRECTORY)
message(STATUS "Using ONNXRuntime: ${ORT_LIB} (headers: ${ORT_INCLUDE_DIR})")

add_library(wild_core STATIC src/wild_core.cpp)
target_include_directories(wild_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${ORT_INCLUDE_DIR}"
  ${EIGEN3_INCLUDE_DIRS}
)
target_compile_options(wild_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(wild_core PUBLIC "${ORT_LIB}" Threads::Threads)

# 1) Standalone C++ vs Python equivalence & latency benchmark (no ROS/SDK required)
add_executable(test_wild_core src/test_wild_core.cpp)
target_link_libraries(test_wild_core PRIVATE wild_core)
set_target_properties(test_wild_core PROPERTIES
  BUILD_RPATH "${ORT_LIB_DIR}"
  INSTALL_RPATH "${ORT_LIB_DIR}"
)

# 2) Real-robot 500 Hz / 50 Hz ROS1 + unitree_sdk2 C++ controller
find_package(unitree_sdk2 QUIET)
find_package(yaml-cpp QUIET)
set(ROS_ROOT "/opt/ros/noetic" CACHE PATH "ROS1 Noetic install prefix")

if(unitree_sdk2_FOUND AND yaml-cpp_FOUND AND EXISTS "${ROS_ROOT}/include/ros/ros.h")
  add_executable(wild_real_cpp src/wild_real_cpp.cpp)
  target_include_directories(wild_real_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${ROS_ROOT}/include"
    ${EIGEN3_INCLUDE_DIRS}
  )
  target_link_directories(wild_real_cpp PRIVATE "${ROS_ROOT}/lib")
  target_compile_options(wild_real_cpp PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
  target_link_libraries(wild_real_cpp PRIVATE
    wild_core
    unitree_sdk2
    yaml-cpp
    roscpp
    roscpp_serialization
    rosconsole
    rostime
    tf2_ros
    tf2
    Threads::Threads
  )
  set_target_properties(wild_real_cpp PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}:${ROS_ROOT}/lib:/usr/local/lib"
    INSTALL_RPATH "${ORT_LIB_DIR}:${ROS_ROOT}/lib:/usr/local/lib"
  )
else()
  message(WARNING "Skipping wild_real_cpp (requires unitree_sdk2, yaml-cpp, and ROS1 Noetic at ${ROS_ROOT}).")
endif()
