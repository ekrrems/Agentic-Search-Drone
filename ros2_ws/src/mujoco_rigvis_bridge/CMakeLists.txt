cmake_minimum_required(VERSION 3.22)
project(mujoco_rigvis_bridge)

if(NOT CMAKE_BUILD_TYPE)
  # RigVis is Eigen/OpenCV heavy: an unoptimised build is several times slower.
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)

# RigVis is built from source as part of this package (static lib, no install).
# Default: <project>/third_party/RigVis. Override with -DRIGVIS_ROOT=/path.
set(RIGVIS_ROOT
  "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/RigVis"
  CACHE PATH "RigVis source tree")
get_filename_component(RIGVIS_ROOT "${RIGVIS_ROOT}" ABSOLUTE)
if(NOT EXISTS "${RIGVIS_ROOT}/CMakeLists.txt")
  message(FATAL_ERROR "RigVis not found at ${RIGVIS_ROOT}")
endif()
message(STATUS "RigVis source: ${RIGVIS_ROOT}")
add_subdirectory("${RIGVIS_ROOT}" "${CMAKE_BINARY_DIR}/rigvis" EXCLUDE_FROM_ALL)

# Live dense-map publishing needs StereoFrontend::denseClouds() (one-line getter, not in
# every RigVis version). Without it the dense map is still exported to PLY on shutdown.
file(READ "${RIGVIS_ROOT}/include/StereoFrontend.hpp" RIGVIS_FRONTEND_HPP)
string(FIND "${RIGVIS_FRONTEND_HPP}" "denseClouds()" RIGVIS_DENSE_POS)
if(RIGVIS_DENSE_POS GREATER -1)
  set(RIGVIS_HAS_DENSE_ACCESSOR 1)
else()
  set(RIGVIS_HAS_DENSE_ACCESSOR 0)
  message(WARNING "RigVis has no StereoFrontend::denseClouds(): /rigvis/map_dense disabled (PLY export still works)")
endif()

add_executable(rigvis_bridge_node src/rigvis_bridge_node.cpp)
target_compile_options(rigvis_bridge_node PRIVATE -Wall -Wextra)
target_compile_definitions(rigvis_bridge_node PRIVATE RIGVIS_HAS_DENSE_ACCESSOR=${RIGVIS_HAS_DENSE_ACCESSOR})
target_link_libraries(rigvis_bridge_node rigvis)
ament_target_dependencies(rigvis_bridge_node
  rclcpp
  sensor_msgs
  nav_msgs
  geometry_msgs
  tf2_ros
  cv_bridge
  message_filters
)

install(TARGETS rigvis_bridge_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config rviz DESTINATION share/${PROJECT_NAME})

ament_package()
