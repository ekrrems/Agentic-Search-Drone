cmake_minimum_required(VERSION 3.16)
project(drone_explore)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(drone_interfaces REQUIRED)

# Grid, cost map, A*/Dijkstra, frontiers: plain C++, unit-tested
add_library(explore_core src/explore_core.cpp)
target_include_directories(explore_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(explore_core PUBLIC cxx_std_17)

add_executable(explore_node src/explore_node.cpp)
target_link_libraries(explore_node explore_core)
ament_target_dependencies(explore_node rclcpp sensor_msgs nav_msgs geometry_msgs visualization_msgs drone_interfaces)

install(TARGETS explore_core explore_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_explore_core test/test_explore_core.cpp)
  target_link_libraries(test_explore_core explore_core)
endif()

ament_package()
