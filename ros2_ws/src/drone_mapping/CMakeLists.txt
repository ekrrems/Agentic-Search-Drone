cmake_minimum_required(VERSION 3.16)
project(drone_mapping)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)

# The algorithm: plain C++ library, no ROS
add_library(grid_map src/grid_map.cpp)
target_include_directories(grid_map PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(grid_map PUBLIC cxx_std_17)

# The ROS node: wires topics to the library
add_executable(mapping_node src/mapping_node.cpp)
target_link_libraries(mapping_node grid_map)
ament_target_dependencies(mapping_node rclcpp sensor_msgs nav_msgs)

install(TARGETS grid_map mapping_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_grid_map test/test_grid_map.cpp)
  target_link_libraries(test_grid_map grid_map)
endif()

ament_package()
