cmake_minimum_required(VERSION 3.16)
project(drone_skills)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(drone_interfaces REQUIRED)

# Controller math: plain C++, unit-tested
add_library(skills_controller src/controller.cpp)
target_include_directories(skills_controller PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(skills_controller PUBLIC cxx_std_17)

add_executable(skills_node src/skills_node.cpp)
target_link_libraries(skills_node skills_controller)
ament_target_dependencies(skills_node rclcpp rclcpp_action geometry_msgs nav_msgs std_msgs std_srvs
  drone_interfaces)

install(TARGETS skills_controller skills_node
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_controller test/test_controller.cpp)
  target_link_libraries(test_controller skills_controller)
endif()

ament_package()
