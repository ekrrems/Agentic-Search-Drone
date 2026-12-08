cmake_minimum_required(VERSION 3.16)
project(drone_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "action/GoTo.action"
  "action/LookAround.action"
  "srv/GetState.srv"
  "srv/PlanPath.srv"
  "srv/GetFrontiers.srv"
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
