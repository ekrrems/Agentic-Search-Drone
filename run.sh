#!/usr/bin/env bash
# Start MuJoCo sim + RigVis + RViz2.   bash run.sh [use_imu:=false] [rviz:=false] ...
ROOT="$(cd "$(dirname "$0")" && pwd)"
export ROS_DOMAIN_ID=43                     # MuJoCo project (Docker/Gazebo uses 42)
source "$ROOT/ros2_ws/install/setup.bash"
ros2 launch mujoco_drone_sim mujoco_rigvis.launch.py "$@"
