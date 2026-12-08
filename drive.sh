#!/usr/bin/env bash
# Keyboard-fly the MuJoCo drone (second terminal, same conda env).
#   i/, forward/back  j/l turn  J/L strafe  t/b up/down  k stop  z/q slower/faster
# Commands go through the safety node (speed limits, geofence, e-stop): run.sh starts it.
# A tap moves for ~1 s (safety cmd_timeout_s), hold the key to keep moving, k = stop.
# Crashed?  ros2 topic pub --once /drone/reset std_msgs/msg/Empty
ROOT="$(cd "$(dirname "$0")" && pwd)"
export ROS_DOMAIN_ID=43
unset ROS_LOCALHOST_ONLY
source "$ROOT/ros2_ws/install/setup.bash"
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args \
  -r cmd_vel:=/cmd_vel_raw -p speed:=0.3 -p turn:=0.4
