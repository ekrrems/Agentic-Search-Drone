#!/usr/bin/env bash
# One-time setup for the MuJoCo project (native macOS, inside the ROS 2 conda env).
#   bash create_ros_env.sh      # first time only: makes the 'ros_env' conda env
#   conda activate ros_env
#   bash setup.sh
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"

# 1) RigVis from GitHub (kept as its own git repo under third_party/)
if [ ! -d "$ROOT/third_party/RigVis/.git" ]; then
  git clone https://github.com/ekrrems/Stereo-inertial-slam.git "$ROOT/third_party/RigVis"
else
  echo "RigVis already cloned: $ROOT/third_party/RigVis (git pull there to update)"
fi

# 2) AWS RoboMaker small house (Gazebo world, MIT-0). Its models are converted to MuJoCo in step 4.
AWS="$ROOT/third_party/aws-robomaker-small-house-world"
if [ ! -d "$AWS/.git" ]; then
  git clone -b ros1 --depth 1 https://github.com/aws-robotics/aws-robomaker-small-house-world.git "$AWS"
fi

# 3) Dependencies are installed by create_ros_env.sh. Check we're inside that env:
if ! command -v ros2 >/dev/null || ! python -c "import mujoco" 2>/dev/null; then
  echo "!! Run inside the ROS 2 conda env:  bash create_ros_env.sh && conda activate ros_env"; exit 1
fi

# 4) Convert the house once (SDF + COLLADA -> worlds/aws_small_house/house.xml, meshes/, textures/)
HOUSE="$ROOT/worlds/aws_small_house/house.xml"
if [ ! -f "$HOUSE" ]; then
  python "$ROOT/worlds/aws_small_house/convert_aws_house.py"
else
  echo "House already converted: $HOUSE"
fi

# 5) Build this workspace only
cd "$ROOT/ros2_ws"
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
echo
echo "Done. Run:  bash $ROOT/run.sh"
