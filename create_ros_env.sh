#!/usr/bin/env bash
# Create a ROS 2 Jazzy conda environment on macOS (Apple Silicon) via RoboStack.
#   bash create_ros_env.sh            # env name: ros_env
#   ENV_NAME=myros bash create_ros_env.sh
# Afterwards:  conda activate ros_env  &&  bash setup.sh
set -e
ENV_NAME=${ENV_NAME:-ros_env}

# 1) conda: use an existing one, otherwise install Miniforge (conda-forge's conda) to ~/miniforge3
if command -v conda >/dev/null 2>&1; then
  CONDA=conda
elif [ -x "$HOME/miniforge3/bin/conda" ]; then
  CONDA="$HOME/miniforge3/bin/conda"
else
  echo "== installing Miniforge into ~/miniforge3"
  curl -fsSL -o /tmp/miniforge.sh \
    "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
  bash /tmp/miniforge.sh -b -p "$HOME/miniforge3"
  CONDA="$HOME/miniforge3/bin/conda"
  "$CONDA" init zsh bash >/dev/null      # makes `conda` available in new terminals
fi
echo "== using $($CONDA --version)"

# 2) The ROS 2 Jazzy environment (never install ROS into 'base')
if "$CONDA" env list | grep -q "^$ENV_NAME "; then
  echo "== env '$ENV_NAME' already exists, adding/updating packages"
else
  echo "== creating env '$ENV_NAME' (ros-jazzy-desktop, takes a few minutes)"
  "$CONDA" create -y -n "$ENV_NAME" -c conda-forge -c robostack-jazzy ros-jazzy-desktop
fi
"$CONDA" run -n "$ENV_NAME" conda config --env --add channels conda-forge
"$CONDA" run -n "$ENV_NAME" conda config --env --add channels robostack-jazzy
"$CONDA" run -n "$ENV_NAME" conda config --env --remove channels defaults 2>/dev/null || true

# 3) Build tools + this project's dependencies
"$CONDA" install -y -n "$ENV_NAME" -c conda-forge -c robostack-jazzy \
  ros-dev-tools compilers "cmake>=3.30" pkg-config make ninja colcon-common-extensions \
  ceres-solver eigen ros-jazzy-teleop-twist-keyboard
"$CONDA" run -n "$ENV_NAME" python -m pip install mujoco \
  pycollada trimesh scipy pillow        # AWS house converter
# Depth fusion (Depth Anything V2). pip torch bundles its own libomp: point it at the env's copy,
# otherwise torch + OpenCV abort with "OMP: Error #15".
"$CONDA" run -n "$ENV_NAME" python -m pip install torch transformers
# LLM agent (drone_agent): Python client for a local Ollama server (brew install ollama)
"$CONDA" run -n "$ENV_NAME" python -m pip install ollama
TL=$("$CONDA" run -n "$ENV_NAME" python -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))")
PREFIX=$("$CONDA" run -n "$ENV_NAME" python -c "import sys; print(sys.prefix)")
if [ -f "$TL/libomp.dylib" ] && [ ! -L "$TL/libomp.dylib" ] && [ -f "$PREFIX/lib/libomp.dylib" ]; then
  mv "$TL/libomp.dylib" "$TL/libomp.dylib.bak" && ln -s "$PREFIX/lib/libomp.dylib" "$TL/libomp.dylib"
fi

echo
echo "Done. Open a NEW terminal, then:"
echo "  conda activate $ENV_NAME"
echo "  ros2 run demo_nodes_cpp talker      # quick test (Ctrl+C to stop)"
echo "  cd $(cd "$(dirname "$0")" && pwd) && bash setup.sh"
