# home-mapper-persona

An indoor drone you can talk to. Ask it *"find the fridge and go near it"*: a local LLM plans with
robot tools, the drone surveys the house, a vision-language model spots the object, its 3D position
is measured from depth, and the drone flies to it. Mapping runs on my own stereo-inertial SLAM
([RigVis](https://github.com/ekrrems/Stereo-inertial-slam)), everything runs locally on a MacBook
(MuJoCo, ROS 2 Jazzy, Ollama), no cloud.

![Drone flying through the house while RigVis builds the colored 3D map](docs/images/demo.gif)

*Left: MuJoCo simulation and the drone's stereo camera. Right: the 3D map RigVis builds while it
flies (offline replay of a recorded flight, sped up).*

What a request looks like (illustrative trace, shortened):

```
you> could you find the dumbbells and go near them
  → find_object({"name": "dumbbells"})
    look for dumbbells: not in view
  → survey_house({"target": "dumbbells"})
    survey 3/18: dumbbells found from spot_2
  ← found dumbbells at x=1.92 y=-2.40 z=0.35 (2.6 m from the drone). Saved as place 'dumbbells'
  → goto_place({"name": "dumbbells"})
  ← arrived (final distance 0.08 m)
drone> I'm 1 m in front of the dumbbells, facing them.
```

## Architecture

```mermaid
flowchart LR
  U[you] --> A[drone_agent<br/>Ollama LLM, ReAct + tools]
  A -- describe / locate --> V[VLM qwen2.5vl]
  A -- actions & services --> S[drone_skills<br/>goto, look_around, state]
  S -- /cmd_vel_raw --> F[drone_safety<br/>speed, geofence, e-stop,<br/>3D obstacle corridor]
  F -- cmd_vel --> M[MuJoCo sim<br/>Skydio X2, AWS house,<br/>stereo 10 Hz, IMU 200 Hz]
  M -- stereo + IMU --> R[RigVis bridge<br/>stereo-inertial SLAM,<br/>colored dense map]
  M -- stereo --> D[depth fusion<br/>SGBM + Depth Anything V2]
  D -- metric depth --> F
  D -- metric depth --> A
  R --> RV[RViz]
```

| Package | What it does |
|---|---|
| `mujoco_drone_sim` | MuJoCo simulation: Skydio X2 in the AWS RoboMaker small house, stereo cameras, IMU, velocity controller. The core (`drone_sim.py`) has no ROS, so it can be reused for RL. |
| `mujoco_rigvis_bridge` | Runs RigVis (C++) on the sim's stereo + IMU: pose, path, sparse map and a colored dense map that follows loop closures. |
| `mujoco_depth_fusion` | Stereo SGBM + Depth Anything V2, scale-aligned and fused into metric depth. |
| `drone_safety` | The only node that talks to the motors. Speed limits, geofence, e-stop, and obstacle stopping from depth: the box the drone sweeps is checked in 3D, speed is limited so it can brake in time, and close obstacles are remembered through the stereo blind spot. |
| `drone_skills` | ROS 2 actions/services the agent uses: `goto`, `look_around`, `get_state`, `stop`. |
| `drone_interfaces` | Action and service definitions. |
| `drone_agent` | LLM agent (local Ollama): tool calling, places memory, house survey, VLM object search, 3D object localization (bounding box + depth + pose). |
| `drone_explore` | 2D occupancy grid from depth (log-odds, ray tracing in the flight height band), A* paths through doorways with a wall-clearance cost, and frontier exploration. `goto` follows its paths; `survey_house` explores with it. |
| `drone_mapping` | Occupancy grid mapping, work in progress (my own C++ implementation). |

## What makes it work

- **IMU-aided tracking in RigVis.** The frontend predicts each frame's motion from the IMU instead of
  a constant-velocity model, and rejects PnP solutions that disagree with it (wrong poses on nearly
  blank walls). Loop closures that imply more drift than possible indoors are refused.
  Offline replay of two survey flights in the sim: map trajectory error **3-6 cm RMSE**, where the
  same flights diverged completely before.
- **Safety that does not trust anyone.** Skills, keyboard teleop and the LLM all go through the
  safety node. 16 unit tests, checked against rendered sim depth.
- **Objects get coordinates, not just a "yes".** The VLM must box the object and confirm the crop;
  the box's depth gives the 3D position, and the drone goes 1 m in front of it.
- **Small-model guards for tool calling.** Tool calls written as text are parsed and executed,
  announced-but-not-done actions are nudged once, required models are checked at startup.

## Quick start

| Step | Command | What you should see |
|---|---|---|
| 1. Install (once) | `bash create_ros_env.sh && conda activate ros_env && bash setup.sh` | `Done. Run: bash run.sh` |
| 2. Models (once) | `ollama pull qwen2.5:7b && ollama pull qwen2.5vl:7b` | both listed in `ollama list` |
| 3. Start the drone | `bash run.sh viewer:=false` | RViz with the drone, path and growing map |
| 4. Talk to it | `ros2 run drone_agent agent_cli` (2nd terminal, see Run) | `you>` prompt: try *"where are you"*, *"find the fridge and go near it"* |

![Final map of the house](docs/images/map_final.jpg)

## Setup (macOS Apple Silicon, once)

```zsh
bash create_ros_env.sh && conda activate ros_env    # ROS 2 Jazzy via RoboStack + deps
bash setup.sh                                        # clones RigVis + AWS house, converts it, builds
brew install ollama && ollama serve &                # local LLMs
ollama pull qwen2.5:7b && ollama pull qwen2.5vl:7b
```

## Run

```zsh
bash run.sh viewer:=false                 # sim + SLAM + depth fusion + safety + skills + RViz
# second terminal
conda activate ros_env && source ros2_ws/install/setup.zsh && export ROS_DOMAIN_ID=43
ros2 run drone_agent agent_cli            # talk to the drone
bash drive.sh                             # or fly it with the keyboard
```

In the agent: `/state`, `/stop`, `/estop`, `/release`, `/places`, `/quit`; Ctrl+C cancels the current
request. Maps and trajectory are written to `output/rigvis/` when the launch is stopped.

Tests: `colcon test --packages-select drone_safety drone_skills drone_agent && colcon test-result --verbose`

## Topics (ROS_DOMAIN_ID 43)

| Topic | Type | From |
|---|---|---|
| /drone/camera/stereo_{left,right}/image_raw, camera_info | Image, CameraInfo | sim, 10 Hz, 640x480, fx 320, baseline 0.16 m |
| /drone/imu | Imu (FLU) | sim, 200 Hz |
| /drone/odom, /drone/camera/stereo_left/depth_gt | Odometry, Image | sim ground truth (evaluation) |
| /cmd_vel_raw → /model/mapping_camera_drone/cmd_vel | Twist | skills/teleop → safety → sim |
| /safety/front_clearance, /safety/estop_state, /safety/estop | Float32, Bool, SetBool | safety |
| /skills/goto, /skills/look_around, /skills/get_state, /skills/stop | actions, services | skills |
| /rigvis/odom, /rigvis/path, /rigvis/map_sparse, /rigvis/map_dense | Odometry, Path, PointCloud2 | RigVis bridge |
| /fusion/depth_{stereo,mono,fused}, /fusion/cloud | Image 32FC1, PointCloud2 | depth fusion |

## Limitations (next steps)

- Exploration is greedy (best frontier next) and objects are searched with a fixed 4-direction look
  at each stop. Next: a coverage grid for "where haven't I looked yet" and VLM-guided frontier choice.
- The agent's pose and obstacle memory still use the sim's odometry; RigVis is used for mapping.
- Ideas after that: a learned recovery policy (RL) for tight spots, several drones splitting the
  house and merging their maps, feed-forward 3D reconstruction models next to RigVis.

## Credits

AWS RoboMaker small house world (MIT-0), Skydio X2 model from MuJoCo Menagerie, Depth Anything V2,
Qwen2.5 / Qwen2.5-VL via Ollama.
