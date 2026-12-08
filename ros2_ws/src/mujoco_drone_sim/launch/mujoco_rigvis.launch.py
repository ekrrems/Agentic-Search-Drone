"""MuJoCo house + quadrotor + RigVis + RViz2 (separate project from the Docker/Gazebo one).

ROS_DOMAIN_ID 43, so it never mixes with the Docker setup (42) even if both run.

ros2 launch mujoco_drone_sim mujoco_rigvis.launch.py
    house_xml:=<file>       house MJCF (default: <project>/worlds/aws_small_house/house.xml)
    start_x/y/z:=<m>        start position (default -3.5 0 1.2 = AWS living room)
    viewer:=true|false      MuJoCo 3D window (house + drone). Uses mjpython on macOS.
    use_imu:=true|false     RigVis VIO on/off (MuJoCo's IMU is physically consistent)
    rviz:=true|false
    rigvis:=true|false      false = only the simulator (e.g. to record a bag or for RL tests)
    depth:=true|false       stereo + Depth Anything fusion (/fusion/*); needs torch + transformers
    skills:=true|false      skill server + safety node (GoTo, LookAround, GetState, Stop, e-stop)
    depth_hz:=<Hz>          fused frames per second (default 2; ~175 ms per frame on an M4)
    mujoco_gl:=egl|osmesa   only on Linux without a display (Docker); leave empty on macOS
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _maybe_gl(context):
    gl = LaunchConfiguration("mujoco_gl").perform(context)
    return [SetEnvironmentVariable("MUJOCO_GL", gl)] if gl else []


def generate_launch_description() -> LaunchDescription:
    sim_share = get_package_share_directory("mujoco_drone_sim")
    rigvis_share = get_package_share_directory("mujoco_rigvis_bridge")
    # <project>/ros2_ws/install/mujoco_drone_sim/share/mujoco_drone_sim -> <project>
    project = os.path.abspath(os.path.join(sim_share, *[".."] * 5))

    def sim_node(context):
        """Build the simulator node once launch arguments are known (they become plain values here)."""
        get = lambda k: LaunchConfiguration(k).perform(context)
        overrides = {
            "house_xml": os.path.expanduser(get("house_xml")),
            "start_pos": [float(get("start_x")), float(get("start_y")), float(get("start_z"))],
            "viewer": get("viewer").lower() == "true",
        }
        if not os.path.isfile(overrides["house_xml"]):
            raise RuntimeError(f"house not found: {overrides['house_xml']}  (run setup.sh, it converts the AWS house)")
        print(f"[mujoco_rigvis.launch] house: {overrides['house_xml']}  "
              f"start: {overrides['start_pos']}", flush=True)
        return [Node(
            package="mujoco_drone_sim",
            executable="mujoco_drone",
            name="mujoco_drone",
            output="screen",
            emulate_tty=True,
            # macOS needs mjpython for the viewer window; plain python otherwise.
            prefix="mjpython" if overrides["viewer"] else None,
            parameters=[os.path.join(sim_share, "config", "mujoco_drone.yaml"), overrides],
        )]

    rigvis = Node(
        package="mujoco_rigvis_bridge",
        executable="rigvis_bridge_node",
        name="rigvis_bridge",
        output="screen",
        emulate_tty=True,
        condition=IfCondition(LaunchConfiguration("rigvis")),
        parameters=[
            os.path.join(rigvis_share, "config", "rigvis_mujoco.yaml"),
            {
                "use_imu": ParameterValue(LaunchConfiguration("use_imu"), value_type=bool),
                # MuJoCo's IMU behaves like a real one: use RigVis' default noise model.
                "vio.gyro_noise": -1.0,
                "vio.accel_noise": -1.0,
                "vio.gyro_bias_walk": -1.0,
                "vio.accel_bias_walk": -1.0,
                "output_dir": LaunchConfiguration("output_dir"),
            },
        ],
    )

    depth = Node(
        package="mujoco_depth_fusion",
        executable="depth_fusion",
        name="depth_fusion",
        output="screen",
        emulate_tty=True,
        condition=IfCondition(LaunchConfiguration("depth")),
        parameters=[{
            "rate_hz": ParameterValue(LaunchConfiguration("depth_hz"), value_type=float),
            "use_sim_time": True,
        }],
    )

    # Skills + safety: every velocity command (skills, teleop, agent) goes /cmd_vel_raw -> safety -> sim
    skills_cfg = os.path.join(get_package_share_directory("drone_skills"), "config", "skills.yaml")
    safety = Node(package="drone_safety", executable="safety_node", name="safety_node", output="screen",
                  parameters=[skills_cfg], condition=IfCondition(LaunchConfiguration("skills")))
    skills = Node(package="drone_skills", executable="skills_node", name="skills_node", output="screen",
                  parameters=[skills_cfg], condition=IfCondition(LaunchConfiguration("skills")))

    # Occupancy grid + A* planner + frontiers (goto follows its paths, the agent explores with it)
    explore_cfg = os.path.join(get_package_share_directory("drone_explore"), "config", "explore.yaml")
    explore = Node(package="drone_explore", executable="explore_node", name="explore_node", output="screen",
                   parameters=[explore_cfg], condition=IfCondition(LaunchConfiguration("explore")))

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="rigvis_rviz",
        arguments=["-d", os.path.join(rigvis_share, "rviz", "rigvis.rviz")],
        parameters=[{"use_sim_time": True}],
        output="screen",
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    default_house = os.path.join(project, "worlds", "aws_small_house", "house.xml")

    return LaunchDescription([
        DeclareLaunchArgument("house_xml", default_value=default_house),
        DeclareLaunchArgument("start_x", default_value="-3.5"),
        DeclareLaunchArgument("start_y", default_value="0.0"),
        DeclareLaunchArgument("start_z", default_value="1.2"),
        DeclareLaunchArgument("viewer", default_value="true"),
        DeclareLaunchArgument("use_imu", default_value="true"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("rigvis", default_value="true"),
        DeclareLaunchArgument("depth", default_value="true"),
        DeclareLaunchArgument("skills", default_value="true"),
        DeclareLaunchArgument("explore", default_value="true"),
        DeclareLaunchArgument("depth_hz", default_value="2.0"),
        DeclareLaunchArgument("mujoco_gl", default_value=""),
        DeclareLaunchArgument("output_dir", default_value=os.path.join(project, "output", "rigvis")),
        SetEnvironmentVariable("ROS_DOMAIN_ID", "43"),
        OpaqueFunction(function=_maybe_gl),
        OpaqueFunction(function=sim_node),
        rigvis,
        depth,
        safety,
        skills,
        explore,
        rviz,
    ])
