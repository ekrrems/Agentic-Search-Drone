"""Skills + safety, next to the simulator:  ros2 launch drone_skills robot_skills.launch.py"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("drone_skills"), "config", "skills.yaml")
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", "43"),
        Node(package="drone_safety", executable="safety_node", name="safety_node",
             output="screen", parameters=[cfg]),
        Node(package="drone_skills", executable="skills_node", name="skills_node",
             output="screen", parameters=[cfg]),
    ])
