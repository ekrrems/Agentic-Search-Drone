import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("drone_mapping"), "config", "mapping.yaml")
    return LaunchDescription([
        Node(package="drone_mapping", executable="mapping_node", name="mapping_node",
             output="screen", parameters=[cfg]),
    ])
