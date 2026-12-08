from glob import glob

from setuptools import setup

package_name = "mujoco_drone_sim"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    package_data={package_name: ["assets/skydio_x2/*"]},
    include_package_data=True,
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Ekrem",
    description="MuJoCo quadrotor house simulation for RigVis",
    license="MIT",
    entry_points={
        "console_scripts": [
            "mujoco_drone = mujoco_drone_sim.sim_node:main",
        ],
    },
)
