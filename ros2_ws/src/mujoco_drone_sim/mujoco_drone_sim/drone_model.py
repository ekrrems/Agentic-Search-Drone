"""The quadrotor as MJCF: Skydio X2 body, 4 rotors, stereo + chase cameras, IMU site + sensors.

build_drone_xml(out_dir) writes drone.xml (standalone). DroneSim attaches it into the house
(worlds/aws_small_house/house.xml) with MjSpec.attach, so house and drone stay separate files.
"""

from __future__ import annotations

import math
import os
import struct
import zlib

import numpy as np


def _write_png(path: str, rgb: np.ndarray) -> None:
    """Minimal PNG writer (RGB8), no Pillow needed."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6))
    png += chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)



ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def _stereo_cams(x: float, z: float, half_b: float, fovy: float) -> str:
    # Camera looks along body +x, image right = body -y, image up = body +z.
    cam = 'xyaxes="0 -1 0 0 0 1"'
    return (f'<camera name="stereo_left"  pos="{x} {half_b} {z}" {cam} fovy="{fovy:.4f}"/>\n'
            f'      <camera name="stereo_right" pos="{x} {-half_b} {z}" {cam} fovy="{fovy:.4f}"/>\n'
            f'      <camera name="chase" pos="-1.2 0 0.5" xyaxes="0 -1 0 0.3 0 1" mode="track"/>')


def _drone_x2(fovy: float, half_b: float):
    """Skydio X2 (MuJoCo Menagerie): textured mesh, 1.325 kg, rotors at (+-0.14, +-0.18)."""
    d = os.path.join(ASSET_DIR, "skydio_x2")
    assets = (f'<texture name="x2_tex" type="2d" file="{d}/X2_lowpoly_texture_SpinningProps_1024.png"/>\n'
              f'<material name="x2_mat" texture="x2_tex"/>\n'
              f'<mesh name="x2_mesh" file="{d}/X2_lowpoly.obj" scale="0.01 0.01 0.01"/>')
    rot = ((-0.14, -0.18, 0.05, -1), (-0.14, 0.18, 0.05, 1), (0.14, 0.18, 0.08, -1), (0.14, -0.18, 0.08, 1))
    rotors, actuators = "", ""
    for i, (x, y, z, spin) in enumerate(rot):
        rotors += (f'<geom name="rotor{i}_col" type="ellipsoid" size=".13 .13 .01" pos="{x} {y} {z}" mass=".25" '
                   f'rgba="0 0 0 0"/>\n<site name="rotor{i}" pos="{x} {y} {z}" size="0.01"/>\n')
        actuators += (f'<motor name="thrust{i}" site="rotor{i}" gear="0 0 1 0 0 {spin * 0.0201}" '
                      f'ctrllimited="true" ctrlrange="0 13"/>\n')
    body = f"""
    <body name="drone" pos="0 0 1">
      <freejoint name="drone_root"/>
      <geom type="mesh" mesh="x2_mesh" material="x2_mat" quat="0 0 1 1" contype="0" conaffinity="0" mass="0"/>
      <geom type="box" size=".06 .027 .02" pos=".04 0 .02" mass="0" rgba="0 0 0 0"/>
      <geom type="box" size=".06 .027 .02" pos=".04 0 .06" mass="0" rgba="0 0 0 0"/>
      <geom type="box" size=".05 .027 .02" pos="-.07 0 .065" mass="0" rgba="0 0 0 0"/>
      <geom type="ellipsoid" size=".16 .04 .02" pos="0 0 0.02" mass=".325" contype="0" conaffinity="0" rgba="0 0 0 0"/>
      {rotors}
      <site name="imu" pos="0 0 .02" size="0.01"/>
      {_stereo_cams(0.11, 0.04, half_b, fovy)}
    </body>"""
    return body, actuators, assets


def _drone_xml(width: int, height: int, hfov_deg: float, baseline: float):
    fovy = math.degrees(2 * math.atan(math.tan(math.radians(hfov_deg) / 2) * height / width))
    return (*_drone_x2(fovy, baseline / 2), fovy)


def build_drone_xml(out_dir: str, width: int = 640, height: int = 480, hfov_deg: float = 90.0,
                    baseline: float = 0.16) -> str:
    """The drone ALONE (body + rotors + cameras + IMU) as a standalone MJCF file.

    Used to put the drone into another scene (e.g. the AWS house) with MjSpec.attach:
    each file keeps resolving its own mesh/texture paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    drone_body, actuators, drone_assets, _ = _drone_xml(width, height, hfov_deg, baseline)
    xml = f"""<mujoco model="drone">
  <compiler angle="degree"/>
  <asset>
    {drone_assets}
  </asset>
  <worldbody>
    {drone_body}
  </worldbody>
  <actuator>
    {actuators}
  </actuator>
  <sensor>
    <accelerometer name="imu_acc" site="imu"/>
    <gyro name="imu_gyro" site="imu"/>
  </sensor>
</mujoco>
"""
    path = os.path.join(out_dir, "drone.xml")
    with open(path, "w") as f:
        f.write(xml)
    return path
