"""ROS-free MuJoCo quadrotor simulation: physics, flight controller, IMU, stereo rendering.

Keep this file free of ROS so it can be reused directly as a Gymnasium / RL environment.

    sim = DroneSim(SimConfig(house_xml=".../worlds/aws_small_house/house.xml"))
    sim.set_velocity_command(0.3, 0, 0, 0) # body-heading frame: forward, left, up, yaw rate
    sim.step_for(0.1)
    acc, gyro = sim.imu()
    left, right = sim.render_stereo()

Run `python -m mujoco_drone_sim.drone_sim` for a quick self-test (hover IMU + stereo PNGs).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .drone_model import build_drone_xml


@dataclass
class SimConfig:
    width: int = 640
    height: int = 480
    hfov_deg: float = 90.0
    baseline_m: float = 0.16
    seed: int = 7                # IMU noise RNG
    house_xml: str = ""          # house MJCF (required), e.g. <project>/worlds/aws_small_house/house.xml
    start_pos: tuple = (-3.5, 0.0, 1.2)       # AWS house living room
    start_yaw: float = 0.0
    # IMU noise per sample (std). Real MEMS IMUs are noisier; RigVis' defaults are 0.2 / 0.005.
    accel_noise: float = 0.02
    gyro_noise: float = 0.002
    accel_bias: tuple = (0.0, 0.0, 0.0)
    gyro_bias: tuple = (0.0, 0.0, 0.0)
    # Controller limits
    max_tilt_deg: float = 30.0
    max_speed: float = 1.5
    max_yaw_rate: float = 1.5
    scene_dir: str = field(default_factory=lambda: os.path.expanduser("~/.cache/mujoco_drone_sim"))


def _quat_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q_wxyz)
    return R.reshape(3, 3)


def _vee(M: np.ndarray) -> np.ndarray:
    return np.array([M[2, 1], M[0, 2], M[1, 0]])


class DroneSim:
    """Quadrotor in a textured house. Control: velocity command -> geometric attitude controller."""

    def __init__(self, cfg: SimConfig | None = None, render: bool = True):
        self.cfg = cfg or SimConfig()
        house = os.path.expanduser(self.cfg.house_xml)
        if not house or not os.path.isfile(house):
            raise FileNotFoundError(f"house_xml not found: '{house}'. Build it with "
                                    "worlds/aws_small_house/convert_aws_house.py (setup.sh does this).")
        self.model = self._house_with_drone(house)
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(self.cfg.seed + 1)

        m = self.model
        self.body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "drone")
        self.mass = float(m.body_subtreemass[self.body_id])
        self.J = np.array(m.body_inertia[self.body_id])
        self.g = -float(m.opt.gravity[2])
        self.acc_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_acc")]
        self.gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]

        # Mixer: [T, tau_x, tau_y, tau_z] = A @ f. Built from the actuator definitions so it
        # always matches the physics.
        # Lever arms are taken about the centre of mass (the camera bar shifts it forward).
        com = m.body_ipos[self.body_id]
        A = np.zeros((4, 4))
        for i in range(4):
            site = m.actuator_trnid[i, 0]
            x, y = m.site_pos[site][:2] - com[:2]
            gear = m.actuator_gear[i]
            A[:, i] = [gear[2], y * gear[2], -x * gear[2], gear[5]]
        self.mixer_inv = np.linalg.inv(A)
        self.f_max = float(m.actuator_ctrlrange[0, 1])

        # Gains: position/velocity (per axis) and attitude (scaled by inertia, ~15 rad/s).
        self.kp = np.array([2.0, 2.0, 3.0])
        self.kv = np.array([2.5, 2.5, 3.5])
        wn = 15.0
        self.kR = self.J * wn ** 2
        self.kw = self.J * 2 * 0.9 * wn
        self.ki = np.array([0.4, 0.4, 0.8])   # removes steady offsets (e.g. thrust mismatch)

        self.cmd = np.zeros(4)  # vx, vy, vz (heading frame), yaw_rate
        self.reset()

        self.renderer = mujoco.Renderer(m, self.cfg.height, self.cfg.width) if render else None
        # What the cameras see: MuJoCo shows geom groups 0-2 by default. The house puts its ceiling in
        # group 4 (hidden in the interactive viewer so you can look in from above), but the drone's
        # cameras must see it: otherwise the top of every image is a black void, which ruins depth
        # (Depth Anything invents geometry there) and gives the SLAM nothing to track up there.
        # Group 3 (the red collision boxes) stays hidden.
        self.cam_opt = mujoco.MjvOption()
        self.cam_opt.geomgroup[4] = 1
        fovy = m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "stereo_left")]
        fy = (self.cfg.height / 2) / math.tan(math.radians(fovy) / 2)
        self.intrinsics = dict(fx=fy, fy=fy, cx=self.cfg.width / 2, cy=self.cfg.height / 2,
                               width=self.cfg.width, height=self.cfg.height)

    def _house_with_drone(self, house_xml: str) -> mujoco.MjModel:
        """Load a house and the drone as two specs, attach the drone, compile one model."""
        c = self.cfg
        drone_xml = build_drone_xml(c.scene_dir, c.width, c.height, c.hfov_deg, c.baseline_m)
        house = mujoco.MjSpec.from_file(house_xml)
        drone = mujoco.MjSpec.from_file(drone_xml)
        # prefix="": names stay "drone", "stereo_left", "imu_acc", ... (the lookups below rely on that).
        # Without it MuJoCo prepends "/" to every attached name.
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # "empty prefix may prevent saving": we never save this model
            house.attach(drone, frame=house.worldbody.add_frame(), prefix="")
        house.option.timestep = 0.002
        house.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        return house.compile()

    # ------------------------------------------------------------------ state
    def reset(self, pos=None, yaw=None, keep_time: bool = False):
        t = self.data.time if hasattr(self, "data") else 0.0
        mujoco.mj_resetData(self.model, self.data)
        if keep_time:  # ROS: sim time (/clock) must never jump backwards
            self.data.time = t
        pos = np.array(self.cfg.start_pos if pos is None else pos, float)
        yaw = self.cfg.start_yaw if yaw is None else yaw
        self.data.qpos[0:3] = pos
        self.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.p_des = pos.copy()
        self.yaw_des = yaw
        self.i_err = np.zeros(3)
        self.cmd[:] = 0
        hover = self.mass * self.g / 4
        self.data.ctrl[:] = hover
        mujoco.mj_forward(self.model, self.data)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def pose(self):
        """World position, quaternion (w, x, y, z), world linear velocity, body angular velocity."""
        d = self.data
        return d.qpos[0:3].copy(), d.qpos[3:7].copy(), d.qvel[0:3].copy(), d.qvel[3:6].copy()

    def imu(self, noisy: bool = True):
        """Accelerometer (specific force, +g up at rest) and gyro, in the body (IMU) frame."""
        acc = self.data.sensordata[self.acc_adr:self.acc_adr + 3].copy()
        gyro = self.data.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
        if noisy:
            acc += np.array(self.cfg.accel_bias) + self.rng.normal(0, self.cfg.accel_noise, 3)
            gyro += np.array(self.cfg.gyro_bias) + self.rng.normal(0, self.cfg.gyro_noise, 3)
        return acc, gyro

    def collided(self) -> bool:
        """True if any drone geom touches something (useful as an RL termination signal)."""
        for c in self.data.contact[: self.data.ncon]:
            if self.model.geom_bodyid[c.geom1] == self.body_id or self.model.geom_bodyid[c.geom2] == self.body_id:
                return True
        return False

    # ------------------------------------------------------------------ control
    def set_velocity_command(self, vx: float, vy: float, vz: float, yaw_rate: float):
        """Velocities in the heading frame (x forward, y left, z up), like Gazebo VelocityControl."""
        c = self.cfg
        v = np.array([vx, vy, vz], float)
        n = np.linalg.norm(v)
        if n > c.max_speed:
            v *= c.max_speed / n
        self.cmd[:3] = v
        self.cmd[3] = float(np.clip(yaw_rate, -c.max_yaw_rate, c.max_yaw_rate))

    def _controller(self, dt: float):
        d = self.data
        p, q, v, w = d.qpos[0:3], d.qpos[3:7], d.qvel[0:3], d.qvel[3:6]
        R = _quat_to_rot(q)

        # Command in heading frame -> world; integrate the reference so it holds position at rest.
        self.yaw_des += self.cmd[3] * dt
        cy, sy = math.cos(self.yaw_des), math.sin(self.yaw_des)
        v_des = np.array([cy * self.cmd[0] - sy * self.cmd[1], sy * self.cmd[0] + cy * self.cmd[1], self.cmd[2]])
        self.p_des += v_des * dt
        err = self.p_des - p
        if np.linalg.norm(err) > 1.0:        # blocked by a wall: don't wind up
            self.p_des = p + err / np.linalg.norm(err) * 1.0
            err = self.p_des - p

        self.i_err = np.clip(self.i_err + err * dt, -0.5, 0.5)
        a_des = self.kp * err + self.kv * (v_des - v) + self.ki * self.i_err
        f_des = self.mass * (a_des + np.array([0, 0, self.g]))
        # Tilt limit
        max_tilt = math.radians(self.cfg.max_tilt_deg)
        horiz = np.linalg.norm(f_des[:2])
        if f_des[2] < 0.3 * self.mass * self.g:
            f_des[2] = 0.3 * self.mass * self.g
        if horiz > f_des[2] * math.tan(max_tilt):
            f_des[:2] *= f_des[2] * math.tan(max_tilt) / horiz

        z_d = f_des / np.linalg.norm(f_des)
        x_c = np.array([cy, sy, 0.0])
        y_d = np.cross(z_d, x_c)
        y_d /= np.linalg.norm(y_d)
        x_d = np.cross(y_d, z_d)
        R_d = np.column_stack([x_d, y_d, z_d])

        e_R = 0.5 * _vee(R_d.T @ R - R.T @ R_d)
        w_d = R.T @ R_d @ np.array([0, 0, self.cmd[3]])
        e_w = w - w_d
        tau = -self.kR * e_R - self.kw * e_w
        thrust = float(f_des @ R[:, 2])

        f = self.mixer_inv @ np.array([thrust, *tau])
        d.ctrl[:] = np.clip(f, 0.0, self.f_max)

    def step(self, n: int = 1):
        dt = self.model.opt.timestep
        for _ in range(n):
            self._controller(dt)
            mujoco.mj_step(self.model, self.data)

    def step_for(self, seconds: float):
        self.step(max(1, int(round(seconds / self.model.opt.timestep))))

    # ------------------------------------------------------------------ rendering
    def render_camera(self, name: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=name, scene_option=self.cam_opt)
        return self.renderer.render().copy()

    def render_depth(self, name: str = "stereo_left") -> np.ndarray:
        """Ground-truth depth (metres along the camera's optical axis), float32 HxW."""
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=name, scene_option=self.cam_opt)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        return depth

    def render_stereo(self):
        return self.render_camera("stereo_left"), self.render_camera("stereo_right")

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def _self_test():
    import argparse
    import time
    from .drone_model import _write_png
    ap = argparse.ArgumentParser(description="Hover + short flight + stereo images")
    ap.add_argument("--house", required=True, help="house MJCF, e.g. <project>/worlds/aws_small_house/house.xml")
    ap.add_argument("--start", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"))
    a = ap.parse_args()
    cfg = SimConfig(house_xml=a.house)
    if a.start:
        cfg.start_pos = tuple(a.start)
    sim = DroneSim(cfg)
    print(f"mass {sim.mass:.3f} kg, inertia {sim.J}, intrinsics {sim.intrinsics}")
    sim.step_for(2.0)
    p, q, v, _ = sim.pose()
    acc, gyro = sim.imu(noisy=False)
    print(f"hover after 2 s: pos {p.round(3)}, |v| {np.linalg.norm(v):.4f}, acc {acc.round(3)}, gyro {gyro.round(4)}")
    sim.set_velocity_command(0.5, 0, 0, 0.3)
    sim.step_for(3.0)
    p, *_ = sim.pose()
    print(f"after 3 s forward+yaw: pos {p.round(2)}, collided {sim.collided()}")
    t0 = time.time()
    left, right = sim.render_stereo()
    print(f"stereo render {1000 * (time.time() - t0):.1f} ms, {left.shape}")
    out = os.path.join(sim.cfg.scene_dir, "selftest")
    os.makedirs(out, exist_ok=True)
    _write_png(os.path.join(out, "left.png"), left)
    _write_png(os.path.join(out, "right.png"), right)
    sim.renderer.update_scene(sim.data, camera="chase")
    _write_png(os.path.join(out, "chase.png"), sim.renderer.render())
    print("images in", out)
    sim.close()


if __name__ == "__main__":
    _self_test()
