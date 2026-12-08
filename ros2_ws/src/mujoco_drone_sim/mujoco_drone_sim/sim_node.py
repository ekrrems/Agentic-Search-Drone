"""ROS 2 wrapper around DroneSim. Publishes the SAME topics as the Gazebo setup, so
rigvis_bridge, drive.sh and the RViz config work unchanged.

Published
  /clock                                         rosgraph_msgs/Clock      (sim time)
  /drone/camera/stereo_left/image_raw            sensor_msgs/Image (rgb8)
  /drone/camera/stereo_right/image_raw
  /drone/camera/stereo_left/camera_info          sensor_msgs/CameraInfo
  /drone/camera/stereo_right/camera_info
  /drone/imu                                     sensor_msgs/Imu          (base_link, FLU)
  /drone/camera/stereo_left/depth_gt             sensor_msgs/Image 32FC1  (true depth, metres)
  /drone/gazebo/pose                             geometry_msgs/Pose       (ground truth, name kept)
  /drone/odom                                    nav_msgs/Odometry        (ground truth)
  TF odom -> base_link                           (ground truth)
Subscribed
  /model/mapping_camera_drone/cmd_vel            geometry_msgs/Twist      (heading frame)
"""

from __future__ import annotations

import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, Imu
from std_msgs.msg import Empty
from tf2_ros import TransformBroadcaster

from .drone_sim import DroneSim, SimConfig


def _stamp(t: float):
    from builtin_interfaces.msg import Time
    s = int(t)
    return Time(sec=s, nanosec=int(round((t - s) * 1e9)) % 1_000_000_000)


class MujocoDroneNode(Node):
    def __init__(self):
        super().__init__("mujoco_drone")
        p = self.declare_parameter
        cfg = SimConfig(
            width=p("width", 640).value,
            height=p("height", 480).value,
            hfov_deg=p("hfov_deg", 90.0).value,
            baseline_m=p("baseline_m", 0.16).value,
            seed=p("seed", 7).value,
            house_xml=p("house_xml", "").value,
            start_pos=tuple(p("start_pos", [-3.5, 0.0, 1.2]).value),
            start_yaw=p("start_yaw", 0.0).value,
            accel_noise=p("accel_noise", 0.02).value,
            gyro_noise=p("gyro_noise", 0.002).value,
        )
        self.camera_hz = p("camera_hz", 10.0).value
        self.imu_hz = p("imu_hz", 200.0).value
        self.realtime_factor = p("realtime_factor", 1.0).value   # <= 0: run as fast as possible
        cmd_topic = p("cmd_vel_topic", "/model/mapping_camera_drone/cmd_vel").value
        self.cmd_timeout = p("cmd_timeout_s", 0.0).value          # 0 = hold last command (like Gazebo)
        self.use_viewer = p("viewer", False).value                # 3D window (macOS: run under mjpython)
        self.publish_gt_depth = p("publish_gt_depth", True).value # true depth, for evaluation

        self.sim = DroneSim(cfg)
        k = self.sim.intrinsics
        self.get_logger().info(
            f"MuJoCo drone: {k['width']}x{k['height']} fx={k['fx']:.1f} baseline={cfg.baseline_m} m, "
            f"camera {self.camera_hz} Hz, IMU {self.imu_hz} Hz, mass {self.sim.mass:.2f} kg, "
            f"house: {cfg.house_xml}, start {list(cfg.start_pos)}")

        qos = qos_profile_sensor_data
        self.clock_pub = self.create_publisher(Clock, "/clock", 10)
        self.img_pub = {s: self.create_publisher(Image, f"/drone/camera/stereo_{s}/image_raw", qos)
                        for s in ("left", "right")}
        self.info_pub = {s: self.create_publisher(CameraInfo, f"/drone/camera/stereo_{s}/camera_info", qos)
                         for s in ("left", "right")}
        self.imu_pub = self.create_publisher(Imu, "/drone/imu", qos)
        self.depth_pub = self.create_publisher(Image, "/drone/camera/stereo_left/depth_gt", qos)
        self.gt_pub = self.create_publisher(Pose, "/drone/gazebo/pose", qos)
        self.odom_pub = self.create_publisher(Odometry, "/drone/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, cmd_topic, self._on_cmd, 10)
        # Crashed? `ros2 topic pub --once /drone/reset std_msgs/msg/Empty` puts it back at the start.
        self.create_subscription(Empty, "/drone/reset", self._on_reset, 10)
        self.was_upright = True
        self.last_cmd_wall = 0.0

        self.info_msg = {}
        for side, tx in (("left", 0.0), ("right", -k["fx"] * cfg.baseline_m)):
            info = CameraInfo()
            info.header.frame_id = f"camera_stereo_{side}_optical_frame"
            info.width, info.height = k["width"], k["height"]
            info.distortion_model = "plumb_bob"
            info.d = [0.0] * 5
            info.k = [k["fx"], 0.0, k["cx"], 0.0, k["fy"], k["cy"], 0.0, 0.0, 1.0]
            info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
            info.p = [k["fx"], 0.0, k["cx"], tx, 0.0, k["fy"], k["cy"], 0.0, 0.0, 0.0, 1.0, 0.0]
            self.info_msg[side] = info

    def _on_cmd(self, m: Twist):
        self.sim.set_velocity_command(m.linear.x, m.linear.y, m.linear.z, m.angular.z)
        self.last_cmd_wall = time.monotonic()

    def _on_reset(self, _msg):
        self.sim.reset(keep_time=True)
        self.get_logger().info("Drone reset to the start pose (sim time keeps running).")

    def _check_crash(self):
        _, q, _, _ = self.sim.pose()
        # Body z axis . world z  = 1 - 2(qx^2 + qy^2)
        upright = 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2) > 0.5
        if self.was_upright and not upright:
            self.get_logger().warn(
                "Drone tipped over (crash?). Reset: ros2 topic pub --once /drone/reset std_msgs/msg/Empty")
        self.was_upright = upright

    # ------------------------------------------------------------------ publishing
    def _publish_state(self):
        t = self.sim.time
        stamp = _stamp(t)
        self.clock_pub.publish(Clock(clock=stamp))

        acc, gyro = self.sim.imu()
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "base_link"
        imu.orientation_covariance[0] = -1.0  # orientation not provided
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, acc)
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, gyro)
        self.imu_pub.publish(imu)

        pos, q, v, w = self.sim.pose()
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = map(float, pos)
        pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z = map(float, q)
        self.gt_pub.publish(pose)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose = pose
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = map(float, v)
        odom.twist.twist.angular.x, odom.twist.twist.angular.y, odom.twist.twist.angular.z = map(float, w)
        self.odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header = odom.header
        tf.child_frame_id = "base_link"
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = map(float, pos)
        tf.transform.rotation = pose.orientation
        self.tf.sendTransform(tf)

    def _publish_images(self):
        stamp = _stamp(self.sim.time)
        left, right = self.sim.render_stereo()
        for side, img in (("left", left), ("right", right)):
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = f"camera_stereo_{side}_optical_frame"
            msg.height, msg.width = img.shape[:2]
            msg.encoding = "rgb8"
            msg.step = msg.width * 3
            msg.data = np.ascontiguousarray(img).tobytes()
            self.img_pub[side].publish(msg)
            self.info_msg[side].header.stamp = stamp
            self.info_pub[side].publish(self.info_msg[side])

        if self.publish_gt_depth:  # same instant and camera as the left image: pixel-for-pixel comparable
            depth = self.sim.render_depth("stereo_left")
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = "camera_stereo_left_optical_frame"
            msg.height, msg.width = depth.shape
            msg.encoding = "32FC1"                    # one float32 per pixel, metres
            msg.step = msg.width * 4
            msg.data = np.ascontiguousarray(depth, dtype=np.float32).tobytes()
            self.depth_pub.publish(msg)

    # ------------------------------------------------------------------ viewer
    def _open_viewer(self):
        if not self.use_viewer:
            return None
        try:
            import mujoco.viewer
            v = mujoco.viewer.launch_passive(self.sim.model, self.sim.data,
                                             show_left_ui=False, show_right_ui=False)
            # Start behind the drone, following it.
            v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            v.cam.trackbodyid = self.sim.body_id
            v.cam.distance, v.cam.elevation, v.cam.azimuth = 2.0, -20.0, 180.0
            self.get_logger().info("MuJoCo viewer open (mouse: rotate/zoom; double-click a body to select).")
            return v
        except Exception as e:  # macOS without mjpython ends up here
            self.get_logger().error(f"Viewer failed ({e}). On macOS start with viewer:=true via the launch file "
                                    "(it uses mjpython), or run without the viewer.")
            return None

    # ------------------------------------------------------------------ main loop
    def run(self):
        viewer = self._open_viewer()
        last_view = 0.0
        dt_phys = self.sim.model.opt.timestep
        steps_per_imu = max(1, int(round(1.0 / (self.imu_hz * dt_phys))))
        cam_period = 1.0 / self.camera_hz
        next_cam = self.sim.time
        wall0, sim0 = time.monotonic(), self.sim.time
        last_report = wall0
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.0)
            if self.cmd_timeout > 0 and time.monotonic() - self.last_cmd_wall > self.cmd_timeout:
                self.sim.set_velocity_command(0, 0, 0, 0)

            self.sim.step(steps_per_imu)
            self._publish_state()
            self._check_crash()
            if self.sim.time + 1e-9 >= next_cam:
                self._publish_images()
                next_cam += cam_period

            if viewer is not None:
                if not viewer.is_running():      # window closed -> stop the node
                    break
                if time.monotonic() - last_view > 1 / 30:
                    with viewer.lock():
                        viewer.sync()
                    last_view = time.monotonic()

            if self.realtime_factor > 0:
                target = wall0 + (self.sim.time - sim0) / self.realtime_factor
                sleep = target - time.monotonic()
                if sleep > 0:
                    time.sleep(sleep)
                elif sleep < -1.0:       # far behind (slow rendering): stop trying to catch up
                    wall0, sim0 = time.monotonic(), self.sim.time

            now = time.monotonic()
            if now - last_report > 10.0:
                rtf = (self.sim.time - sim0) / max(1e-6, now - wall0)
                self.get_logger().info(f"sim t={self.sim.time:.1f}s real-time factor {rtf:.2f}")
                last_report = now


def main():
    # mjpython runs this script off the main thread; Python only allows signal handlers there.
    if threading.current_thread() is threading.main_thread():
        rclpy.init()
    else:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = MujocoDroneNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.sim.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
