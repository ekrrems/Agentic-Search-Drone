"""Depth fusion node: plumbing around YOUR four functions in depth_steps.py.

Subscribes (MuJoCo sim, domain 43)
  /drone/camera/stereo_left/image_raw, /drone/camera/stereo_right/image_raw   rgb8, synced
  /drone/camera/stereo_left/camera_info, /drone/camera/stereo_right/camera_info
  /drone/camera/stereo_left/depth_gt                                           32FC1, true depth
Publishes
  /fusion/depth_stereo                                                         32FC1 (m), fast (stereo_rate_hz)
  /fusion/depth_mono, /fusion/depth_fused                                     32FC1 (m), rate_hz
  /fusion/cloud                                                                PointCloud2 (odom frame, rgb)
  TF base_link -> camera_stereo_left_optical_frame                             (static, camera mount)
Uses /drone/odom (sim ground truth, same stamps as the images) to put each cloud straight into
the odom frame, so RViz needs no TF lookup for it (lookups at the image stamp are what made the
camera-frame cloud flicker). Later: swap in the RigVis pose.
Logs per frame: runtime of each step + AbsRel / RMSE / delta1 / coverage vs ground truth.

Two worker threads, both working on the LATEST stereo pair (older pairs are dropped):
  - stereo thread, up to stereo_rate_hz (10): stereo depth only (~10 ms) -> /fusion/depth_stereo.
    Fast and from the cameras alone: this is what the safety node uses for obstacles.
  - fusion thread, rate_hz (1-2): stereo + Depth Anything + fusion + cloud + metrics (~175 ms).
Nothing upstream (simulator, RigVis) ever waits for this node.
"""

import threading
import time

import message_filters
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
from tf2_ros import StaticTransformBroadcaster

from . import depth_steps
from .metrics import depth_metrics


def _img_to_np(msg: Image) -> np.ndarray:
    if msg.encoding == "32FC1":
        return np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
    ch = 3 if msg.encoding in ("rgb8", "bgr8") else 1
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, ch) if ch == 3 else \
        np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
    return img[..., ::-1] if msg.encoding == "bgr8" else img


def _gray(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)


class DepthFusionNode(Node):
    def __init__(self):
        super().__init__("depth_fusion")
        p = self.declare_parameter
        cam = "/drone/camera/stereo"
        self.rate_hz = p("rate_hz", 1.0).value             # fused frames per second (network cost!)
        self.stereo_rate_hz = p("stereo_rate_hz", 10.0).value   # stereo-only depth for obstacle checks
        self.max_depth = p("max_depth", 8.0).value         # metres, for the cloud and the metrics
        self.cloud_stride = p("cloud_stride", 4).value     # use every Nth pixel for the point cloud
        mount = p("camera_mount_xyz", [0.11, 0.08, 0.04]).value  # left camera on base_link (MuJoCo X2)
        self.frame = "camera_stereo_left_optical_frame"
        self.cloud_frame = p("cloud_frame", "odom").value  # "odom" = pre-transformed; camera frame otherwise
        # camera (optical) -> base_link: fixed mount, same as the static TF below
        self.R_bc = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
        self.t_bc = np.array(mount, float)
        self.poses = {}                                    # stamp -> (R_ob, t_ob), last ~4 s
        self.create_subscription(Odometry, "/drone/odom", self._on_odom, qos_profile_sensor_data)

        self.info = {}
        for side in ("left", "right"):
            self.create_subscription(CameraInfo, f"{cam}_{side}/camera_info",
                                     lambda m, s=side: self.info.__setitem__(s, m), qos_profile_sensor_data)
        self.gt = {}                                       # stamp -> ground-truth depth (last few)
        self.create_subscription(Image, f"{cam}_left/depth_gt", self._on_gt, qos_profile_sensor_data)

        left = message_filters.Subscriber(self, Image, f"{cam}_left/image_raw", qos_profile=qos_profile_sensor_data)
        right = message_filters.Subscriber(self, Image, f"{cam}_right/image_raw", qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([left, right], queue_size=5, slop=0.02)
        self.sync.registerCallback(self._on_stereo)

        self.pub = {n: self.create_publisher(Image, f"/fusion/depth_{n}", 1) for n in ("stereo", "mono", "fused")}
        self.cloud_pub = self.create_publisher(PointCloud2, "/fusion/cloud", 1)
        self._publish_camera_mount(mount)

        self.lock = threading.Lock()
        self.stereo_lock = threading.Lock()                # one SGBM matcher object: one user at a time
        self.latest = None                                 # newest stereo pair, overwritten by callbacks
        self.last_t = 0.0
        threading.Thread(target=self._loop, daemon=True).start()
        threading.Thread(target=self._stereo_loop, daemon=True).start()
        self.get_logger().info(f"depth fusion up: stereo {self.stereo_rate_hz} Hz, fused {self.rate_hz} Hz")

    # ------------------------------------------------------------------ inputs
    def _on_gt(self, m: Image):
        self.gt[(m.header.stamp.sec, m.header.stamp.nanosec)] = _img_to_np(m).copy()
        while len(self.gt) > 20:
            self.gt.pop(next(iter(self.gt)))

    def _on_odom(self, m: Odometry):
        q, t = m.pose.pose.orientation, m.pose.pose.position
        x, y, z, w = q.x, q.y, q.z, q.w
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        with self.lock:
            self.poses[(m.header.stamp.sec, m.header.stamp.nanosec)] = (R, np.array([t.x, t.y, t.z]))
            while len(self.poses) > 1000:
                self.poses.pop(next(iter(self.poses)))

    def _pose_at(self, stamp):
        """Body pose at the image time: exact stamp (the sim publishes both at the same step), else nearest <= 20 ms."""
        key = (stamp.sec, stamp.nanosec)
        with self.lock:
            if key in self.poses:
                return self.poses[key]
            if not self.poses:
                return None
            t = stamp.sec + 1e-9 * stamp.nanosec
            k = min(self.poses, key=lambda k: abs(k[0] + 1e-9 * k[1] - t))
            return self.poses[k] if abs(k[0] + 1e-9 * k[1] - t) < 0.02 else None

    def _on_stereo(self, left: Image, right: Image):
        with self.lock:
            self.latest = (left, right)                    # keep only the newest; older ones are dropped

    def _stereo_depth(self, left_gray, right_gray, fx, baseline):
        with self.stereo_lock:
            return depth_steps.stereo_depth(left_gray, right_gray, fx, baseline)

    def _stereo_loop(self):
        """Fast path: stereo depth for every new pair (up to stereo_rate_hz), published right away."""
        last_stamp, last_t = None, 0.0
        while rclpy.ok():
            time.sleep(0.005)
            if time.monotonic() - last_t < 1.0 / self.stereo_rate_hz or "left" not in self.info:
                continue
            with self.lock:
                pair = self.latest
            if pair is None or pair[0].header.stamp == last_stamp:
                continue
            last_stamp, last_t = pair[0].header.stamp, time.monotonic()
            try:
                left_msg, right_msg = pair
                info_l, info_r = self.info["left"], self.info.get("right")
                baseline = -info_r.p[3] / info_r.p[0] if info_r is not None and info_r.p[0] else 0.16
                d = self._stereo_depth(_gray(_img_to_np(left_msg)), _gray(_img_to_np(right_msg)),
                                       info_l.k[0], baseline)
                if d is not None:
                    self.pub["stereo"].publish(self._depth_msg(np.asarray(d, np.float32), left_msg.header))
            except Exception as e:
                self.get_logger().error(f"stereo failed: {type(e).__name__}: {e}", throttle_duration_sec=5.0)

    def _publish_camera_mount(self, xyz):
        t = TransformStamped()
        t.header.frame_id = "base_link"
        t.child_frame_id = self.frame
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = map(float, xyz)
        # optical frame (x right, y down, z forward) relative to base_link (x fwd, y left, z up)
        t.transform.rotation.x, t.transform.rotation.y = -0.5, 0.5
        t.transform.rotation.z, t.transform.rotation.w = -0.5, 0.5
        self.tf_static = StaticTransformBroadcaster(self)
        self.tf_static.sendTransform(t)

    # ------------------------------------------------------------------ worker
    def _loop(self):
        while rclpy.ok():
            time.sleep(0.01)
            if time.monotonic() - self.last_t < 1.0 / self.rate_hz or "left" not in self.info:
                continue
            with self.lock:
                pair = self.latest                         # not consumed: the stereo thread uses it too
            if pair is None or pair[0].header.stamp == getattr(self, "_fused_stamp", None):
                continue
            self._fused_stamp = pair[0].header.stamp
            self.last_t = time.monotonic()
            try:
                self._process(*pair)
            except Exception as e:  # a bug in a step must not kill the node: log and keep going
                self.get_logger().error(f"processing failed: {type(e).__name__}: {e}")

    def _process(self, left_msg: Image, right_msg: Image):
        info_l, info_r = self.info["left"], self.info.get("right")
        fx, fy, cx, cy = info_l.k[0], info_l.k[4], info_l.k[2], info_l.k[5]
        baseline = -info_r.p[3] / info_r.p[0] if info_r is not None and info_r.p[0] else 0.16
        left_rgb, right_rgb = _img_to_np(left_msg), _img_to_np(right_msg)
        left_gray, right_gray = _gray(left_rgb), _gray(right_rgb)

        out, times, todo = {}, {}, []

        def run(name, fn, *args):
            if any(a is None for a in args):
                return None
            t0 = time.perf_counter()
            r = fn(*args)
            if r is None:
                todo.append(name)                          # not written yet
                return None
            times[name] = (time.perf_counter() - t0) * 1000
            return np.asarray(r, np.float32)

        out["stereo"] = run("stereo", self._stereo_depth, left_gray, right_gray, fx, baseline)
        rel = run("mono_net", depth_steps.mono_relative_depth, left_rgb)
        out["mono"] = run("align", depth_steps.align_scale, rel, out["stereo"])
        out["fused"] = run("fuse", depth_steps.fuse, out["stereo"], out["mono"])

        for name, d in out.items():
            if d is not None and name != "stereo":         # stereo is published by the fast thread
                self.pub[name].publish(self._depth_msg(d, left_msg.header))

        best = next((out[n] for n in ("fused", "mono", "stereo") if out[n] is not None), None)
        if best is not None:
            cloud = self._cloud(best, left_rgb, fx, fy, cx, cy, left_msg.header)
            if cloud is not None:
                self.cloud_pub.publish(cloud)

        gt = self.gt.get((left_msg.header.stamp.sec, left_msg.header.stamp.nanosec))
        parts = [f"{k} {v:.0f} ms" for k, v in times.items()]
        if gt is not None:
            for name, d in out.items():
                if d is not None:
                    m = depth_metrics(d, gt, self.max_depth)
                    parts.append(f"{name}: AbsRel {m['absrel']:.3f} RMSE {m['rmse']:.2f} m "
                                 f"d1 {m['delta1']:.2f} cov {100 * m['coverage']:.0f}%")
        if todo:
            parts.append("TODO in depth_steps.py: " + ", ".join(todo))
        self.get_logger().info(" | ".join(parts))

    # ------------------------------------------------------------------ outputs
    def _depth_msg(self, d: np.ndarray, header) -> Image:
        m = Image()
        m.header = header
        m.header.frame_id = self.frame
        m.height, m.width = d.shape
        m.encoding = "32FC1"
        m.step = m.width * 4
        m.data = np.ascontiguousarray(d, np.float32).tobytes()
        return m

    def _cloud(self, d, rgb, fx, fy, cx, cy, header) -> PointCloud2:
        """Back-project: X = (u - cx) Z / fx, Y = (v - cy) Z / fy, in the optical frame."""
        s = self.cloud_stride
        v, u = np.mgrid[0:d.shape[0]:s, 0:d.shape[1]:s]
        z = d[::s, ::s]
        ok = (z > 0) & (z < self.max_depth)
        z, u, v = z[ok], u[ok], v[ok]
        pts = np.column_stack([(u - cx) * z / fx, (v - cy) * z / fy, z])
        frame = self.frame
        if self.cloud_frame != self.frame:
            pose = self._pose_at(header.stamp)
            if pose is None:
                self.get_logger().warn("no /drone/odom pose at the image time: cloud skipped",
                                       throttle_duration_sec=5.0)
                return None
            R_ob, t_ob = pose
            pts = (pts @ self.R_bc.T + self.t_bc) @ R_ob.T + t_ob   # camera -> base_link -> odom
            frame = self.cloud_frame
        pts = pts.astype(np.float32)
        col = rgb[::s, ::s][ok].astype(np.uint32)
        packed = ((col[:, 0] << 16) | (col[:, 1] << 8) | col[:, 2]).view(np.float32)
        data = np.column_stack([pts, packed]).astype(np.float32)
        msg = PointCloud2()
        msg.header.stamp = header.stamp
        msg.header.frame_id = frame
        msg.height, msg.width = 1, len(data)
        msg.fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                      for i, n in enumerate(("x", "y", "z", "rgb"))]
        msg.is_bigendian, msg.point_step, msg.row_step = False, 16, 16 * len(data)
        msg.is_dense = True
        msg.data = data.tobytes()
        return msg


def main():
    rclpy.init()
    node = DepthFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
