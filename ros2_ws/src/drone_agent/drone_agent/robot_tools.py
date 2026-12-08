"""ROS side of the tools: blocking Python calls on top of the skill actions/services.

A background thread spins a MultiThreadedExecutor (callbacks, action feedback, images), while the
agent's thread calls these methods and waits for the results.
"""

import math
import threading
import time

import numpy as np
import rclpy
from drone_interfaces.action import GoTo, LookAround
from drone_interfaces.srv import GetFrontiers, GetState
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import SetBool, Trigger


def _wait(future, timeout):
    t0 = time.monotonic()
    while not future.done():
        if time.monotonic() - t0 > timeout:
            return False
        time.sleep(0.02)
    return True


class RobotTools:
    def __init__(self, image_topic="/drone/camera/stereo_left/image_raw",
                 depth_topic="/fusion/depth_fused", info_topic="/drone/camera/stereo_left/camera_info"):
        if not rclpy.ok():
            # No rclpy SIGINT handler: Ctrl+C must only interrupt the current request (cli.py
            # catches KeyboardInterrupt and calls stop()), not shut down the ROS context.
            from rclpy.signals import SignalHandlerOptions
            rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = Node("drone_agent")
        n = self.node
        self.goto_ac = ActionClient(n, GoTo, "/skills/goto")
        self.look_ac = ActionClient(n, LookAround, "/skills/look_around")
        self.state_cl = n.create_client(GetState, "/skills/get_state")
        self.frontier_cl = n.create_client(GetFrontiers, "/explore/frontiers")
        self.stop_cl = n.create_client(Trigger, "/skills/stop")
        self.estop_cl = n.create_client(SetBool, "/safety/estop")
        self._img = None
        self._img_lock = threading.Lock()
        n.create_subscription(Image, image_topic, self._on_image, qos_profile_sensor_data)
        self._depth, self._K = None, None
        self._t_img = self._t_depth = 0.0
        n.create_subscription(Image, depth_topic, self._on_depth, 1)
        n.create_subscription(CameraInfo, info_topic, self._on_info, qos_profile_sensor_data)
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(n)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def shutdown(self):
        self.executor.shutdown()
        self.node.destroy_node()

    # ------------------------------------------------------------------ images
    def _on_image(self, m):
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3]
        if m.encoding == "bgr8":
            img = img[..., ::-1]
        with self._img_lock:
            self._img = img.copy()
            self._t_img = time.monotonic()

    def _on_depth(self, m):
        if m.encoding != "32FC1":
            return
        d = np.frombuffer(m.data, np.float32).reshape(m.height, m.step // 4)[:, :m.width]
        with self._img_lock:
            self._depth = d.copy()
            self._t_depth = time.monotonic()

    def _on_info(self, m):
        if m.k[0] > 0:
            self._K = (m.k[0], m.k[4], m.k[2], m.k[5])

    def snapshot(self, timeout=4.0):
        """(image, depth, K) all received after this call (the drone must be holding still), so
        image, depth and pose belong together. depth / K may be None if not published."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._img_lock:
                if self._t_img > t0 and self._t_depth > t0:
                    return self._img.copy(), self._depth.copy(), self._K
            time.sleep(0.05)
        with self._img_lock:
            img = None if self._img is None else self._img.copy()
            fresh = self._t_depth > t0 - 1.0
            return img, (self._depth.copy() if fresh and self._depth is not None else None), self._K

    def latest_image(self):
        with self._img_lock:
            return None if self._img is None else self._img.copy()

    # ------------------------------------------------------------------ services
    def _call(self, client, request, timeout=3.0):
        if not client.wait_for_service(timeout_sec=2.0):
            return None
        fut = client.call_async(request)
        return fut.result() if _wait(fut, timeout) else None

    def state(self):
        """Raw state (for remember_place), or None."""
        return self._call(self.state_cl, GetState.Request())

    def get_state(self):
        r = self.state()
        return r.summary if r else "error: /skills/get_state not available (is skills_node running?)"

    def frontiers(self):
        """Unexplored edges of the map (xs, ys, sizes, distances, summary), best first, or None if
        the explore node is not running."""
        return self._call(self.frontier_cl, GetFrontiers.Request(), timeout=5.0)

    def explored_status(self):
        r = self.frontiers()
        if r is None:
            return "error: /explore/frontiers not available (is explore_node running?)"
        best = "".join(f"; edge {k + 1} at x={x:.1f} y={y:.1f} ({s:.1f} m wide, {d:.1f} m away)"
                       for k, (x, y, s, d) in enumerate(zip(r.xs[:3], r.ys[:3], r.sizes[:3], r.distances[:3])))
        return r.summary + best

    def stop(self):
        r = self._call(self.stop_cl, Trigger.Request())
        return r.message if r else "error: /skills/stop not available"

    def estop(self, on):
        req = SetBool.Request()
        req.data = bool(on)
        r = self._call(self.estop_cl, req)
        return r.message if r else "error: /safety/estop not available"

    # ------------------------------------------------------------------ actions
    def _run_action(self, client, goal, timeout, describe):
        if not client.wait_for_server(timeout_sec=2.0):
            return f"error: action server {client._action_name} not available"
        send = client.send_goal_async(goal)
        if not _wait(send, 5.0) or not send.result().accepted:
            return "error: goal not accepted"
        handle = send.result()
        res_future = handle.get_result_async()
        try:
            if not _wait(res_future, timeout):
                handle.cancel_goal_async()
                return f"error: no result after {timeout:.0f} s, canceled"
        except KeyboardInterrupt:              # Ctrl+C while flying: cancel, then re-raise
            handle.cancel_goal_async()
            raise
        return describe(res_future.result().result)

    def goto(self, x, y, z=None, yaw=None, timeout=180.0):
        g = GoTo.Goal()
        g.x, g.y = float(x), float(y)
        g.z = float(z) if z is not None else math.nan
        g.yaw = float(yaw) if yaw is not None else math.nan
        g.max_speed = 0.0
        return self._run_action(self.goto_ac, g, timeout,
                                lambda r: f"{r.message} (final distance {r.final_distance:.2f} m)")

    def look_around(self, timeout=60.0):
        return self._run_action(self.look_ac, LookAround.Goal(), timeout, lambda r: r.message)
