// Safety node: the ONLY node that talks to the drone's velocity input.
//
//   sub  /cmd_vel_raw          geometry_msgs/Twist   from skills, teleop, ... (heading frame)
//   sub  /drone/odom           nav_msgs/Odometry     pose for the geofence and the obstacle memory
//   sub  depth_topic           sensor_msgs/Image     32FC1 stereo depth (fast, has holes)
//   sub  fallback_depth_topic  sensor_msgs/Image     32FC1 fused depth (slow, dense: fills the holes)
//   sub  camera_info_topic     sensor_msgs/CameraInfo  intrinsics for the 3D corridor check
//   pub  /safety/front_clearance std_msgs/Float32    free distance ahead (-1 = unknown), for the skills
//   pub  output_topic          geometry_msgs/Twist   to the sim (/model/mapping_camera_drone/cmd_vel)
//   pub  /safety/estop_state   std_msgs/Bool         latched
//   srv  /safety/estop         std_srvs/SetBool      true = stop and stay stopped, false = release
//
// Obstacle ahead, per depth image: corridorClearance() = nearest thing inside the box the drone body
// sweeps when flying straight ahead (not a fixed image window).
// Every tick (rate_hz), the clearance used is the MIN of:
//   - each fresh depth source, dead-reckoned with odom to "now" (covers the pipeline delay)
//   - the obstacle memory: the last close obstacle, dead-reckoned. Stereo is blind closer than
//     ~0.5 m, so a wall seen at 0.8 m must not vanish when the drone gets closer. The memory is
//     dropped when the drone turns away, backs off, or several fresh readings agree it is gone.
// Forward speed is then limited so the drone can still brake before stop_dist (filterCommand).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "drone_safety/safety_filter.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_srvs/srv/set_bool.hpp"

namespace drone_safety
{

class SafetyNode : public rclcpp::Node
{
public:
  SafetyNode()
  : Node("safety_node")
  {
    lim_.max_speed_xy = declare_parameter("max_speed_xy", lim_.max_speed_xy);
    lim_.max_vz = declare_parameter("max_vz", lim_.max_vz);
    lim_.max_yaw_rate = declare_parameter("max_yaw_rate", lim_.max_yaw_rate);
    lim_.margin = declare_parameter("fence_margin", lim_.margin);
    lim_.x_min = declare_parameter("fence_x_min", lim_.x_min);
    lim_.x_max = declare_parameter("fence_x_max", lim_.x_max);
    lim_.y_min = declare_parameter("fence_y_min", lim_.y_min);
    lim_.y_max = declare_parameter("fence_y_max", lim_.y_max);
    lim_.z_min = declare_parameter("fence_z_min", lim_.z_min);
    lim_.z_max = declare_parameter("fence_z_max", lim_.z_max);
    lim_.stop_dist = declare_parameter("stop_dist", lim_.stop_dist);
    lim_.reaction_s = declare_parameter("reaction_s", lim_.reaction_s);
    lim_.brake_decel = declare_parameter("brake_decel", lim_.brake_decel);
    lim_.slow_speed = declare_parameter("slow_speed", lim_.slow_speed);
    lim_.max_side_speed = declare_parameter("max_side_speed", lim_.max_side_speed);

    corridor_.half_width = declare_parameter("corridor_half_width", corridor_.half_width);
    corridor_.up = declare_parameter("corridor_up", corridor_.up);
    corridor_.down = declare_parameter("corridor_down", corridor_.down);
    corridor_.max_range = declare_parameter("corridor_max_range", corridor_.max_range);
    corridor_.min_points = static_cast<int>(declare_parameter("corridor_min_points",
      static_cast<int64_t>(corridor_.min_points)));
    corridor_.stride = static_cast<int>(declare_parameter("corridor_stride",
      static_cast<int64_t>(corridor_.stride)));
    corridor_.min_valid_frac = declare_parameter("corridor_min_valid_frac", corridor_.min_valid_frac);
    // Stereo only: SGBM depths at the end of its disparity range are mostly wrong matches.
    stereo_corridor_ = corridor_;
    stereo_corridor_.min_depth = declare_parameter("stereo_min_depth", 0.62);

    memory_trigger_ = declare_parameter("memory_trigger_dist", 1.5);   // remember obstacles closer than this
    memory_clear_n_ = static_cast<int>(declare_parameter("memory_clear_readings", int64_t{5}));
    max_yaw_change_ = declare_parameter("memory_max_yaw_change", 0.45);   // rad: turned away -> forget
    use_fused_min_ = declare_parameter("use_fused_min", true);   // min(stereo, fused), not stereo-first

    depth_max_age_s_ = declare_parameter("depth_max_age_s", 0.5);
    const auto depth_topic = declare_parameter("depth_topic", std::string("/fusion/depth_stereo"));
    const auto fallback_topic = declare_parameter("fallback_depth_topic", std::string("/fusion/depth_fused"));
    const auto info_topic = declare_parameter("camera_info_topic",
      std::string("/drone/camera/stereo_left/camera_info"));
    fallback_max_age_s_ = declare_parameter("fallback_max_age_s", 1.5);
    unknown_stop_s_ = declare_parameter("unknown_stop_s", 2.0);   // unknown this long -> no forward motion
    timeout_s_ = declare_parameter("cmd_timeout_s", 1.0);
    const auto in_topic = declare_parameter("input_topic", std::string("/cmd_vel_raw"));
    const auto out_topic = declare_parameter("output_topic", std::string("/model/mapping_camera_drone/cmd_vel"));
    const double rate = declare_parameter("rate_hz", 20.0);

    out_pub_ = create_publisher<geometry_msgs::msg::Twist>(out_topic, 10);
    estop_pub_ = create_publisher<std_msgs::msg::Bool>("/safety/estop_state",
        rclcpp::QoS(1).reliable().transient_local());
    in_sub_ = create_subscription<geometry_msgs::msg::Twist>(in_topic, 10,
        [this](geometry_msgs::msg::Twist::ConstSharedPtr m) {
          last_in_ = {m->linear.x, m->linear.y, m->linear.z, m->angular.z};
          t_in_ = now();
          have_in_ = true;
        });
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>("/drone/odom", 10,
        [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
          const auto & q = m->pose.pose.orientation;
          state_.x = m->pose.pose.position.x;
          state_.y = m->pose.pose.position.y;
          state_.z = m->pose.pose.position.z;
          state_.yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
          have_pose_ = true;
        });
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(info_topic, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr m) {
          if (m->k[0] > 0.0) {
            info_ = *m;
          }
        });
    clear_pub_ = create_publisher<std_msgs::msg::Float32>("/safety/front_clearance", 10);
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(depth_topic, 10,
        [this](sensor_msgs::msg::Image::ConstSharedPtr m) {onDepth(*m, primary_, stereo_corridor_);});
    fallback_sub_ = create_subscription<sensor_msgs::msg::Image>(fallback_topic, 10,
        [this](sensor_msgs::msg::Image::ConstSharedPtr m) {onDepth(*m, fallback_, corridor_);});
    estop_srv_ = create_service<std_srvs::srv::SetBool>("/safety/estop",
        [this](const std::shared_ptr<std_srvs::srv::SetBool::Request> req,
        std::shared_ptr<std_srvs::srv::SetBool::Response> res) {
          estop_ = req->data;
          publishEstop();
          res->success = true;
          res->message = estop_ ? "e-stop ON: drone holds position" : "e-stop released";
          RCLCPP_WARN(get_logger(), "%s", res->message.c_str());
        });
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate), [this]() {tick();});
    publishEstop();
    t_known_ = now();
    RCLCPP_INFO(get_logger(), "safety: %s -> %s, max %.1f m/s, fence x[%.1f,%.1f] y[%.1f,%.1f] z[%.1f,%.1f], "
      "corridor +-%.2f m, stop %.2f m", in_topic.c_str(), out_topic.c_str(), lim_.max_speed_xy, lim_.x_min,
      lim_.x_max, lim_.y_min, lim_.y_max, lim_.z_min, lim_.z_max, corridor_.half_width, lim_.stop_dist);
  }

private:
  struct DepthSource
  {
    Measurement m;              // clearance (-1 = unknown) + pose when it arrived
    rclcpp::Time stamp;
    bool have = false;
  };

  void onDepth(const sensor_msgs::msg::Image & img, DepthSource & src, const Corridor & corridor)
  {
    if (img.encoding != "32FC1") {
      RCLCPP_WARN_ONCE(get_logger(), "depth image has encoding %s, expected 32FC1", img.encoding.c_str());
      return;
    }
    buf_.resize(static_cast<size_t>(img.width) * img.height);
    for (uint32_t r = 0; r < img.height; ++r) {                 // copy row by row: respects step
      std::memcpy(&buf_[static_cast<size_t>(r) * img.width], &img.data[static_cast<size_t>(r) * img.step],
        img.width * sizeof(float));
    }
    double c;
    if (info_ && info_->width > 0) {
      // camera_info is for the full image; the depth image may be scaled
      const double sx = static_cast<double>(img.width) / info_->width;
      const double sy = static_cast<double>(img.height) / info_->height;
      const Intrinsics K{info_->k[0] * sx, info_->k[4] * sy, info_->k[2] * sx, info_->k[5] * sy};
      c = corridorClearance(buf_.data(), static_cast<int>(img.width), static_cast<int>(img.height), K,
        corridor);
    } else {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "no camera_info yet: using the fixed centre window for obstacles");
      c = frontClearance(buf_.data(), static_cast<int>(img.width), static_cast<int>(img.height));
    }
    src.m = {c, state_.x, state_.y, state_.yaw};
    src.stamp = now();
    src.have = true;
    updateMemory(src.m);
  }

  // Remember the latest close obstacle. Forget it only when several fresh, valid readings in a row
  // say the way is clearly freer than the memory thinks (a noise spike, or the obstacle moved).
  void updateMemory(const Measurement & m)
  {
    if (m.clearance >= 0.0 && m.clearance < memory_trigger_) {
      memory_ = m;
      clear_count_ = 0;
      return;
    }
    if (!memory_ || m.clearance < 0.0) {
      return;                                     // unknown says nothing: keep the memory
    }
    const double remembered = deadReckonedClearance(*memory_, state_.x, state_.y, state_.yaw,
      max_yaw_change_);
    if (remembered < 0.0 || remembered >= memory_trigger_) {
      memory_.reset();                            // turned away / backed off
    } else if (m.clearance > remembered + 0.5 && ++clear_count_ >= memory_clear_n_) {
      memory_.reset();
    }
  }

  double currentClearance()
  {
    const rclcpp::Time t = now();
    double c = -1.0;
    auto take = [&](double v) {
        if (v >= 0.0) {
          c = (c < 0.0) ? v : std::min(c, v);
        }
      };
    auto fresh = [&](const DepthSource & s, double max_age) {
        return s.have && (t - s.stamp).seconds() < max_age && s.m.clearance >= 0.0;
      };
    const bool p_ok = fresh(primary_, depth_max_age_s_);
    const bool f_ok = fresh(fallback_, fallback_max_age_s_);
    if (p_ok) {
      take(deadReckonedClearance(primary_.m, state_.x, state_.y, state_.yaw, max_yaw_change_));
    }
    if (f_ok && (use_fused_min_ || !p_ok)) {
      take(deadReckonedClearance(fallback_.m, state_.x, state_.y, state_.yaw, max_yaw_change_));
    }
    if (memory_) {
      const double mem = deadReckonedClearance(*memory_, state_.x, state_.y, state_.yaw, max_yaw_change_);
      if (mem < 0.0 || mem >= memory_trigger_) {
        memory_.reset();
      } else {
        take(mem);
      }
    }

    if (c >= 0.0) {
      t_known_ = t;
    } else if ((t - t_known_).seconds() > unknown_stop_s_) {   // includes "never had depth"
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "no usable depth for %.1f s: forward motion blocked", unknown_stop_s_);
      c = 0.0;
    }
    std_msgs::msg::Float32 f;
    f.data = static_cast<float>(c);
    clear_pub_->publish(f);
    return c;
  }

  void tick()
  {
    const double clearance = currentClearance();                    // also publishes it, every tick
    Cmd cmd;                                                       // zero = hover
    const bool fresh = have_in_ && (timeout_s_ <= 0.0 || (now() - t_in_).seconds() < timeout_s_);
    if (!estop_ && have_pose_ && fresh) {
      std::string why;
      state_.front_clearance = clearance;
      cmd = filterCommand(last_in_, state_, lim_, why);
      if (!why.empty()) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "limited: %s (clearance %.2f m)",
          why.c_str(), clearance);
      }
    }
    geometry_msgs::msg::Twist t;
    t.linear.x = cmd.forward;
    t.linear.y = cmd.left;
    t.linear.z = cmd.up;
    t.angular.z = cmd.yaw_rate;
    out_pub_->publish(t);
  }

  void publishEstop()
  {
    std_msgs::msg::Bool b;
    b.data = estop_;
    estop_pub_->publish(b);
  }

  Limits lim_;
  Corridor corridor_, stereo_corridor_;
  double timeout_s_, depth_max_age_s_, fallback_max_age_s_, unknown_stop_s_;
  double memory_trigger_, max_yaw_change_;
  int memory_clear_n_, clear_count_ = 0;
  bool use_fused_min_;
  DepthSource primary_, fallback_;
  std::optional<Measurement> memory_;
  std::optional<sensor_msgs::msg::CameraInfo> info_;
  std::vector<float> buf_;
  rclcpp::Time t_known_;
  rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr clear_pub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_, fallback_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  Cmd last_in_;
  State state_;
  rclcpp::Time t_in_;
  bool have_in_ = false, have_pose_ = false, estop_ = false;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr out_pub_;
  rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr estop_pub_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr in_sub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr estop_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace drone_safety

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<drone_safety::SafetyNode>());
  rclcpp::shutdown();
  return 0;
}
