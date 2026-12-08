// Skill server: the high-level actions an agent (or you) can call.
//
//   action   /skills/goto          drone_interfaces/action/GoTo         fly to (x, y, z[, yaw])
//   action   /skills/look_around   drone_interfaces/action/LookAround   turn 360 deg on the spot
//   service  /skills/get_state     drone_interfaces/srv/GetState        pose + activity + e-stop
//   service  /skills/stop          std_srvs/srv/Trigger                 abort whatever runs, hover
//   sub      /drone/odom           nav_msgs/Odometry                    pose (sim ground truth for now)
//   sub      /safety/estop_state   std_msgs/Bool                        for get_state only
//   sub      /safety/front_clearance std_msgs/Float32                   obstacle ahead -> replan / abort goto
//   client   /explore/plan         drone_interfaces/srv/PlanPath        A* path through doors (drone_explore)
//   pub      /cmd_vel_raw          geometry_msgs/Twist (heading frame)  -> safety node -> sim
//
// goto: if the planner (/explore/plan) is available, the drone follows the planned path with a
// lookahead point (smooth corners, no stop at each waypoint) and re-plans every few seconds as the map
// grows; without it, it flies a straight line as before.
// One task at a time: a new goal aborts the running one ("preempted").
// Goals are always ACCEPTED and then aborted with a readable message if invalid, so the caller
// (the agent) learns WHY, instead of a bare "rejected".
// Everything runs in one thread (single-threaded executor): the 20 Hz control timer and the
// action/service callbacks never run at the same time, so no mutex is needed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "drone_interfaces/action/go_to.hpp"
#include "drone_interfaces/action/look_around.hpp"
#include "drone_interfaces/srv/get_state.hpp"
#include "drone_interfaces/srv/plan_path.hpp"
#include "drone_skills/controller.hpp"
#include "geometry_msgs/msg/twist.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_srvs/srv/trigger.hpp"

namespace drone_skills
{

using GoTo = drone_interfaces::action::GoTo;
using LookAround = drone_interfaces::action::LookAround;
using GoToHandle = rclcpp_action::ServerGoalHandle<GoTo>;
using LookHandle = rclcpp_action::ServerGoalHandle<LookAround>;
using PlanPath = drone_interfaces::srv::PlanPath;

class SkillsNode : public rclcpp::Node
{
public:
  SkillsNode()
  : Node("skills_node")
  {
    prm_.max_speed = declare_parameter("max_speed", 0.6);
    prm_.max_vz = declare_parameter("max_vz", 0.4);
    prm_.max_yaw_rate = declare_parameter("max_yaw_rate", 1.0);
    prm_.pos_tol = declare_parameter("pos_tolerance", 0.15);
    look_rate_ = declare_parameter("look_yaw_rate", 0.6);
    stuck_s_ = declare_parameter("stuck_timeout_s", 8.0);      // no 0.1 m progress for this long -> abort
    goto_timeout_s_ = declare_parameter("goto_timeout_s", 120.0);
    blocked_dist_ = declare_parameter("blocked_dist", 0.7);    // obstacle this close ahead ...
    blocked_s_ = declare_parameter("blocked_timeout_s", 1.5);  // ... for this long -> abort "blocked"
    use_planner_ = declare_parameter("use_planner", true);     // follow /explore/plan paths if available
    lookahead_ = declare_parameter("lookahead", 0.7);          // m ahead on the path to fly toward
    replan_s_ = declare_parameter("replan_period_s", 2.0);     // re-plan while flying (the map grows)
    plan_timeout_s_ = declare_parameter("plan_timeout_s", 3.0);  // no answer -> fly straight
    fence_ = {declare_parameter("fence_x_min", -10.0), declare_parameter("fence_x_max", 10.0),
      declare_parameter("fence_y_min", -6.5), declare_parameter("fence_y_max", 6.5),
      declare_parameter("fence_z_min", 0.4), declare_parameter("fence_z_max", 2.2)};

    cmd_pub_ = create_publisher<geometry_msgs::msg::Twist>("/cmd_vel_raw", 10);
    plan_client_ = create_client<PlanPath>("/explore/plan");
    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>("/drone/odom", 10,
        [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {onOdom(*m);});
    estop_sub_ = create_subscription<std_msgs::msg::Bool>("/safety/estop_state",
        rclcpp::QoS(1).reliable().transient_local(),
        [this](std_msgs::msg::Bool::ConstSharedPtr m) {estop_ = m->data;});

    clear_sub_ = create_subscription<std_msgs::msg::Float32>("/safety/front_clearance", 10,
        [this](std_msgs::msg::Float32::ConstSharedPtr m) {clearance_ = m->data;});

    goto_server_ = rclcpp_action::create_server<GoTo>(this, "/skills/goto",
        [](const rclcpp_action::GoalUUID &, std::shared_ptr<const GoTo::Goal>) {
          return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [](std::shared_ptr<GoToHandle>) {return rclcpp_action::CancelResponse::ACCEPT;},
        [this](std::shared_ptr<GoToHandle> gh) {startGoTo(gh);});

    look_server_ = rclcpp_action::create_server<LookAround>(this, "/skills/look_around",
        [](const rclcpp_action::GoalUUID &, std::shared_ptr<const LookAround::Goal>) {
          return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
        },
        [](std::shared_ptr<LookHandle>) {return rclcpp_action::CancelResponse::ACCEPT;},
        [this](std::shared_ptr<LookHandle> gh) {startLook(gh);});

    state_srv_ = create_service<drone_interfaces::srv::GetState>("/skills/get_state",
        [this](const std::shared_ptr<drone_interfaces::srv::GetState::Request>,
        std::shared_ptr<drone_interfaces::srv::GetState::Response> res) {fillState(*res);});
    stop_srv_ = create_service<std_srvs::srv::Trigger>("/skills/stop",
        [this](const std::shared_ptr<std_srvs::srv::Trigger::Request>,
        std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
          abortAll("stopped by request");
          res->success = true;
          res->message = "stopped, hovering";
        });

    timer_ = create_wall_timer(std::chrono::milliseconds(50), [this]() {step();});
    RCLCPP_INFO(get_logger(), "skills ready: /skills/goto, /skills/look_around, /skills/get_state, /skills/stop");
  }

private:
  struct Fence {double x_min, x_max, y_min, y_max, z_min, z_max;};

  // ------------------------------------------------------------------ inputs
  void onOdom(const nav_msgs::msg::Odometry & m)
  {
    const auto & q = m.pose.pose.orientation;
    pose_.x = m.pose.pose.position.x;
    pose_.y = m.pose.pose.position.y;
    pose_.z = m.pose.pose.position.z;
    pose_.yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
    have_pose_ = true;
  }

  // ------------------------------------------------------------------ starting tasks
  void startGoTo(std::shared_ptr<GoToHandle> gh)
  {
    abortAll("preempted by a new goal");
    const auto goal = gh->get_goal();
    auto fail = [&](const std::string & msg) {
        auto r = std::make_shared<GoTo::Result>();
        r->success = false;
        r->message = msg;
        gh->abort(r);
        RCLCPP_WARN(get_logger(), "goto: %s", msg.c_str());
      };
    if (!have_pose_) {
      return fail("no pose yet (is the simulator running?)");
    }
    if (estop_) {
      return fail("e-stop is active");
    }
    const double gz = std::isnan(goal->z) ? pose_.z : goal->z;
    if (goal->x < fence_.x_min || goal->x > fence_.x_max || goal->y < fence_.y_min ||
      goal->y > fence_.y_max || gz < fence_.z_min || gz > fence_.z_max)
    {
      std::ostringstream s;
      s << "rejected: goal outside the geofence x[" << fence_.x_min << "," << fence_.x_max << "] y["
        << fence_.y_min << "," << fence_.y_max << "] z[" << fence_.z_min << "," << fence_.z_max << "]";
      return fail(s.str());
    }
    go_ = gh;
    gx_ = goal->x;
    gy_ = goal->y;
    gz_ = gz;
    goal_yaw_ = std::isnan(goal->yaw) ? std::nullopt : std::optional<double>(goal->yaw);
    run_prm_ = prm_;
    if (goal->max_speed > 0.0) {
      run_prm_.max_speed = std::min(goal->max_speed, prm_.max_speed);
    }
    t_start_ = now();
    best_dist_ = 1e18;        // progress = remaining path length, set on the first step
    t_progress_ = t_start_;
    t_feedback_ = t_start_;   // all times from now(): mixing clock types would throw
    t_clear_ = t_start_;
    t_last_plan_ = t_start_;
    t_plan_req_ = t_start_;
    path_.clear();
    seg_ = 0;
    plan_error_.clear();
    block_replans_ = 0;
    planning_ = false;
    straight_ = !use_planner_;
    if (!straight_) {
      if (plan_client_->service_is_ready()) {
        requestPlan();
      } else {
        straight_ = true;
        RCLCPP_WARN(get_logger(), "goto: planner /explore/plan not available, flying a straight line");
      }
    }
    RCLCPP_INFO(get_logger(), "goto (%.2f, %.2f, %.2f), %.1f m away%s", gx_, gy_, gz_, distToGoal(),
      straight_ ? " (straight line)" : " (planning a path)");
  }

  void startLook(std::shared_ptr<LookHandle> gh)
  {
    abortAll("preempted by a new goal");
    if (!have_pose_ || estop_) {
      auto r = std::make_shared<LookAround::Result>();
      r->success = false;
      r->message = !have_pose_ ? "no pose yet" : "e-stop is active";
      gh->abort(r);
      return;
    }
    look_ = gh;
    const double rate = gh->get_goal()->yaw_rate;
    look_rate_now_ = rate > 0.0 ? std::min(rate, prm_.max_yaw_rate) : look_rate_;
    hold_ = pose_;
    last_yaw_ = pose_.yaw;
    turned_ = 0.0;
  }

  // Ask the planner for a path from the current position to the goal. The answer arrives in the
  // callback (same thread as the control loop); answers for an older goal are ignored (plan_seq_).
  void requestPlan()
  {
    auto req = std::make_shared<PlanPath::Request>();
    req->start_x = std::numeric_limits<double>::quiet_NaN();   // = current pose
    req->start_y = std::numeric_limits<double>::quiet_NaN();
    req->goal_x = gx_;
    req->goal_y = gy_;
    planning_ = true;
    t_plan_req_ = now();
    const auto seq = ++plan_seq_;
    plan_client_->async_send_request(req, [this, seq](rclcpp::Client<PlanPath>::SharedFuture f) {
        if (seq != plan_seq_ || !go_) {
          return;
        }
        planning_ = false;
        t_last_plan_ = now();
        const auto r = f.get();
        if (r->success && r->xs.size() >= 2) {
          path_.clear();
          for (std::size_t k = 0; k < r->xs.size(); ++k) {
            path_.push_back({r->xs[k], r->ys[k]});
          }
          seg_ = 0;
          const double moved = std::hypot(path_.back().x - gx_, path_.back().y - gy_);
          if (moved > 0.05) {                   // goal was inside an obstacle: the planner moved it
            RCLCPP_INFO(get_logger(), "goto: goal moved %.2f m out of an obstacle", moved);
            gx_ = path_.back().x;
            gy_ = path_.back().y;
          }
        } else if (path_.empty()) {
          plan_error_ = r->message;             // first plan failed: stepGoTo reports it
        }                                        // a failed re-plan keeps the old path
      });
  }

  // ------------------------------------------------------------------ the 20 Hz control loop
  void step()
  {
    if (!have_pose_) {
      return;
    }
    if (go_) {
      stepGoTo();
    } else if (look_) {
      stepLook();
    }
  }

  void stepGoTo()
  {
    auto result = std::make_shared<GoTo::Result>();
    const double d = distToGoal();
    result->final_distance = d;
    auto finish = [&](bool ok, const std::string & msg) {
        publish(Command{});                                   // hover
        result->success = ok;
        result->message = msg;
        if (go_->is_canceling()) {
          go_->canceled(result);
        } else if (ok) {
          go_->succeed(result);
        } else {
          go_->abort(result);
        }
        RCLCPP_INFO(get_logger(), "goto: %s (%.2f m left)", msg.c_str(), d);
        go_.reset();
      };

    if (go_->is_canceling()) {
      return finish(false, "canceled");
    }
    if (estop_) {
      return finish(false, "e-stop is active");
    }
    if (goalReached(pose_, gx_, gy_, gz_, goal_yaw_, run_prm_)) {
      return finish(true, "arrived");
    }
    const rclcpp::Time t = now();
    if (!plan_error_.empty()) {
      return finish(false, "no path: " + plan_error_);
    }
    if (!straight_ && path_.empty()) {                         // waiting for the first plan
      if ((t - t_plan_req_).seconds() > plan_timeout_s_) {
        straight_ = true;
        RCLCPP_WARN(get_logger(), "goto: no answer from the planner, flying a straight line");
      } else {
        publish(Command{});
        return;
      }
    }
    const bool plan_pending = planning_ && (t - t_plan_req_).seconds() < plan_timeout_s_;
    if (!straight_ && !plan_pending && (t - t_last_plan_).seconds() > replan_s_) {
      requestPlan();                                           // the map grows while flying
    }
    // Where to fly now: a point `lookahead` m further along the path, or the goal itself.
    double tx = gx_, ty = gy_;
    bool final_leg = true;
    double remaining = std::hypot(gx_ - pose_.x, gy_ - pose_.y);
    if (!straight_ && !path_.empty()) {
      const Lookahead la = lookaheadTarget(path_, pose_.x, pose_.y, lookahead_, seg_);
      remaining = la.remaining;
      if (!la.is_final) {
        tx = la.x;
        ty = la.y;
        final_leg = false;
      }
    }
    const double progress = remaining + std::abs(gz_ - pose_.z);
    if (progress < best_dist_ - 0.1) {                         // progress: remember it
      best_dist_ = progress;
      t_progress_ = t;
    }
    if ((t - t_progress_).seconds() > stuck_s_) {
      return finish(false, "stuck: no progress for " + std::to_string(static_cast<int>(stuck_s_)) +
               " s (blocked by an obstacle?)");
    }
    // Obstacle right ahead while facing where we fly, and the goal is behind it: re-plan (the map now
    // shows it), and give up with a clear reason if that does not help (the safety node already
    // stops the forward motion; this tells the caller why).
    const double heading_err = std::abs(wrapAngle(std::atan2(ty - pose_.y, tx - pose_.x) - pose_.yaw));
    const bool blocked = clearance_ >= 0.0 && clearance_ < blocked_dist_ && heading_err < 0.5 &&
      remaining > clearance_ + 0.3;
    if (!blocked) {
      t_clear_ = t;
    } else if ((t - t_clear_).seconds() > blocked_s_ && !straight_ && block_replans_ < 2) {
      ++block_replans_;
      t_clear_ = t;
      RCLCPP_INFO(get_logger(), "goto: blocked at %.1f m, re-planning around it", clearance_);
      requestPlan();
    } else if ((t - t_clear_).seconds() > blocked_s_) {
      char msg[96];
      std::snprintf(msg, sizeof(msg), "blocked: obstacle %.1f m ahead, the goal is behind it", clearance_);
      return finish(false, msg);
    }
    if ((t - t_start_).seconds() > goto_timeout_s_) {
      return finish(false, "timeout");
    }
    if (final_leg) {
      publish(gotoCommand(pose_, gx_, gy_, gz_, goal_yaw_, run_prm_));
    } else {
      publish(gotoCommand(pose_, tx, ty, gz_, std::nullopt, run_prm_));
    }
    if ((t - t_feedback_).seconds() > 0.5) {
      auto fb = std::make_shared<GoTo::Feedback>();
      fb->distance_remaining = progress;
      go_->publish_feedback(fb);
      t_feedback_ = t;
    }
  }

  void stepLook()
  {
    auto result = std::make_shared<LookAround::Result>();
    auto finish = [&](bool ok, const std::string & msg) {
        publish(Command{});
        result->success = ok;
        result->message = msg;
        if (look_->is_canceling()) {
          look_->canceled(result);
        } else if (ok) {
          look_->succeed(result);
        } else {
          look_->abort(result);
        }
        look_.reset();
      };
    if (look_->is_canceling()) {
      return finish(false, "canceled");
    }
    if (estop_) {
      return finish(false, "e-stop is active");
    }
    turned_ += std::abs(wrapAngle(pose_.yaw - last_yaw_));
    last_yaw_ = pose_.yaw;
    if (turned_ >= 2.0 * M_PI) {
      return finish(true, "turned 360 deg");
    }
    Command c = gotoCommand(pose_, hold_.x, hold_.y, hold_.z, std::nullopt, prm_);   // hold position
    c.yaw_rate = look_rate_now_;
    publish(c);
    auto fb = std::make_shared<LookAround::Feedback>();
    fb->turned_deg = turned_ * 180.0 / M_PI;
    look_->publish_feedback(fb);
  }

  // ------------------------------------------------------------------ helpers
  void abortAll(const std::string & why)
  {
    ++plan_seq_;                 // a plan still on its way belongs to the old goal
    path_.clear();
    if (go_) {
      auto r = std::make_shared<GoTo::Result>();
      r->success = false;
      r->message = why;
      r->final_distance = distToGoal();
      go_->abort(r);
      go_.reset();
    }
    if (look_) {
      auto r = std::make_shared<LookAround::Result>();
      r->success = false;
      r->message = why;
      look_->abort(r);
      look_.reset();
    }
    publish(Command{});
  }

  double distToGoal() const {return std::hypot(gx_ - pose_.x, gy_ - pose_.y, gz_ - pose_.z);}

  void publish(const Command & c)
  {
    geometry_msgs::msg::Twist t;
    t.linear.x = c.forward;
    t.linear.y = c.left;
    t.linear.z = c.up;
    t.angular.z = c.yaw_rate;
    cmd_pub_->publish(t);
  }

  void fillState(drone_interfaces::srv::GetState::Response & r) const
  {
    r.x = pose_.x;
    r.y = pose_.y;
    r.z = pose_.z;
    r.yaw = pose_.yaw;
    r.activity = go_ ? "goto" : (look_ ? "look_around" : "idle");
    r.estop = estop_;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "at x=%.2f y=%.2f z=%.2f m, heading %.0f deg, %s%s",
      pose_.x, pose_.y, pose_.z, pose_.yaw * 180.0 / M_PI, r.activity.c_str(),
      estop_ ? ", E-STOP ACTIVE" : "");
    r.summary = have_pose_ ? buf : "no pose yet";
  }

  GotoParams prm_, run_prm_;
  Fence fence_;
  double look_rate_, look_rate_now_ = 0.0, stuck_s_, goto_timeout_s_, blocked_dist_, blocked_s_;
  double clearance_ = -1.0;
  bool use_planner_ = true, straight_ = false, planning_ = false;
  double lookahead_ = 0.7, replan_s_ = 2.0, plan_timeout_s_ = 3.0;
  std::vector<PathPoint> path_;
  std::size_t seg_ = 0;
  std::uint64_t plan_seq_ = 0;
  int block_replans_ = 0;
  std::string plan_error_;
  rclcpp::Time t_last_plan_, t_plan_req_;
  rclcpp::Client<PlanPath>::SharedPtr plan_client_;
  rclcpp::Time t_clear_;
  rclcpp::Subscription<std_msgs::msg::Float32>::SharedPtr clear_sub_;
  Pose pose_, hold_;
  bool have_pose_ = false, estop_ = false;
  double gx_ = 0, gy_ = 0, gz_ = 0, best_dist_ = 0, last_yaw_ = 0, turned_ = 0;
  std::optional<double> goal_yaw_;
  rclcpp::Time t_start_, t_progress_, t_feedback_;
  std::shared_ptr<GoToHandle> go_;
  std::shared_ptr<LookHandle> look_;

  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr cmd_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr estop_sub_;
  rclcpp_action::Server<GoTo>::SharedPtr goto_server_;
  rclcpp_action::Server<LookAround>::SharedPtr look_server_;
  rclcpp::Service<drone_interfaces::srv::GetState>::SharedPtr state_srv_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr stop_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace drone_skills

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<drone_skills::SkillsNode>());
  rclcpp::shutdown();
  return 0;
}
