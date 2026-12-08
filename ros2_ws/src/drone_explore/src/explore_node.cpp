// Explore node: depth images -> 2D occupancy grid -> paths and frontiers for the skills and the agent.
//
//   sub  stereo_depth_topic  sensor_msgs/Image 32FC1   /fusion/depth_stereo (accurate, holes on blank walls)
//   sub  fused_depth_topic   sensor_msgs/Image 32FC1   /fusion/depth_fused  (dense: fills the blank walls)
//   sub  camera_info_topic   sensor_msgs/CameraInfo    intrinsics of the left camera
//   sub  odom_topic          nav_msgs/Odometry         drone pose (buffered: matched to each image stamp)
//   pub  /explore/map        nav_msgs/OccupancyGrid    free 0 / occupied 100 / unknown -1 (latched)
//   pub  /explore/costmap    nav_msgs/OccupancyGrid    + 60 where the drone would be too close to a wall
//   pub  /explore/frontiers  visualization_msgs/MarkerArray  unexplored edges (best one magenta)
//   pub  /explore/path       nav_msgs/Path             the last planned path
//   srv  /explore/plan       drone_interfaces/srv/PlanPath      A* path start -> goal
//   srv  /explore/frontiers  drone_interfaces/srv/GetFrontiers  frontiers from the drone, best first
//
// All math lives in explore_core (plain C++, unit-tested). Single-threaded: callbacks never overlap.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "drone_explore/explore_core.hpp"
#include "drone_interfaces/srv/get_frontiers.hpp"
#include "drone_interfaces/srv/plan_path.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "nav_msgs/msg/path.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/camera_info.hpp"
#include "sensor_msgs/msg/image.hpp"
#include "visualization_msgs/msg/marker_array.hpp"

namespace drone_explore
{

class ExploreNode : public rclcpp::Node
{
public:
  ExploreNode()
  : Node("explore_node")
  {
    GridParams gp;
    gp.res = declare_parameter("resolution", gp.res);
    gp.x_min = declare_parameter("x_min", gp.x_min);
    gp.x_max = declare_parameter("x_max", gp.x_max);
    gp.y_min = declare_parameter("y_min", gp.y_min);
    gp.y_max = declare_parameter("y_max", gp.y_max);
    gp.band_lo = declare_parameter("band_lo", gp.band_lo);
    gp.band_hi = declare_parameter("band_hi", gp.band_hi);
    gp.max_range = declare_parameter("max_range", gp.max_range);
    gp.l_free = declare_parameter("l_free", gp.l_free);
    gp.l_occ = declare_parameter("l_occ", gp.l_occ);
    grid_ = std::make_unique<OccupancyGrid>(gp);
    pp_.robot_radius = declare_parameter("robot_radius", pp_.robot_radius);
    pp_.clear_pref = declare_parameter("clear_pref", pp_.clear_pref);
    pp_.clear_weight = declare_parameter("clear_weight", pp_.clear_weight);
    pp_.unknown_cost = declare_parameter("unknown_cost", pp_.unknown_cost);
    pp_.allow_unknown = declare_parameter("allow_unknown", pp_.allow_unknown);
    pp_.los_clearance = declare_parameter("los_clearance", pp_.los_clearance);
    min_frontier_cells_ = static_cast<int>(declare_parameter("min_frontier_cells", int64_t{5}));
    stride_ = static_cast<int>(declare_parameter("pixel_stride", int64_t{6}));
    cam_t_[0] = declare_parameter("cam_x", 0.11);       // left camera in the body frame (m)
    cam_t_[1] = declare_parameter("cam_y", 0.08);
    cam_t_[2] = declare_parameter("cam_z", 0.04);
    frame_ = declare_parameter("frame_id", std::string("odom"));
    const auto stereo_topic = declare_parameter("stereo_depth_topic", std::string("/fusion/depth_stereo"));
    stereo_min_ = declare_parameter("stereo_min_depth", 0.62);   // SGBM is unreliable closer than this
    const auto fused_topic = declare_parameter("fused_depth_topic", std::string("/fusion/depth_fused"));
    fused_min_ = declare_parameter("fused_min_depth", 0.2);
    const auto info_topic = declare_parameter("camera_info_topic", std::string("/drone/camera/stereo_left/camera_info"));
    const auto odom_topic = declare_parameter("odom_topic", std::string("/drone/odom"));
    const double rate = declare_parameter("publish_rate_hz", 1.0);

    auto latched = rclcpp::QoS(1).reliable().transient_local();
    map_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/explore/map", latched);
    cost_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/explore/costmap", latched);
    path_pub_ = create_publisher<nav_msgs::msg::Path>("/explore/path", latched);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/explore/frontiers", 1);

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(odom_topic, 50,
        [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {onOdom(*m);});
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(info_topic, rclcpp::SensorDataQoS(),
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr m) {if (m->k[0] > 0) {info_ = *m;}});
    if (!stereo_topic.empty()) {
      stereo_sub_ = create_subscription<sensor_msgs::msg::Image>(stereo_topic, 2,
          [this](sensor_msgs::msg::Image::ConstSharedPtr m) {onDepth(*m, stereo_min_);});
    }
    if (!fused_topic.empty()) {
      fused_sub_ = create_subscription<sensor_msgs::msg::Image>(fused_topic, 2,
          [this](sensor_msgs::msg::Image::ConstSharedPtr m) {onDepth(*m, fused_min_);});
    }
    plan_srv_ = create_service<drone_interfaces::srv::PlanPath>("/explore/plan",
        [this](const std::shared_ptr<drone_interfaces::srv::PlanPath::Request> req,
        std::shared_ptr<drone_interfaces::srv::PlanPath::Response> res) {onPlan(*req, *res);});
    frontier_srv_ = create_service<drone_interfaces::srv::GetFrontiers>("/explore/frontiers",
        [this](const std::shared_ptr<drone_interfaces::srv::GetFrontiers::Request>,
        std::shared_ptr<drone_interfaces::srv::GetFrontiers::Response> res) {onFrontiers(*res);});
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate), [this]() {publishMaps();});
    RCLCPP_INFO(get_logger(), "explore: %dx%d cells of %.2f m, band %.1f-%.1f m, robot radius %.2f m",
      grid_->width(), grid_->height(), gp.res, gp.band_lo, gp.band_hi, pp_.robot_radius);
  }

private:
  struct OdomSample {double t, x, y, z, qw, qx, qy, qz;};

  void onOdom(const nav_msgs::msg::Odometry & m)
  {
    const auto & p = m.pose.pose.position;
    const auto & q = m.pose.pose.orientation;
    odom_.push_back({rclcpp::Time(m.header.stamp).seconds(), p.x, p.y, p.z, q.w, q.x, q.y, q.z});
    while (odom_.size() > 2 && odom_.back().t - odom_.front().t > 5.0) {odom_.pop_front();}
    // the drone's own footprint is free space
    grid_->markFreeDisk(p.x, p.y, 0.3);
  }

  std::optional<OdomSample> poseAt(double t) const
  {
    const OdomSample * best = nullptr;
    for (const auto & s : odom_) {
      if (!best || std::abs(s.t - t) < std::abs(best->t - t)) {best = &s;}
    }
    if (!best || std::abs(best->t - t) > 0.15) {return std::nullopt;}
    return *best;
  }

  void onDepth(const sensor_msgs::msg::Image & img, double min_depth)
  {
    if (img.encoding != "32FC1" || !info_ || info_->width == 0) {return;}
    const auto pose = poseAt(rclcpp::Time(img.header.stamp).seconds());
    if (!pose) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "no odometry near the depth image stamp");
      return;
    }
    const double sx = static_cast<double>(img.width) / info_->width;
    const double sy = static_cast<double>(img.height) / info_->height;
    const double fx = info_->k[0] * sx, fy = info_->k[4] * sy, cx = info_->k[2] * sx, cy = info_->k[5] * sy;
    // world_from_body (quaternion) and body_from_camera (optical: x right, y down, z forward)
    const double w = pose->qw, qx = pose->qx, qy = pose->qy, qz = pose->qz;
    const double Rwb[3][3] = {
      {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * w), 2 * (qx * qz + qy * w)},
      {2 * (qx * qy + qz * w), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * w)},
      {2 * (qx * qz - qy * w), 2 * (qy * qz + qx * w), 1 - 2 * (qx * qx + qy * qy)}};
    const double Rbc[3][3] = {{0, 0, 1}, {-1, 0, 0}, {0, -1, 0}};
    double R[3][3], o[3] = {pose->x, pose->y, pose->z};
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) {
        R[a][b] = Rwb[a][0] * Rbc[0][b] + Rwb[a][1] * Rbc[1][b] + Rwb[a][2] * Rbc[2][b];
        o[a] += Rwb[a][b] * cam_t_[b];
      }
    }
    const int st = std::max(1, stride_);
    for (uint32_t v = 0; v < img.height; v += st) {
      const float * row = reinterpret_cast<const float *>(&img.data[static_cast<size_t>(v) * img.step]);
      for (uint32_t u = 0; u < img.width; u += st) {
        const double d = row[u];
        if (!std::isfinite(d) || d < min_depth || d > 15.0) {continue;}
        const double pc[3] = {(u - cx) * d / fx, (v - cy) * d / fy, d};
        grid_->integrateRay(o[0], o[1], o[2],
          o[0] + R[0][0] * pc[0] + R[0][1] * pc[1] + R[0][2] * pc[2],
          o[1] + R[1][0] * pc[0] + R[1][1] * pc[1] + R[1][2] * pc[2],
          o[2] + R[2][0] * pc[0] + R[2][1] * pc[1] + R[2][2] * pc[2]);
      }
    }
    dirty_ = true;
  }

  const CostMap & costmap()
  {
    if (dirty_ || !cost_) {
      cost_ = std::make_unique<CostMap>(*grid_, pp_);
      dirty_ = false;
    }
    return *cost_;
  }

  void onPlan(const drone_interfaces::srv::PlanPath::Request & req, drone_interfaces::srv::PlanPath::Response & res)
  {
    double sx = req.start_x, sy = req.start_y;
    if (std::isnan(sx) || std::isnan(sy)) {
      if (odom_.empty()) {res.success = false; res.message = "no pose yet"; return;}
      sx = odom_.back().x;
      sy = odom_.back().y;
    }
    const Plan p = planPath(costmap(), sx, sy, req.goal_x, req.goal_y);
    res.success = p.ok;
    res.message = p.message;
    res.length = p.length;
    nav_msgs::msg::Path path;
    path.header.frame_id = frame_;
    path.header.stamp = now();
    for (const auto & [x, y] : p.points) {
      res.xs.push_back(x);
      res.ys.push_back(y);
      geometry_msgs::msg::PoseStamped ps;
      ps.header = path.header;
      ps.pose.position.x = x;
      ps.pose.position.y = y;
      ps.pose.position.z = odom_.empty() ? 1.2 : odom_.back().z;
      ps.pose.orientation.w = 1.0;
      path.poses.push_back(ps);
    }
    path_pub_->publish(path);
    RCLCPP_INFO(get_logger(), "plan (%.1f, %.1f) -> (%.1f, %.1f): %s, %.1f m, %zu points", sx, sy,
      req.goal_x, req.goal_y, p.message, p.length, p.points.size());
  }

  std::vector<Frontier> frontiersFromDrone()
  {
    if (odom_.empty()) {return {};}
    const CostMap & cm = costmap();
    const int s = cm.nearestTraversable(grid_->worldToIndex(odom_.back().x, odom_.back().y), 1.5);
    if (s < 0) {return {};}
    return findFrontiers(cm, search(cm, s), min_frontier_cells_);
  }

  void onFrontiers(drone_interfaces::srv::GetFrontiers::Response & res)
  {
    const auto fr = frontiersFromDrone();
    for (const auto & f : fr) {
      res.xs.push_back(f.x);
      res.ys.push_back(f.y);
      res.sizes.push_back(f.size_m);
      res.distances.push_back(f.distance);
    }
    const double a = grid_->params().res * grid_->params().res;
    res.free_area = grid_->countState(CellState::Free) * a;
    res.occupied_area = grid_->countState(CellState::Occupied) * a;
    char buf[200];
    std::snprintf(buf, sizeof(buf), "%zu unexplored edges (frontiers); mapped %.0f m^2 free, %.0f m^2 obstacles%s",
      fr.size(), res.free_area, res.occupied_area, fr.empty() ? ": everything reachable is explored" : "");
    res.summary = buf;
  }

  void publishMaps()
  {
    const CostMap & cm = costmap();
    nav_msgs::msg::OccupancyGrid m;
    m.header.frame_id = frame_;
    m.header.stamp = now();
    m.info.resolution = static_cast<float>(grid_->params().res);
    m.info.width = static_cast<uint32_t>(grid_->width());
    m.info.height = static_cast<uint32_t>(grid_->height());
    m.info.origin.position.x = grid_->params().x_min;
    m.info.origin.position.y = grid_->params().y_min;
    m.info.origin.orientation.w = 1.0;
    m.data.resize(static_cast<size_t>(grid_->size()));
    nav_msgs::msg::OccupancyGrid c = m;
    for (int i = 0; i < grid_->size(); ++i) {
      const CellState s = grid_->state(i);
      m.data[i] = s == CellState::Free ? 0 : s == CellState::Occupied ? 100 : -1;
      c.data[i] = s == CellState::Occupied ? 100 : cm.blocked(i) ? 60 : m.data[i];
    }
    map_pub_->publish(m);
    cost_pub_->publish(c);

    visualization_msgs::msg::MarkerArray ma;
    visualization_msgs::msg::Marker del;
    del.action = visualization_msgs::msg::Marker::DELETEALL;
    ma.markers.push_back(del);
    const auto fr = frontiersFromDrone();
    for (size_t k = 0; k < fr.size(); ++k) {
      visualization_msgs::msg::Marker s;
      s.header = m.header;
      s.ns = "frontiers";
      s.id = static_cast<int>(k);
      s.type = visualization_msgs::msg::Marker::SPHERE;
      s.pose.position.x = fr[k].x;
      s.pose.position.y = fr[k].y;
      s.pose.position.z = odom_.empty() ? 1.2 : odom_.back().z;
      s.pose.orientation.w = 1.0;
      s.scale.x = s.scale.y = s.scale.z = k == 0 ? 0.35 : 0.2;
      s.color.a = 1.0;
      s.color.r = k == 0 ? 1.0f : 0.1f;
      s.color.g = k == 0 ? 0.0f : 0.5f;
      s.color.b = 1.0f;
      ma.markers.push_back(s);
    }
    marker_pub_->publish(ma);
  }

  std::unique_ptr<OccupancyGrid> grid_;
  std::unique_ptr<CostMap> cost_;
  PlanParams pp_;
  bool dirty_ = true;
  int min_frontier_cells_ = 5, stride_ = 6;
  double cam_t_[3] = {0.11, 0.08, 0.04};
  double stereo_min_ = 0.62, fused_min_ = 0.2;
  std::string frame_;
  std::deque<OdomSample> odom_;
  std::optional<sensor_msgs::msg::CameraInfo> info_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_, cost_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr stereo_sub_, fused_sub_;
  rclcpp::Service<drone_interfaces::srv::PlanPath>::SharedPtr plan_srv_;
  rclcpp::Service<drone_interfaces::srv::GetFrontiers>::SharedPtr frontier_srv_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace drone_explore

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<drone_explore::ExploreNode>());
  rclcpp::shutdown();
  return 0;
}
