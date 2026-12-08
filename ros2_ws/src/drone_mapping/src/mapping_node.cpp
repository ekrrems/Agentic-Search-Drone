// Mapping node: fused depth cloud (odom frame) + drone position -> 2D occupancy grid.
//
//   sub  /fusion/cloud     sensor_msgs/PointCloud2  points already in the odom frame
//   sub  /drone/odom       nav_msgs/Odometry        drone position = start of every ray
//   pub  /map/occupancy    nav_msgs/OccupancyGrid   -1 unknown, 0 free, 100 occupied
//   pub  /map/inflated     nav_msgs/OccupancyGrid   obstacles grown by the drone radius (for planning)
#include <cmath>
#include <memory>
#include <optional>

#include "drone_mapping/grid_map.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/point_cloud2_iterator.hpp"

using namespace std::chrono_literals;

namespace drone_mapping
{

class MappingNode : public rclcpp::Node
{
public:
  MappingNode()
  : Node("mapping_node")
  {
    GridConfig cfg;
    cfg.resolution = declare_parameter("resolution", 0.10);
    cfg.origin_x = declare_parameter("origin_x", -11.0);
    cfg.origin_y = declare_parameter("origin_y", -7.0);
    cfg.width = static_cast<int>(declare_parameter("width", 220));
    cfg.height = static_cast<int>(declare_parameter("height", 140));
    z_min_ = declare_parameter("z_min", 0.3);                 // below: floor -> only frees the ray
    z_max_ = declare_parameter("z_max", 2.0);                 // above: ceiling -> ignored
    max_range_ = declare_parameter("max_range", 5.0);         // farther points are too noisy
    stride_ = static_cast<int>(declare_parameter("point_stride", 2));   // use every Nth point
    inflation_ = declare_parameter("inflation_radius", 0.35);
    frame_ = declare_parameter("frame_id", std::string("odom"));
    const double rate = declare_parameter("publish_rate", 2.0);
    grid_ = std::make_unique<GridMap>(cfg);

    odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
      "/drone/odom", rclcpp::SensorDataQoS(),
      [this](nav_msgs::msg::Odometry::ConstSharedPtr m) {
        pos_x_ = m->pose.pose.position.x;
        pos_y_ = m->pose.pose.position.y;
        have_pose_ = true;
      });
    cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
      "/fusion/cloud", rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) {onCloud(*m);});

    // transient_local = "latched": RViz or a planner that starts later still gets the last map
    auto map_qos = rclcpp::QoS(1).reliable().transient_local();
    map_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/map/occupancy", map_qos);
    inflated_pub_ = create_publisher<nav_msgs::msg::OccupancyGrid>("/map/inflated", map_qos);
    timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / rate), [this]() {publishMaps();});

    RCLCPP_INFO(get_logger(), "grid %dx%d @ %.2f m, origin (%.1f, %.1f), band z %.1f..%.1f m",
      cfg.width, cfg.height, cfg.resolution, cfg.origin_x, cfg.origin_y, z_min_, z_max_);
  }

private:
  void onCloud(const sensor_msgs::msg::PointCloud2 & cloud)
  {
    if (!have_pose_) {
      return;                                     // no ray start yet
    }
    if (cloud.header.frame_id != frame_) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000,
        "cloud is in '%s', expected '%s': skipped", cloud.header.frame_id.c_str(), frame_.c_str());
      return;
    }
    sensor_msgs::PointCloud2ConstIterator<float> it_x(cloud, "x");
    sensor_msgs::PointCloud2ConstIterator<float> it_y(cloud, "y");
    sensor_msgs::PointCloud2ConstIterator<float> it_z(cloud, "z");
    size_t n = 0, used = 0;
    for (; it_x != it_x.end(); ++it_x, ++it_y, ++it_z, ++n) {
      if (static_cast<int>(n % stride_) != 0) {
        continue;
      }
      const float x = *it_x, y = *it_y, z = *it_z;
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        continue;
      }
      if (std::hypot(x - pos_x_, y - pos_y_) > max_range_ || z > z_max_) {
        continue;                                 // too far, or ceiling
      }
      const bool obstacle = z >= z_min_;          // floor points only tell us "free up to here"
      grid_->updateRay(pos_x_, pos_y_, x, y, obstacle);
      ++used;
    }
    RCLCPP_DEBUG(get_logger(), "cloud: %zu points, %zu used", n, used);
  }

  nav_msgs::msg::OccupancyGrid makeMsg(std::vector<int8_t> data) const
  {
    const auto & c = grid_->config();
    nav_msgs::msg::OccupancyGrid msg;
    msg.header.stamp = now();
    msg.header.frame_id = frame_;
    msg.info.resolution = static_cast<float>(c.resolution);
    msg.info.width = static_cast<uint32_t>(c.width);
    msg.info.height = static_cast<uint32_t>(c.height);
    msg.info.origin.position.x = c.origin_x;
    msg.info.origin.position.y = c.origin_y;
    msg.info.origin.orientation.w = 1.0;
    msg.data = std::move(data);
    return msg;
  }

  void publishMaps()
  {
    map_pub_->publish(makeMsg(grid_->toOccupancy()));
    inflated_pub_->publish(makeMsg(grid_->inflated(inflation_)));
  }

  std::unique_ptr<GridMap> grid_;
  double z_min_, z_max_, max_range_, inflation_;
  int stride_;
  std::string frame_;
  double pos_x_ = 0.0, pos_y_ = 0.0;
  bool have_pose_ = false;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr map_pub_, inflated_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace drone_mapping

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<drone_mapping::MappingNode>());
  rclcpp::shutdown();
  return 0;
}
