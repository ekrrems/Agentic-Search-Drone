#include "drone_skills/controller.hpp"

#include <algorithm>
#include <cmath>

namespace drone_skills
{

double wrapAngle(double a)
{
  a = std::fmod(a + M_PI, 2.0 * M_PI);
  if (a <= 0.0) {
    a += 2.0 * M_PI;
  }
  return a - M_PI;
}

void worldToHeading(double vx, double vy, double yaw, double & forward, double & left)
{
  const double c = std::cos(yaw), s = std::sin(yaw);
  forward = c * vx + s * vy;     // rotate by -yaw
  left = -s * vx + c * vy;
}

Command gotoCommand(const Pose & p, double gx, double gy, double gz,
  std::optional<double> goal_yaw, const GotoParams & prm)
{
  Command cmd;
  const double dx = gx - p.x, dy = gy - p.y, dz = gz - p.z;
  const double dist = std::hypot(dx, dy);

  // Heading target: face the goal while far away, final yaw (or current yaw) when close.
  double target_yaw = p.yaw;
  if (dist > prm.face_dist) {
    target_yaw = std::atan2(dy, dx);
  } else if (goal_yaw) {
    target_yaw = *goal_yaw;
  }
  const double yaw_err = wrapAngle(target_yaw - p.yaw);
  cmd.yaw_rate = std::clamp(prm.kp_yaw * yaw_err, -prm.max_yaw_rate, prm.max_yaw_rate);

  // Horizontal: proportional, clamped to max_speed. While turning toward the goal, slow down
  // (cos of the heading error, 0 when more than 90 deg off) so it turns first and then flies.
  double speed = std::min(prm.kp_xy * dist, prm.max_speed);
  if (dist > prm.face_dist) {
    speed *= std::max(0.0, std::cos(yaw_err));
  }
  if (dist > 1e-6) {
    worldToHeading(speed * dx / dist, speed * dy / dist, p.yaw, cmd.forward, cmd.left);
  }
  cmd.up = std::clamp(prm.kp_z * dz, -prm.max_vz, prm.max_vz);
  return cmd;
}

bool goalReached(const Pose & p, double gx, double gy, double gz,
  std::optional<double> goal_yaw, const GotoParams & prm)
{
  if (std::hypot(gx - p.x, gy - p.y) > prm.pos_tol || std::abs(gz - p.z) > prm.z_tol) {
    return false;
  }
  return !goal_yaw || std::abs(wrapAngle(*goal_yaw - p.yaw)) < prm.yaw_tol;
}

}  // namespace drone_skills
