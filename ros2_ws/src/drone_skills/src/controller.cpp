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

Lookahead lookaheadTarget(const std::vector<PathPoint> & path, double px, double py, double lookahead,
  std::size_t & seg)
{
  Lookahead out;
  if (path.empty()) {
    return out;
  }
  if (path.size() == 1) {
    out.x = path[0].x;
    out.y = path[0].y;
    out.remaining = std::hypot(path[0].x - px, path[0].y - py);
    out.is_final = true;
    return out;
  }
  // closest point on the next few segments (never go back: the path may pass near itself)
  const std::size_t last_seg = path.size() - 2;
  seg = std::min(seg, last_seg);
  double best = 1e18, best_t = 0.0;
  std::size_t best_seg = seg;
  for (std::size_t k = seg; k <= std::min(seg + 3, last_seg); ++k) {
    const double ax = path[k].x, ay = path[k].y;
    const double dx = path[k + 1].x - ax, dy = path[k + 1].y - ay;
    const double len2 = dx * dx + dy * dy;
    const double t = len2 > 1e-12 ? std::clamp(((px - ax) * dx + (py - ay) * dy) / len2, 0.0, 1.0) : 1.0;
    const double d = std::hypot(ax + t * dx - px, ay + t * dy - py);
    if (d < best) {
      best = d;
      best_t = t;
      best_seg = k;
    }
  }
  seg = best_seg;
  // remaining length from the projection, and the point `lookahead` further on
  auto seg_len = [&](std::size_t k) {
      return std::hypot(path[k + 1].x - path[k].x, path[k + 1].y - path[k].y);
    };
  double remaining = (1.0 - best_t) * seg_len(seg);
  for (std::size_t k = seg + 1; k <= last_seg; ++k) {
    remaining += seg_len(k);
  }
  out.remaining = remaining;
  if (remaining <= lookahead) {
    out.x = path.back().x;
    out.y = path.back().y;
    out.is_final = true;
    return out;
  }
  double left = lookahead;
  double t = best_t;
  for (std::size_t k = seg; k <= last_seg; ++k) {
    const double L = seg_len(k);
    const double avail = (1.0 - t) * L;
    if (avail >= left && L > 1e-12) {
      const double tt = t + left / L;
      out.x = path[k].x + tt * (path[k + 1].x - path[k].x);
      out.y = path[k].y + tt * (path[k + 1].y - path[k].y);
      return out;
    }
    left -= avail;
    t = 0.0;
  }
  out.x = path.back().x;
  out.y = path.back().y;
  out.is_final = true;
  return out;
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
