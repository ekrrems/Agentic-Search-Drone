#include "drone_safety/safety_filter.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace drone_safety
{

namespace
{
void note(std::string & why, const char * what)
{
  if (!why.empty()) {
    why += ", ";
  }
  why += what;
}

double wrap(double a)
{
  return std::atan2(std::sin(a), std::cos(a));
}
}  // namespace

double maxSafeForwardSpeed(double clearance, const Limits & lim)
{
  const double room = clearance - lim.stop_dist;
  if (room <= 0.0) {
    return 0.0;
  }
  // room = v t + v^2 / (2a)  ->  v = a (-t + sqrt(t^2 + 2 room / a))
  const double a = lim.brake_decel, t = lim.reaction_s;
  return a * (-t + std::sqrt(t * t + 2.0 * room / a));
}

Cmd filterCommand(const Cmd & in, const State & s, const Limits & lim, std::string & why)
{
  why.clear();
  Cmd out = in;

  // 1. Speed limits
  if (std::abs(out.yaw_rate) > lim.max_yaw_rate) {
    out.yaw_rate = std::copysign(lim.max_yaw_rate, out.yaw_rate);
    note(why, "yaw rate clamped");
  }
  if (std::abs(out.up) > lim.max_vz) {
    out.up = std::copysign(lim.max_vz, out.up);
    note(why, "vertical speed clamped");
  }
  const double v = std::hypot(out.forward, out.left);
  if (v > lim.max_speed_xy) {
    out.forward *= lim.max_speed_xy / v;
    out.left *= lim.max_speed_xy / v;
    note(why, "speed clamped");
  }

  // 2. Directions the camera cannot see (sideways, backwards): slow only.
  if (std::abs(out.left) > lim.max_side_speed) {
    out.left = std::copysign(lim.max_side_speed, out.left);
    note(why, "side speed limited (no side camera)");
  }
  if (out.forward < -lim.max_side_speed) {
    out.forward = -lim.max_side_speed;
    note(why, "backward speed limited (no rear camera)");
  }

  // 3. Obstacle ahead (front camera): forward speed must still allow stopping before stop_dist.
  if (out.forward > 0.0) {
    if (s.front_clearance < 0.0) {
      if (out.forward > lim.slow_speed) {
        out.forward = lim.slow_speed;
        note(why, "no depth: slow");
      }
    } else {
      const double vmax = maxSafeForwardSpeed(s.front_clearance, lim);
      if (out.forward > vmax) {
        out.forward = vmax;
        note(why, vmax <= 0.0 ? "obstacle ahead" : "slowing: obstacle ahead");
      }
    }
  }

  // 4. Geofence: in world coordinates, drop the velocity component that points out of the fence
  //    once the drone is within `margin` of a wall (or already outside).
  const double c = std::cos(s.yaw), sn = std::sin(s.yaw);
  double vx = c * out.forward - sn * out.left;     // heading frame -> world
  double vy = sn * out.forward + c * out.left;
  if (s.x > lim.x_max - lim.margin && vx > 0) {vx = 0; note(why, "fence x_max");}
  if (s.x < lim.x_min + lim.margin && vx < 0) {vx = 0; note(why, "fence x_min");}
  if (s.y > lim.y_max - lim.margin && vy > 0) {vy = 0; note(why, "fence y_max");}
  if (s.y < lim.y_min + lim.margin && vy < 0) {vy = 0; note(why, "fence y_min");}
  if (s.z > lim.z_max && out.up > 0) {out.up = 0; note(why, "fence z_max");}
  if (s.z < lim.z_min && out.up < 0) {out.up = 0; note(why, "fence z_min");}
  out.forward = c * vx + sn * vy;                  // world -> heading frame
  out.left = -sn * vx + c * vy;
  return out;
}

double corridorClearance(const float * depth, int width, int height, const Intrinsics & K,
  const Corridor & c)
{
  if (K.fx <= 0.0 || K.fy <= 0.0 || width <= 0 || height <= 0) {
    return -1.0;
  }
  // Where the corridor is in the image at 1 m: used to decide "unknown" (mostly holes there).
  const double u0 = K.cx - K.fx * c.half_width, u1 = K.cx + K.fx * c.half_width;
  const double v0 = K.cy - K.fy * c.up, v1 = K.cy + K.fy * c.down;
  const int step = std::max(1, c.stride);

  std::vector<float> hits;
  int area = 0, valid = 0;
  for (int v = 0; v < height; v += step) {
    const float * row = depth + static_cast<size_t>(v) * width;
    const bool row_in = v >= v0 && v <= v1;
    for (int u = 0; u < width; u += step) {
      const bool in_area = row_in && u >= u0 && u <= u1;
      area += in_area;
      const float d = row[u];
      if (!std::isfinite(d) || d <= 0.05f || d < c.min_depth) {
        continue;                                      // hole (or too close to trust)
      }
      valid += in_area;
      if (d > c.max_range) {
        continue;
      }
      // back-project: X right, Y down, Z = d forward
      const double X = (u - K.cx) * d / K.fx;
      const double Y = (v - K.cy) * d / K.fy;
      if (std::abs(X) <= c.half_width && Y >= -c.up && Y <= c.down) {
        hits.push_back(d);
      }
    }
  }
  const size_t k = static_cast<size_t>(std::max(1, c.min_points));
  if (hits.size() >= k) {
    std::nth_element(hits.begin(), hits.begin() + (k - 1), hits.end());   // k-th closest, O(n)
    return hits[k - 1];
  }
  if (area > 0 && valid < c.min_valid_frac * area) {
    return -1.0;                                       // can't see where we are going
  }
  return c.max_range;                                  // corridor free as far as we look
}

double frontClearance(const float * depth, int width, int height, double col_frac, double row_frac,
  double percentile, double min_valid_frac)
{
  const int c0 = std::max(0, static_cast<int>(width * (0.5 - col_frac / 2)));
  const int c1 = std::min(width, static_cast<int>(width * (0.5 + col_frac / 2)));
  const int r0 = std::max(0, static_cast<int>(height * (0.5 - row_frac / 2)));
  const int r1 = std::min(height, static_cast<int>(height * (0.5 + row_frac / 2)));
  std::vector<float> valid;
  valid.reserve(static_cast<size_t>(std::max(0, c1 - c0)) * std::max(0, r1 - r0));
  for (int r = r0; r < r1; ++r) {
    for (int c = c0; c < c1; ++c) {
      const float d = depth[static_cast<size_t>(r) * width + c];
      if (std::isfinite(d) && d > 0.05f) {
        valid.push_back(d);
      }
    }
  }
  const double window = static_cast<double>(c1 - c0) * (r1 - r0);
  if (window <= 0.0 || valid.size() < min_valid_frac * window) {
    return -1.0;                                            // mostly holes: unknown
  }
  const size_t k = static_cast<size_t>(percentile * (valid.size() - 1));
  std::nth_element(valid.begin(), valid.begin() + k, valid.end());   // k-th smallest, O(n)
  return valid[k];
}

double deadReckonedClearance(const Measurement & m, double x, double y, double yaw,
  double max_yaw_change)
{
  if (m.clearance < 0.0 || std::abs(wrap(yaw - m.yaw)) > max_yaw_change) {
    return -1.0;
  }
  const double progress = (x - m.x) * std::cos(m.yaw) + (y - m.y) * std::sin(m.yaw);
  return std::max(0.0, m.clearance - progress);
}

}  // namespace drone_safety
