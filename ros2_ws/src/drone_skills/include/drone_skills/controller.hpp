// Position controller for the skills: pose + goal -> velocity command in the sim's HEADING frame
// (forward, left, up, yaw rate). Plain C++17, no ROS, so it can be unit-tested.
#pragma once

#include <cstddef>
#include <optional>
#include <vector>

namespace drone_skills
{

struct Pose
{
  double x = 0.0, y = 0.0, z = 0.0, yaw = 0.0;   // odom frame, yaw in rad
};

struct Command
{
  double forward = 0.0, left = 0.0, up = 0.0, yaw_rate = 0.0;   // heading frame
};

struct GotoParams
{
  double max_speed = 0.6;      // m/s, horizontal
  double max_vz = 0.4;         // m/s
  double kp_xy = 1.0;          // 1/s: 1 m away -> 1 m/s (then clamped)
  double kp_z = 1.0;
  double kp_yaw = 1.5;
  double max_yaw_rate = 1.0;   // rad/s
  double pos_tol = 0.15;       // m
  double z_tol = 0.10;         // m
  double yaw_tol = 0.10;       // rad
  double face_dist = 0.5;      // farther than this: turn the camera toward the goal while flying
};

// Angle in (-pi, pi].
double wrapAngle(double a);

// One control step toward (gx, gy, gz). goal_yaw = final heading, or nullopt to keep facing the
// direction of travel. Far away the drone turns toward the goal and slows down while its heading is
// off, so the camera always looks where it flies.
Command gotoCommand(const Pose & p, double gx, double gy, double gz,
  std::optional<double> goal_yaw, const GotoParams & prm);

bool goalReached(const Pose & p, double gx, double gy, double gz,
  std::optional<double> goal_yaw, const GotoParams & prm);

// Path following (pure pursuit style): instead of flying at the far goal, fly at a point `lookahead`
// metres further along the planned path. The drone cuts corners smoothly and never stops at the
// intermediate waypoints.
struct PathPoint
{
  double x = 0.0, y = 0.0;
};

struct Lookahead
{
  double x = 0.0, y = 0.0;      // point to fly toward
  double remaining = 0.0;       // m along the path from the drone's projection to the end
  bool is_final = false;        // the target is the last point (then use the goal yaw, slow down)
};

// seg: index of the path segment the drone is on; only moves forward (pass 0 for a new path).
Lookahead lookaheadTarget(const std::vector<PathPoint> & path, double px, double py, double lookahead,
  std::size_t & seg);

// World-frame velocity (vx, vy) -> heading frame (forward, left) for a drone with heading yaw.
void worldToHeading(double vx, double vy, double yaw, double & forward, double & left);

}  // namespace drone_skills
