// Safety filter: limits a velocity command so the drone can never exceed speed limits, fly into what
// the front camera sees, or leave the geofence, whoever sent the command (skills, teleop, an LLM
// agent). Plain C++17, no ROS.
#pragma once

#include <string>

namespace drone_safety
{

struct Cmd
{
  double forward = 0.0, left = 0.0, up = 0.0, yaw_rate = 0.0;   // sim heading frame
};

struct State
{
  double x = 0.0, y = 0.0, z = 0.0, yaw = 0.0;   // odom frame
  // Free distance straight ahead from the front depth camera (m).
  // < 0 = no recent depth (unknown): forward speed is then limited to slow_speed.
  double front_clearance = -1.0;
};

struct Limits
{
  double max_speed_xy = 0.8, max_vz = 0.5, max_yaw_rate = 1.2;
  double margin = 0.3;              // m inside the fence where outward motion stops
  double stop_dist = 0.6;           // m (from the camera): obstacle closer than this -> no forward motion
  // Braking: forward speed is limited so the drone can still stop before stop_dist:
  //   (clearance - stop_dist) >= v * reaction_s + v^2 / (2 * brake_decel)
  // reaction_s covers the depth pipeline delay (image -> SGBM -> safety tick -> sim controller).
  double reaction_s = 0.4;
  double brake_decel = 0.8;         // m/s^2 the velocity controller can reliably brake with
  double slow_speed = 0.2;          // m/s forward when the clearance is unknown
  double max_side_speed = 0.25;     // m/s sideways / backwards: the camera only sees forward
  double x_min = -10, x_max = 10, y_min = -6.5, y_max = 6.5, z_min = 0.3, z_max = 2.4;
};

// Returns the limited command. If anything was changed, `why` gets a short reason
// (e.g. "speed clamped", "fence x_max"); otherwise it is left empty.
Cmd filterCommand(const Cmd & in, const State & s, const Limits & lim, std::string & why);

// Highest forward speed that still stops before stop_dist (see Limits). 0 if already inside it.
double maxSafeForwardSpeed(double clearance, const Limits & lim);

// ------------------------------------------------------------------ obstacle detection from depth

struct Intrinsics
{
  double fx = 0, fy = 0, cx = 0, cy = 0;   // of the depth image (pixels)
};

// The box the drone body sweeps when it flies straight ahead, in the camera optical frame
// (x right, y down, z forward). Skydio X2 in the sim: rotor tips at +-0.31 m to the side.
struct Corridor
{
  double half_width = 0.40;   // m left/right of the camera axis (body 0.31 + margin)
  double up = 0.20;           // m above the camera axis
  double down = 0.25;         // m below it
  double max_range = 4.0;     // m: farther pixels are ignored (floor/ceiling when pitched, noise)
  // m: closer pixels are treated as holes. For SGBM stereo set this just above its closest
  // measurable depth (fx*b/numDisparities = 0.53 m in the sim): matches at the end of the disparity
  // search range are mostly wrong (blank walls), and real obstacles there come from the fused depth
  // and the obstacle memory instead.
  double min_depth = 0.05;
  int min_points = 25;        // corridor pixels needed before something counts as an obstacle
  int stride = 2;             // use every 2nd pixel in u and v (4x less work)
  double min_valid_frac = 0.10;   // of the corridor's image area at 1 m: fewer valid pixels -> unknown
};

// Distance (camera z, m) to the nearest obstacle inside the corridor: the min_points-th closest
// corridor pixel, so a few wrong stereo matches are ignored while a real object (many pixels) is not.
// Returns corridor.max_range if the corridor is free, -1 if unknown (too many holes where the
// corridor is in the image). Pixels <= 0.05 m or not finite are holes.
// Unlike a fixed image window, this is correct at every distance: close objects that are
// off-centre in the image but in the drone's path are caught, and far door frames that the drone
// will pass between are not.
double corridorClearance(const float * depth, int width, int height, const Intrinsics & K,
  const Corridor & c);

// Old fixed-window version (kept for comparison / when no camera_info is available).
double frontClearance(const float * depth, int width, int height, double col_frac = 0.55,
  double row_frac = 0.25, double percentile = 0.02, double min_valid_frac = 0.05);

// ------------------------------------------------------------------ obstacle memory

// One clearance measurement and where the drone was when it was taken.
struct Measurement
{
  double clearance = -1.0;    // m ahead, < 0 = unknown
  double x = 0, y = 0, yaw = 0;
};

// Clearance now, from an older measurement: minus the distance flown along the measured heading.
// Returns -1 if it no longer applies (the drone turned more than max_yaw_change since).
// This covers the depth delay, and the stereo blind spot: closer than ~0.5 m stereo finds no
// match, so an obstacle that was seen at 0.8 m must not "disappear" when the drone gets closer.
double deadReckonedClearance(const Measurement & m, double x, double y, double yaw,
  double max_yaw_change = 0.45);

}  // namespace drone_safety
