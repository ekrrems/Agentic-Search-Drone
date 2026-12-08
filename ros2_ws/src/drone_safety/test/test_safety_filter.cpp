#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "drone_safety/safety_filter.hpp"

using namespace drone_safety;

TEST(Safety, PassesSafeCommand)
{
  std::string why;
  Cmd c = filterCommand({0.3, 0.1, 0.0, 0.2}, {0, 0, 1.2, 0, 10.0}, Limits{}, why);
  EXPECT_NEAR(c.forward, 0.3, 1e-12);
  EXPECT_NEAR(c.left, 0.1, 1e-12);
  EXPECT_TRUE(why.empty());
}

TEST(Safety, ClampsSpeed)
{
  std::string why;
  Limits lim;
  lim.max_side_speed = 10.0;                       // only test the total clamp here
  Cmd c = filterCommand({3.0, 4.0, 2.0, 5.0}, {0, 0, 1.2, 0, 10.0}, lim, why);
  EXPECT_NEAR(std::hypot(c.forward, c.left), 0.8, 1e-9);
  EXPECT_NEAR(c.forward / c.left, 0.75, 1e-9);     // direction kept
  EXPECT_NEAR(c.up, 0.5, 1e-12);
  EXPECT_NEAR(c.yaw_rate, 1.2, 1e-12);
  EXPECT_FALSE(why.empty());
}

TEST(Safety, LimitsBlindDirections)
{
  std::string why;
  Limits lim;
  Cmd c = filterCommand({-0.6, 0.6, 0.0, 0.0}, {0, 0, 1.2, 0, 10.0}, lim, why);
  EXPECT_NEAR(c.left, lim.max_side_speed, 1e-12);
  EXPECT_NEAR(c.forward, -lim.max_side_speed, 1e-12);
}

TEST(Safety, BlocksOutwardAtFence)
{
  std::string why;
  Limits lim;
  // at x = 9.9 (inside the margin of x_max = 10), facing +x, flying forward: blocked
  Cmd c = filterCommand({0.5, 0.0, 0.0, 0.0}, {9.9, 0, 1.2, 0, 10.0}, lim, why);
  EXPECT_NEAR(c.forward, 0.0, 1e-12);
  EXPECT_NE(why.find("x_max"), std::string::npos);
  // same spot, flying back inward: allowed (within the backward limit)
  c = filterCommand({-0.2, 0.0, 0.0, 0.0}, {9.9, 0, 1.2, 0, 10.0}, lim, why);
  EXPECT_NEAR(c.forward, -0.2, 1e-12);
}

TEST(Safety, FenceWorksWhenRotated)
{
  std::string why;
  // facing +y (yaw 90 deg) at the y_max wall: forward is outward -> blocked, sideways along the wall ok
  Cmd c = filterCommand({0.5, 0.2, 0.0, 0.0}, {0, 6.4, 1.2, M_PI / 2, 10.0}, Limits{}, why);
  EXPECT_NEAR(c.forward, 0.0, 1e-9);
  EXPECT_NEAR(c.left, 0.2, 1e-9);     // left = world -x, along the wall
}

TEST(Safety, AltitudeLimits)
{
  std::string why;
  Cmd c = filterCommand({0, 0, 0.3, 0}, {0, 0, 2.5, 0}, Limits{}, why);
  EXPECT_NEAR(c.up, 0.0, 1e-12);
  c = filterCommand({0, 0, -0.3, 0}, {0, 0, 0.2, 0}, Limits{}, why);
  EXPECT_NEAR(c.up, 0.0, 1e-12);
  c = filterCommand({0, 0, 0.3, 0}, {0, 0, 0.2, 0}, Limits{}, why);   // climbing back up is fine
  EXPECT_NEAR(c.up, 0.3, 1e-12);
}

TEST(Safety, StopsBeforeWall)
{
  std::string why;
  Limits lim;
  Cmd c = filterCommand({0.5, 0.0, 0.0, 0.0}, {0, 0, 1.2, 0, 0.5}, lim, why);   // wall 0.5 m ahead
  EXPECT_NEAR(c.forward, 0.0, 1e-12);
  EXPECT_NE(why.find("obstacle"), std::string::npos);
  c = filterCommand({-0.2, 0.2, 0.0, 0.5}, {0, 0, 1.2, 0, 0.5}, lim, why);      // backing off / turning: ok
  EXPECT_NEAR(c.forward, -0.2, 1e-12);
  EXPECT_NEAR(c.yaw_rate, 0.5, 1e-12);
}

TEST(Safety, BrakingDistance)
{
  Limits lim;
  EXPECT_EQ(maxSafeForwardSpeed(lim.stop_dist, lim), 0.0);
  // the allowed speed always stops in time: v t + v^2 / 2a == room
  for (double c : {0.7, 1.0, 1.5, 3.0}) {
    const double v = maxSafeForwardSpeed(c, lim);
    EXPECT_NEAR(v * lim.reaction_s + v * v / (2 * lim.brake_decel), c - lim.stop_dist, 1e-9);
  }
  EXPECT_LT(maxSafeForwardSpeed(1.0, lim), maxSafeForwardSpeed(1.5, lim));   // closer = slower
  std::string why;
  Cmd c = filterCommand({0.8, 0.0, 0.0, 0.0}, {0, 0, 1.2, 0, 1.0}, lim, why);
  EXPECT_NEAR(c.forward, maxSafeForwardSpeed(1.0, lim), 1e-12);
  EXPECT_LT(c.forward, 0.8);
}

TEST(Safety, UnknownClearanceIsSlow)
{
  std::string why;
  Limits lim;
  Cmd c = filterCommand({0.6, 0.0, 0.0, 0.0}, {0, 0, 1.2, 0, -1.0}, lim, why);
  EXPECT_NEAR(c.forward, lim.slow_speed, 1e-12);
}

TEST(Safety, FrontClearanceWindow)
{
  std::vector<float> img(100 * 80, 5.0f);              // window: cols 22..76, rows 30..49
  for (int r = 35; r < 45; ++r) {
    for (int c = 45; c < 55; ++c) {
      img[r * 100 + c] = 0.8f;                         // an object: 100 pixels in the centre
    }
  }
  img[5 * 100 + 5] = 0.1f;                             // corner: outside the window, ignored
  EXPECT_NEAR(frontClearance(img.data(), 100, 80), 0.8, 1e-6);

  img[40 * 100 + 30] = 0.2f;                           // one bad stereo match: ignored (percentile)
  EXPECT_NEAR(frontClearance(img.data(), 100, 80), 0.8, 1e-6);

  std::vector<float> holes(100 * 80, 0.0f);            // blank wall: stereo found nothing
  EXPECT_LT(frontClearance(holes.data(), 100, 80), 0.0);
}

// ------------------------------------------------------------------ corridor
namespace
{
constexpr int W = 640, H = 480;
const Intrinsics K{320.0, 320.0, 320.0, 240.0};       // the sim camera: 90 deg hfov

// Fill a box (in camera coordinates, at depth z) into the depth image.
void paintBox(std::vector<float> & img, double x0, double x1, double y0, double y1, double z)
{
  for (int v = 0; v < H; ++v) {
    for (int u = 0; u < W; ++u) {
      const double X = (u - K.cx) * z / K.fx, Y = (v - K.cy) * z / K.fy;
      if (X >= x0 && X <= x1 && Y >= y0 && Y <= y1) {
        img[static_cast<size_t>(v) * W + u] = static_cast<float>(z);
      }
    }
  }
}
}  // namespace

TEST(Corridor, FreeAndWall)
{
  Corridor c;
  std::vector<float> far(W * H, 8.0f);                 // everything beyond max_range
  EXPECT_NEAR(corridorClearance(far.data(), W, H, K, c), c.max_range, 1e-9);
  std::vector<float> wall(W * H, 1.3f);                // wall 1.3 m ahead
  EXPECT_NEAR(corridorClearance(wall.data(), W, H, K, c), 1.3, 1e-6);
}

TEST(Corridor, OffCentreLowObstacleInPath)
{
  // A thin object 0.30 m right of the axis and below it, at 0.7 m: the rotor would hit it.
  // In the image it is at u ~ 457, v ~ 263..354: outside the old 25 % row window (rows 180..300
  // only partly), the corridor finds it.
  Corridor c;
  std::vector<float> img(W * H, 8.0f);
  paintBox(img, 0.27, 0.33, 0.05, 0.25, 0.7);
  EXPECT_NEAR(corridorClearance(img.data(), W, H, K, c), 0.7, 1e-5);
}

TEST(Corridor, DoorFrameBesideThePathIsIgnored)
{
  // Door frame edges 0.5 m left and right at 2 m: outside the 0.40 m half-width, the drone fits.
  Corridor c;
  std::vector<float> img(W * H, 8.0f);
  paintBox(img, -0.7, -0.5, -1.0, 1.0, 2.0);
  paintBox(img, 0.5, 0.7, -1.0, 1.0, 2.0);
  EXPECT_NEAR(corridorClearance(img.data(), W, H, K, c), c.max_range, 1e-9);
}

TEST(Corridor, FloorBelowIsIgnored)
{
  Corridor c;
  std::vector<float> img(W * H, 8.0f);
  paintBox(img, -2.0, 2.0, 1.0, 1.3, 1.5);             // surface 1 m below the camera, ahead
  EXPECT_NEAR(corridorClearance(img.data(), W, H, K, c), c.max_range, 1e-9);
}

TEST(Corridor, FewOutliersIgnoredHolesUnknown)
{
  Corridor c;
  std::vector<float> img(W * H, 8.0f);
  for (int i = 0; i < 5; ++i) {
    img[static_cast<size_t>(240) * W + 320 + 2 * i] = 0.3f;   // 5 bad matches (stride 2 sees them)
  }
  EXPECT_NEAR(corridorClearance(img.data(), W, H, K, c), c.max_range, 1e-9);

  std::vector<float> holes(W * H, 0.0f);               // too close / blank: stereo found nothing
  EXPECT_LT(corridorClearance(holes.data(), W, H, K, c), 0.0);
}

// ------------------------------------------------------------------ memory
TEST(Memory, DeadReckoning)
{
  const Measurement m{1.0, 0.0, 0.0, 0.0};             // 1 m free, facing +x, at the origin
  EXPECT_NEAR(deadReckonedClearance(m, 0.3, 0.0, 0.0), 0.7, 1e-12);   // flew 0.3 m closer
  EXPECT_NEAR(deadReckonedClearance(m, 0.3, 0.5, 0.0), 0.7, 1e-12);   // sideways does not count
  EXPECT_NEAR(deadReckonedClearance(m, 1.5, 0.0, 0.0), 0.0, 1e-12);   // never negative
  EXPECT_LT(deadReckonedClearance(m, 0.0, 0.0, 1.0), 0.0);           // turned away: not valid
  EXPECT_LT(deadReckonedClearance({-1.0, 0, 0, 0}, 0.0, 0.0, 0.0), 0.0);   // unknown stays unknown
}
