#include <gtest/gtest.h>

#include <cmath>

#include "drone_skills/controller.hpp"

using namespace drone_skills;

TEST(Controller, WrapAngle)
{
  EXPECT_NEAR(wrapAngle(0.0), 0.0, 1e-12);
  EXPECT_NEAR(wrapAngle(3 * M_PI / 2), -M_PI / 2, 1e-12);
  EXPECT_NEAR(wrapAngle(-3 * M_PI / 2), M_PI / 2, 1e-12);
  EXPECT_NEAR(wrapAngle(M_PI), M_PI, 1e-12);
}

TEST(Controller, WorldToHeading)
{
  double f, l;
  worldToHeading(1.0, 0.0, M_PI / 2, f, l);   // facing +y, world velocity +x = to the right
  EXPECT_NEAR(f, 0.0, 1e-12);
  EXPECT_NEAR(l, -1.0, 1e-12);
}

TEST(Controller, FlyStraightWhenFacingGoal)
{
  GotoParams prm;
  Command c = gotoCommand({0, 0, 1.2, 0.0}, 5.0, 0.0, 1.2, std::nullopt, prm);
  EXPECT_NEAR(c.forward, prm.max_speed, 1e-9);   // far away: full speed
  EXPECT_NEAR(c.left, 0.0, 1e-9);
  EXPECT_NEAR(c.yaw_rate, 0.0, 1e-9);
  EXPECT_NEAR(c.up, 0.0, 1e-9);
}

TEST(Controller, TurnFirstWhenGoalBehind)
{
  GotoParams prm;
  Command c = gotoCommand({0, 0, 1.2, 0.0}, -5.0, 0.0, 1.2, std::nullopt, prm);
  EXPECT_NEAR(std::hypot(c.forward, c.left), 0.0, 1e-9);   // 180 deg off: no translation yet
  EXPECT_NEAR(std::abs(c.yaw_rate), prm.max_yaw_rate, 1e-9);
}

TEST(Controller, SlowsDownNearGoalAndClimbs)
{
  GotoParams prm;
  Command c = gotoCommand({0, 0, 1.0, 0.0}, 0.3, 0.0, 1.5, std::nullopt, prm);
  EXPECT_NEAR(c.forward, 0.3, 1e-9);     // kp * 0.3 m, below max_speed
  EXPECT_NEAR(c.up, 0.4, 1e-9);          // kp * 0.5 = 0.5, clamped to max_vz
}

TEST(Controller, Reached)
{
  GotoParams prm;
  EXPECT_TRUE(goalReached({1.0, 1.0, 1.2, 0.0}, 1.05, 1.0, 1.25, std::nullopt, prm));
  EXPECT_FALSE(goalReached({1.0, 1.0, 1.2, 0.0}, 1.5, 1.0, 1.2, std::nullopt, prm));
  EXPECT_FALSE(goalReached({1.0, 1.0, 1.2, 0.0}, 1.0, 1.0, 1.2, M_PI / 2, prm));   // wrong yaw
}

TEST(Controller, LookaheadFollowsTheCorner)
{
  // L-shaped path: east 3 m, then north 3 m
  const std::vector<PathPoint> path = {{0, 0}, {3, 0}, {3, 3}};
  std::size_t seg = 0;
  Lookahead la = lookaheadTarget(path, 1.0, 0.1, 0.7, seg);
  EXPECT_NEAR(la.x, 1.7, 1e-9);                    // 0.7 m ahead on the first leg
  EXPECT_NEAR(la.y, 0.0, 1e-9);
  EXPECT_NEAR(la.remaining, 5.0, 1e-9);
  EXPECT_FALSE(la.is_final);
  la = lookaheadTarget(path, 2.8, 0.0, 0.7, seg);   // near the corner: target already on the 2nd leg
  EXPECT_NEAR(la.x, 3.0, 1e-9);
  EXPECT_NEAR(la.y, 0.5, 1e-9);
  EXPECT_EQ(seg, 0u);
  la = lookaheadTarget(path, 3.0, 2.6, 0.7, seg);   // close to the end: the final point
  EXPECT_TRUE(la.is_final);
  EXPECT_NEAR(la.y, 3.0, 1e-9);
  EXPECT_EQ(seg, 1u);
  la = lookaheadTarget(path, 1.0, 0.0, 0.7, seg);   // never goes back to an earlier segment
  EXPECT_EQ(seg, 1u);
}
