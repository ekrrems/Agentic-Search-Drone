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
