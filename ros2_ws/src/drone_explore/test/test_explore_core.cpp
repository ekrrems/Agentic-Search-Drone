#include <gtest/gtest.h>

#include <cmath>

#include "drone_explore/explore_core.hpp"

using namespace drone_explore;

namespace
{
// 10 m x 6 m test house: two rooms split by a wall at x = 0 with a door (opening) between y0 and y1.
OccupancyGrid twoRooms(double door_y0, double door_y1)
{
  GridParams p;
  p.x_min = -5; p.x_max = 5; p.y_min = -3; p.y_max = 3;
  OccupancyGrid g(p);
  for (int i = 0; i < g.size(); ++i) {
    double x, y;
    g.cellCenter(i, x, y);
    const bool outer = x < -4.8 || x > 4.8 || y < -2.8 || y > 2.8;
    const bool wall = std::abs(x) < 0.1 && !(y > door_y0 && y < door_y1);
    g.setLogOdds(i, (outer || wall) ? 3.0f : -2.0f);
  }
  return g;
}
}  // namespace

TEST(Grid, Bresenham)
{
  const auto c = lineCells(0, 0, 4, 2);
  ASSERT_EQ(c.front(), std::make_pair(0, 0));
  ASSERT_EQ(c.back(), std::make_pair(4, 2));
  EXPECT_EQ(c.size(), 5u);                                   // one cell per step of the long axis
  EXPECT_EQ(lineCells(3, 3, 3, 3).size(), 1u);
  EXPECT_EQ(lineCells(5, 1, 0, 1).size(), 6u);
}

TEST(Grid, RayClearsAndHits)
{
  OccupancyGrid g;
  for (int k = 0; k < 3; ++k) {g.integrateRay(0, 0, 1.2, 2.0, 0, 1.2);}   // wall 2 m ahead, flight height
  EXPECT_EQ(g.state(g.worldToIndex(1.0, 0.05)), CellState::Free);
  EXPECT_EQ(g.state(g.worldToIndex(2.0, 0.05)), CellState::Occupied);
  EXPECT_EQ(g.state(g.worldToIndex(3.0, 0.05)), CellState::Unknown);   // behind the wall: never seen
}

TEST(Grid, FloorHitIsNotAnObstacle)
{
  OccupancyGrid g;
  for (int k = 0; k < 3; ++k) {g.integrateRay(0, 0, 1.2, 1.5, 0, 0.0);}   // looking down at the floor
  EXPECT_EQ(g.state(g.worldToIndex(1.5, 0.05)), CellState::Unknown);    // end: below the band
  EXPECT_EQ(g.state(g.worldToIndex(0.3, 0.05)), CellState::Free);       // start: ray still in the band
  EXPECT_EQ(g.countState(CellState::Occupied), 0);
}

TEST(Grid, FarRayIsClippedWithoutHit)
{
  OccupancyGrid g;
  for (int k = 0; k < 3; ++k) {g.integrateRay(0, 0, 1.2, 8.0, 0, 1.2);}
  EXPECT_EQ(g.state(g.worldToIndex(3.5, 0.05)), CellState::Free);
  EXPECT_EQ(g.state(g.worldToIndex(6.0, 0.05)), CellState::Unknown);
  EXPECT_EQ(g.countState(CellState::Occupied), 0);
}

TEST(Plan, GoesThroughTheDoor)
{
  const OccupancyGrid g = twoRooms(1.0, 2.0);                 // 1 m door near the top
  const CostMap cm(g, PlanParams{});
  const Plan p = planPath(cm, -3.0, -2.0, 3.0, -2.0);
  ASSERT_TRUE(p.ok) << p.message;
  bool through_door = false;
  for (const auto & [x, y] : p.points) {through_door |= std::abs(x) < 0.6 && y > 1.0 && y < 2.0;}
  EXPECT_TRUE(through_door);
  EXPECT_GT(p.length, 8.5);                                   // detour via the door (2 x 4.6 m), not 6 m straight
  EXPECT_LE(p.points.size(), 6u);                             // shortened to a few corners
  EXPECT_NEAR(p.points.back().first, 3.0, 1e-9);
}

TEST(Plan, DoorTooNarrowIsRefused)
{
  const OccupancyGrid g = twoRooms(1.0, 1.5);                 // 0.5 m: smaller than the drone
  PlanParams pp;
  pp.allow_unknown = false;
  const CostMap cm(g, pp);
  EXPECT_FALSE(planPath(cm, -3.0, -2.0, 3.0, -2.0).ok);
}

TEST(Plan, StartNextToWallAndGoalInWall)
{
  const OccupancyGrid g = twoRooms(1.0, 2.0);
  const CostMap cm(g, PlanParams{});
  const Plan p = planPath(cm, -0.25, -2.0, 0.0, -1.0);        // start 0.15 m from the wall, goal in it
  ASSERT_TRUE(p.ok) << p.message;
  EXPECT_GT(std::abs(p.points.back().first), 0.3);            // goal moved out of the wall
}

TEST(Plan, MiddleOfCorridorIsPreferred)
{
  // 2 m wide corridor: the path keeps away from the walls (clearance cost)
  GridParams gp;
  gp.x_min = -3; gp.x_max = 3; gp.y_min = -2; gp.y_max = 2;
  OccupancyGrid g(gp);
  for (int i = 0; i < g.size(); ++i) {
    double x, y;
    g.cellCenter(i, x, y);
    g.setLogOdds(i, std::abs(y) > 1.0 ? 3.0f : -2.0f);
  }
  const CostMap cm(g, PlanParams{});
  const auto cells = extractPath(search(cm, g.worldToIndex(-2.5, 0.55), g.worldToIndex(2.5, 0.55)), g.worldToIndex(2.5, 0.55));
  ASSERT_FALSE(cells.empty());
  double minc = 9;
  for (int c : cells) {minc = std::min<double>(minc, cm.clearance(c));}
  EXPECT_GE(minc, 0.4);
}

TEST(Frontier, FindsTheUnknownRoom)
{
  OccupancyGrid g = twoRooms(1.0, 2.0);
  for (int i = 0; i < g.size(); ++i) {                        // right room not seen yet
    double x, y;
    g.cellCenter(i, x, y);
    if (x > 0.15) {g.setLogOdds(i, 0.0f);}
  }
  const CostMap cm(g, PlanParams{});
  const SearchResult r = search(cm, g.worldToIndex(-3.0, -2.0));
  const auto fr = findFrontiers(cm, r);
  ASSERT_FALSE(fr.empty());
  EXPECT_LT(fr[0].x, -0.4);                                   // in front of the door, on the known side
  EXPECT_GT(fr[0].x, -1.6);
  EXPECT_GT(fr[0].y, 0.5);
  EXPECT_LT(fr[0].y, 2.5);
}

TEST(Frontier, NoneWhenEverythingIsKnown)
{
  const OccupancyGrid g = twoRooms(1.0, 2.0);
  const CostMap cm(g, PlanParams{});
  EXPECT_TRUE(findFrontiers(cm, search(cm, g.worldToIndex(-3.0, -2.0))).empty());
}

TEST(Grid, ThinObstacleIsNotErased)
{
  OccupancyGrid g;
  for (int k = 0; k < 3; ++k) {g.integrateRay(0, 0, 1.2, 2.0, 0, 1.2);}   // a thin bar hit 3 times
  for (int k = 0; k < 20; ++k) {g.integrateRay(0, 0, 1.2, 4.0, 0, 1.2);}  // many rays through a gap next to it
  EXPECT_EQ(g.state(g.worldToIndex(2.0, 0.05)), CellState::Occupied);
}
