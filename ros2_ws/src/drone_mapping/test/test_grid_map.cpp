// Run:  colcon test --packages-select drone_mapping && colcon test-result --verbose
#include <gtest/gtest.h>

#include <cmath>

#include "drone_mapping/grid_map.hpp"

using drone_mapping::Cell;
using drone_mapping::GridConfig;
using drone_mapping::GridMap;

static GridConfig small()
{
  GridConfig c;
  c.resolution = 0.1;
  c.origin_x = 0.0;
  c.origin_y = 0.0;
  c.width = 50;     // 5 m x 5 m
  c.height = 50;
  return c;
}

TEST(GridMap, WorldToCell)
{
  GridMap g(small());
  auto c = g.worldToCell(0.25, 1.01);
  ASSERT_TRUE(c.has_value());
  EXPECT_EQ(c->x, 2);
  EXPECT_EQ(c->y, 10);
  EXPECT_FALSE(g.worldToCell(-0.01, 1.0).has_value());   // left of the map
  EXPECT_FALSE(g.worldToCell(5.0, 1.0).has_value());     // exactly at the right edge = outside
}

TEST(GridMap, LineCellsHorizontal)
{
  auto cells = GridMap::lineCells({0, 0}, {4, 0});
  ASSERT_EQ(cells.size(), 5u);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(cells[i], (Cell{i, 0}));
  }
}

TEST(GridMap, LineCellsAllDirectionsEndpoints)
{
  const Cell a{10, 10};
  for (Cell b : {Cell{15, 12}, Cell{5, 12}, Cell{10, 3}, Cell{3, 3}, Cell{17, 10}, Cell{10, 10}}) {
    auto cells = GridMap::lineCells(a, b);
    ASSERT_FALSE(cells.empty());
    EXPECT_EQ(cells.front(), a);
    EXPECT_EQ(cells.back(), b);
    const int expected = std::max(std::abs(b.x - a.x), std::abs(b.y - a.y)) + 1;
    EXPECT_EQ(static_cast<int>(cells.size()), expected);        // one cell per step, no gaps
    for (size_t i = 1; i < cells.size(); ++i) {                 // neighbours touch (8-connected)
      EXPECT_LE(std::abs(cells[i].x - cells[i - 1].x), 1);
      EXPECT_LE(std::abs(cells[i].y - cells[i - 1].y), 1);
    }
  }
}

TEST(GridMap, RayFreesThenHits)
{
  GridMap g(small());
  g.updateRay(0.05, 0.05, 1.05, 0.05, true);    // cells 0..10 in row 0
  for (int x = 0; x < 10; ++x) {
    EXPECT_FLOAT_EQ(g.logOdds(x, 0), small().l_miss) << "x=" << x;
  }
  EXPECT_FLOAT_EQ(g.logOdds(10, 0), small().l_hit);
  EXPECT_FALSE(g.observed(11, 0));
  EXPECT_FALSE(g.observed(5, 1));
}

TEST(GridMap, RepeatedHitsClampAndPublish)
{
  GridMap g(small());
  for (int i = 0; i < 20; ++i) {
    g.updateRay(0.05, 0.05, 1.05, 0.05, true);
  }
  EXPECT_FLOAT_EQ(g.logOdds(10, 0), small().l_max);            // clamped
  EXPECT_NEAR(g.probability(10, 0), 1.0 - 1.0 / (1.0 + std::exp(3.5)), 1e-6);
  auto occ = g.toOccupancy();
  EXPECT_EQ(occ[g.index(10, 0)], 100);
  EXPECT_EQ(occ[g.index(5, 0)], 0);
  EXPECT_EQ(occ[g.index(5, 5)], -1);                             // never seen
}

TEST(GridMap, RayStartingOutsideStillUpdatesInside)
{
  GridMap g(small());
  g.updateRay(-1.0, 0.05, 0.55, 0.05, true);    // sensor left of the map
  EXPECT_FLOAT_EQ(g.logOdds(5, 0), small().l_hit);
  EXPECT_FLOAT_EQ(g.logOdds(0, 0), small().l_miss);
}

TEST(GridMap, InflationMakesDisc)
{
  GridMap g(small());
  for (int i = 0; i < 3; ++i) {
    g.updateRay(1.25, 2.55, 2.55, 2.55, true);  // obstacle at cell (25, 25)
  }
  auto inf = g.inflated(0.3);                    // r = 3 cells
  EXPECT_EQ(inf[g.index(25, 25)], 100);
  EXPECT_EQ(inf[g.index(28, 25)], 100);          // distance 3: inside
  EXPECT_EQ(inf[g.index(25, 22)], 100);
  EXPECT_EQ(inf[g.index(27, 27)], 100);          // 2*2 + 2*2 = 8 <= 9
  EXPECT_NE(inf[g.index(28, 28)], 100);          // 9 + 9 = 18 > 9: outside
  EXPECT_NE(inf[g.index(29, 25)], 100);          // distance 4: outside
}
