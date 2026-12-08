// 2D occupancy grid with log-odds cells. Plain C++17, no ROS: testable on its own.
#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace drone_mapping
{

struct GridConfig
{
  double resolution = 0.10;      // metres per cell
  double origin_x = -11.0;       // world position of the corner of cell (0, 0)
  double origin_y = -7.0;
  int width = 220;               // cells in x  (220 * 0.10 = 22 m)
  int height = 140;              // cells in y  (140 * 0.10 = 14 m)
  float l_hit = 0.85f;           // log-odds added when a ray ENDS in a cell  (p = 0.70)
  float l_miss = -0.40f;         // log-odds added when a ray PASSES a cell   (p = 0.40)
  float l_min = -2.0f;           // clamp: p never below 0.12 ...
  float l_max = 3.5f;            // ... or above 0.97, so cells can still change
  float occ_threshold = 0.5f;    // log-odds above -> occupied (p > 0.62)
  float free_threshold = -0.5f;  // log-odds below -> free     (p < 0.38)
};

struct Cell
{
  int x;
  int y;
  bool operator==(const Cell & o) const {return x == o.x && y == o.y;}
};

class GridMap
{
public:
  explicit GridMap(const GridConfig & cfg);

  // World coordinates (m) -> cell indices. std::nullopt if the point is outside the map.
  std::optional<Cell> worldToCell(double x, double y) const;
  bool inBounds(int gx, int gy) const;
  int index(int gx, int gy) const {return gy * cfg_.width + gx;}   // row-major, like OccupancyGrid

  // All cells on the straight line from a to b, both ends included, in order from a to b.
  // (Bresenham's line algorithm: integer steps only.)
  static std::vector<Cell> lineCells(Cell a, Cell b);

  // One depth measurement: a ray from the sensor (x0, y0) to a measured point (x1, y1).
  // Every cell the ray passes before the end gets l_miss (seen through = probably free).
  // The end cell gets l_hit if `hit` (an obstacle was measured there), otherwise l_miss.
  // Cells outside the map are skipped.
  void updateRay(double x0, double y0, double x1, double y1, bool hit);

  float logOdds(int gx, int gy) const;
  double probability(int gx, int gy) const;   // p = 1 - 1 / (1 + e^l)
  bool observed(int gx, int gy) const;        // was this cell ever updated?

  // nav_msgs/OccupancyGrid convention: -1 unknown, 0 free, 100 occupied (row-major).
  std::vector<int8_t> toOccupancy() const;

  // Same grid, but every occupied cell also marks all cells within radius_m as occupied.
  // Unknown cells stay unknown unless they are inside an obstacle's radius.
  std::vector<int8_t> inflated(double radius_m) const;

  const GridConfig & config() const {return cfg_;}

private:
  void addLogOdds(int gx, int gy, float delta);   // add, clamp, mark observed

  GridConfig cfg_;
  std::vector<float> log_odds_;
  std::vector<uint8_t> observed_;
};

}  // namespace drone_mapping
