#include "drone_mapping/grid_map.hpp"

#include <algorithm>
#include <cmath>

namespace drone_mapping
{

GridMap::GridMap(const GridConfig & cfg)
: cfg_(cfg),
  log_odds_(static_cast<size_t>(cfg.width) * cfg.height, 0.0f),   // 0 = p 0.5 = unknown
  observed_(static_cast<size_t>(cfg.width) * cfg.height, 0)
{
}

std::optional<Cell> GridMap::worldToCell(double x, double y) const
{
  const int gx = static_cast<int>(std::floor((x - cfg_.origin_x) / cfg_.resolution));
  const int gy = static_cast<int>(std::floor((y - cfg_.origin_y) / cfg_.resolution));
  if (!inBounds(gx, gy)) {
    return std::nullopt;
  }
  return Cell{gx, gy};
}

bool GridMap::inBounds(int gx, int gy) const
{
  return gx >= 0 && gy >= 0 && gx < cfg_.width && gy < cfg_.height;
}

std::vector<Cell> GridMap::lineCells(Cell a, Cell b)
{
  std::vector<Cell> cells;
  // TODO (yours): Bresenham's line algorithm.
  //   dx = |b.x - a.x|,  dy = -|b.y - a.y|,  sx = (a.x < b.x) ? 1 : -1,  sy likewise
  //   err = dx + dy
  //   loop: push (x, y); stop if (x, y) == b
  //         e2 = 2 * err
  //         if e2 >= dy: err += dy; x += sx
  //         if e2 <= dx: err += dx; y += sy
  // Must work in all 8 directions and for a == b (one cell).
  (void)a;
  (void)b;
  return cells;
}

void GridMap::updateRay(double x0, double y0, double x1, double y1, bool hit)
{
  // TODO (yours):
  //   1. Convert both ends to cells WITHOUT the bounds check (the sensor or the point may lie
  //      outside the map; you still want the part of the ray that is inside).
  //      Hint: same floor() formula as worldToCell.
  //   2. cells = lineCells(start, end)
  //   3. for every cell except the last: if inBounds -> addLogOdds(gx, gy, cfg_.l_miss)
  //   4. last cell: if inBounds -> addLogOdds(..., hit ? cfg_.l_hit : cfg_.l_miss)
  (void)x0;
  (void)y0;
  (void)x1;
  (void)y1;
  (void)hit;
}

void GridMap::addLogOdds(int gx, int gy, float delta)
{
  const int i = index(gx, gy);
  log_odds_[i] = std::clamp(log_odds_[i] + delta, cfg_.l_min, cfg_.l_max);
  observed_[i] = 1;
}

float GridMap::logOdds(int gx, int gy) const {return log_odds_[index(gx, gy)];}

double GridMap::probability(int gx, int gy) const
{
  return 1.0 - 1.0 / (1.0 + std::exp(static_cast<double>(logOdds(gx, gy))));
}

bool GridMap::observed(int gx, int gy) const {return observed_[index(gx, gy)] != 0;}

std::vector<int8_t> GridMap::toOccupancy() const
{
  std::vector<int8_t> out(log_odds_.size(), -1);
  for (size_t i = 0; i < log_odds_.size(); ++i) {
    if (!observed_[i]) {
      continue;                                    // never seen -> unknown (-1)
    }
    if (log_odds_[i] > cfg_.occ_threshold) {
      out[i] = 100;
    } else if (log_odds_[i] < cfg_.free_threshold) {
      out[i] = 0;
    }                                              // in between: not sure yet -> stays -1
  }
  return out;
}

std::vector<int8_t> GridMap::inflated(double radius_m) const
{
  std::vector<int8_t> out = toOccupancy();
  // TODO (yours):
  //   r = ceil(radius_m / resolution) cells.
  //   Precompute the disc: all (dx, dy) with dx*dx + dy*dy <= r*r.
  //   For every cell that is 100 in toOccupancy(): set every in-bounds cell (x+dx, y+dy) of `out` to 100.
  //   Read from the ORIGINAL occupancy, write into `out` (otherwise obstacles keep growing).
  (void)radius_m;
  return out;
}

}  // namespace drone_mapping
