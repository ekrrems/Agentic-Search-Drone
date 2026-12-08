// Exploration core: 2D occupancy grid from depth rays, cost map, Dijkstra/A*, frontiers.
// Plain C++17, no ROS: the node (explore_node.cpp) only feeds it and publishes the results.
//
//   occupancy grid   log-odds per cell, updated along depth rays (Bresenham). Only the height band
//                    the drone flies in counts: a ray that hits the floor clears the cells it crosses
//                    inside the band, but marks nothing occupied.
//   cost map         occupied cells grown by the drone radius ("blocked"), plus a clearance cost that
//                    keeps paths in the middle of doorways and corridors.
//   search           Dijkstra (all distances from the drone, for frontier scoring) or A* (one goal).
//   frontiers        free cells next to unknown cells, clustered: where the unexplored space starts.
#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace drone_explore
{

enum class CellState : std::uint8_t {Unknown, Free, Occupied};

struct GridParams
{
  double res = 0.10;                       // m per cell
  double x_min = -10.5, x_max = 10.5;      // m, house frame
  double y_min = -6.5, y_max = 6.5;
  double l_free = -0.4;                    // log-odds added to a cell a ray passes through (p 0.4)
  double l_occ = 0.85;                     // ... and to the cell it ends in (p 0.7)
  double l_min = -2.0, l_max = 3.5;        // clamping: lets cells change their mind (doors)
  double free_thr = -0.5, occ_thr = 0.5;   // classification thresholds
  double band_lo = 0.8, band_hi = 1.8;     // heights (m) that matter for flying at ~1.2 m
  double max_range = 4.0;                  // m, horizontal: farther depth is clipped, no hit
  // A cell hit this many times stays occupied, whatever rays pass through it later (0 = off).
  // Thin obstacles (lattice doors, chair legs, plant stems) are hit by a few rays and missed by many
  // that pass through the gaps: without this they would be erased and planned through.
  int sticky_hits = 3;
};

class OccupancyGrid
{
public:
  explicit OccupancyGrid(const GridParams & p = GridParams{});

  int width() const {return w_;}
  int height() const {return h_;}
  int size() const {return w_ * h_;}
  const GridParams & params() const {return p_;}
  bool inside(int ix, int iy) const {return ix >= 0 && iy >= 0 && ix < w_ && iy < h_;}
  int index(int ix, int iy) const {return iy * w_ + ix;}
  int ix(int i) const {return i % w_;}
  int iy(int i) const {return i / w_;}
  bool worldToCell(double x, double y, int & ix, int & iy) const;
  int worldToIndex(double x, double y) const;               // -1 if outside
  void cellCenter(int i, double & x, double & y) const;

  // One depth measurement: ray from the camera (ox, oy, oz) to the point (px, py, pz), house frame.
  void integrateRay(double ox, double oy, double oz, double px, double py, double pz);
  // The drone is here, so its footprint is free (also bootstraps the map at the start).
  void markFreeDisk(double x, double y, double radius);

  CellState state(int i) const;
  float logOdds(int i) const {return l_[i];}
  void setLogOdds(int i, float l) {l_[i] = l;}             // tests / loading a map
  int countState(CellState s) const;

private:
  void add(int i, double dl);
  GridParams p_;
  int w_, h_;
  std::vector<float> l_;
  std::vector<std::uint8_t> hits_;
};

// Bresenham: all cells on the line from (x0, y0) to (x1, y1), both ends included.
std::vector<std::pair<int, int>> lineCells(int x0, int y0, int x1, int y1);

struct PlanParams
{
  double robot_radius = 0.38;   // m: rotor tips 0.31 + margin. Cells closer to an obstacle are blocked
  double clear_pref = 0.8;      // m: closer than this to an obstacle costs extra ...
  double clear_weight = 3.0;    // ... up to (1 + clear_weight) x the distance
  double unknown_cost = 2.0;    // unknown cells: allowed but more expensive (optimistic planning)
  bool allow_unknown = true;
  double los_clearance = 0.50;  // path shortening: straight segments keep at least this clearance
};

class CostMap
{
public:
  CostMap(const OccupancyGrid & g, const PlanParams & p);
  const OccupancyGrid & grid() const {return g_;}
  const PlanParams & params() const {return p_;}
  bool blocked(int i) const {return blocked_[i] != 0;}
  float clearance(int i) const {return clr_[i];}           // m to the nearest occupied cell (cap 5 m)
  bool traversable(int i) const;
  double costFactor(int i) const;                           // multiplier on the metres flown through i
  int nearestTraversable(int i, double max_dist) const;     // BFS; -1 if none

private:
  const OccupancyGrid & g_;
  PlanParams p_;
  std::vector<std::uint8_t> blocked_;
  std::vector<float> clr_;
};

constexpr double kInf = 1e18;

struct SearchResult
{
  std::vector<double> dist;     // cost-weighted path length from the start (kInf = unreachable)
  std::vector<int> parent;
  int start = -1;
};

// goal < 0: full Dijkstra (every cell). goal >= 0: A* (stops at the goal, Euclidean heuristic).
SearchResult search(const CostMap & cm, int start, int goal = -1);
std::vector<int> extractPath(const SearchResult & r, int goal);   // start ... goal, empty if none

// Keep only the corners: drop cells a straight line can skip with enough clearance.
std::vector<std::pair<double, double>> simplifyPath(const CostMap & cm, const std::vector<int> & cells);

struct Plan
{
  bool ok = false;
  std::vector<std::pair<double, double>> points;   // start, corners, goal (house frame)
  double length = 0.0;                             // m, along the points
  const char * message = "";
};

// Start -> goal on the cost map. A start inside the inflated zone (drone close to a wall) is moved
// to the nearest free cell first; a goal inside it is moved up to goal_snap m.
Plan planPath(const CostMap & cm, double sx, double sy, double gx, double gy, double goal_snap = 1.0);

struct Frontier
{
  // Goal point: a reachable cell near the cluster's centre, but at least `standoff` m away from
  // unknown space. The frontier itself is right at the edge of the unknown, where unseen obstacles
  // may be: the drone looks into the unknown from a known-free spot instead of flying into it.
  double x = 0, y = 0;
  int cells = 0;
  double size_m = 0;            // cells * res: length of the edge to unknown space
  double distance = 0;          // path cost from the drone
  double score = 0;             // size_m / (distance + 1): big and close first
};

// From a full Dijkstra result (start = the drone). Sorted by score, best first.
std::vector<Frontier> findFrontiers(const CostMap & cm, const SearchResult & from_drone, int min_cells = 5,
  double standoff = 0.6);

}  // namespace drone_explore
