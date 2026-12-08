#include "drone_explore/explore_core.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <queue>

namespace drone_explore
{

// ====================================================================== occupancy grid
OccupancyGrid::OccupancyGrid(const GridParams & p)
: p_(p),
  w_(static_cast<int>(std::ceil((p.x_max - p.x_min) / p.res))),
  h_(static_cast<int>(std::ceil((p.y_max - p.y_min) / p.res))),
  l_(static_cast<size_t>(w_) * h_, 0.0f),
  hits_(static_cast<size_t>(w_) * h_, 0)
{
}

bool OccupancyGrid::worldToCell(double x, double y, int & cx, int & cy) const
{
  cx = static_cast<int>(std::floor((x - p_.x_min) / p_.res));
  cy = static_cast<int>(std::floor((y - p_.y_min) / p_.res));
  return inside(cx, cy);
}

int OccupancyGrid::worldToIndex(double x, double y) const
{
  int cx, cy;
  return worldToCell(x, y, cx, cy) ? index(cx, cy) : -1;
}

void OccupancyGrid::cellCenter(int i, double & x, double & y) const
{
  x = p_.x_min + (ix(i) + 0.5) * p_.res;
  y = p_.y_min + (iy(i) + 0.5) * p_.res;
}

void OccupancyGrid::add(int i, double dl)
{
  l_[i] = static_cast<float>(std::clamp(l_[i] + dl, p_.l_min, p_.l_max));
}

CellState OccupancyGrid::state(int i) const
{
  if (l_[i] > p_.occ_thr) {return CellState::Occupied;}
  if (p_.sticky_hits > 0 && hits_[i] >= p_.sticky_hits) {return CellState::Occupied;}
  if (l_[i] < p_.free_thr) {return CellState::Free;}
  return CellState::Unknown;
}

int OccupancyGrid::countState(CellState s) const
{
  int n = 0;
  for (int i = 0; i < size(); ++i) {n += state(i) == s;}
  return n;
}

std::vector<std::pair<int, int>> lineCells(int x0, int y0, int x1, int y1)
{
  std::vector<std::pair<int, int>> out;
  const int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
  const int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  out.reserve(static_cast<size_t>(std::max(dx, -dy)) + 1);
  while (true) {
    out.emplace_back(x0, y0);
    if (x0 == x1 && y0 == y1) {break;}
    const int e2 = 2 * err;
    if (e2 >= dy) {err += dy; x0 += sx;}
    if (e2 <= dx) {err += dx; y0 += sy;}
  }
  return out;
}

void OccupancyGrid::integrateRay(double ox, double oy, double oz, double px, double py, double pz)
{
  const double dx = px - ox, dy = py - oy;
  const double L = std::hypot(dx, dy);           // horizontal length of the measured ray
  if (L < 1e-3) {return;}
  bool hit = true;
  double ex = px, ey = py, Lc = L;
  if (L > p_.max_range) {                       // too far to trust: clear the first part only
    Lc = p_.max_range;
    ex = ox + dx * Lc / L;
    ey = oy + dy * Lc / L;
    hit = false;
  }
  if (pz < p_.band_lo || pz > p_.band_hi) {hit = false;}   // floor / ceiling: not an obstacle
  int x0, y0, x1, y1;
  worldToCell(ox, oy, x0, y0);
  worldToCell(ex, ey, x1, y1);
  const auto cells = lineCells(x0, y0, x1, y1);
  for (size_t k = 0; k < cells.size(); ++k) {
    const auto [cx, cy] = cells[k];
    if (!inside(cx, cy)) {continue;}
    const int i = index(cx, cy);
    const bool last = k + 1 == cells.size();
    if (last && hit) {
      add(i, p_.l_occ);
      if (hits_[i] < 255) {++hits_[i];}
      continue;
    }
    // height of the ray where it crosses this cell: only cells inside the band are cleared
    double cxw, cyw;
    cellCenter(i, cxw, cyw);
    const double t = std::min(1.0, std::hypot(cxw - ox, cyw - oy) / L);
    const double z = oz + (pz - oz) * t;
    if (z >= p_.band_lo && z <= p_.band_hi) {add(i, p_.l_free);}
  }
}

void OccupancyGrid::markFreeDisk(double x, double y, double r)
{
  int cx, cy;
  worldToCell(x, y, cx, cy);
  const int n = static_cast<int>(std::ceil(r / p_.res));
  for (int j = -n; j <= n; ++j) {
    for (int i = -n; i <= n; ++i) {
      if (inside(cx + i, cy + j) && std::hypot(i, j) * p_.res <= r) {
        const int k = index(cx + i, cy + j);
        l_[k] = static_cast<float>(std::min<double>(l_[k], p_.l_min));
        hits_[k] = 0;                                 // the drone is here: nothing solid
      }
    }
  }
}

// ====================================================================== cost map
namespace
{
constexpr int kDX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
constexpr int kDY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
constexpr double kStep[8] = {1, 1, 1, 1, M_SQRT2, M_SQRT2, M_SQRT2, M_SQRT2};
}  // namespace

CostMap::CostMap(const OccupancyGrid & g, const PlanParams & p)
: g_(g), p_(p), blocked_(static_cast<size_t>(g.size()), 0), clr_(static_cast<size_t>(g.size()), 5.0f)
{
  // Distance to the nearest occupied cell: multi-source Dijkstra (chamfer 1 / sqrt2), capped at 5 m.
  using QE = std::pair<float, int>;
  std::priority_queue<QE, std::vector<QE>, std::greater<QE>> q;
  for (int i = 0; i < g.size(); ++i) {
    if (g.state(i) == CellState::Occupied) {
      clr_[i] = 0.0f;
      q.emplace(0.0f, i);
    }
  }
  const float res = static_cast<float>(g.params().res);
  while (!q.empty()) {
    const auto [d, i] = q.top();
    q.pop();
    if (d > clr_[i]) {continue;}
    for (int k = 0; k < 8; ++k) {
      const int nx = g.ix(i) + kDX[k], ny = g.iy(i) + kDY[k];
      if (!g.inside(nx, ny)) {continue;}
      const int n = g.index(nx, ny);
      const float nd = d + res * static_cast<float>(kStep[k]);
      if (nd < clr_[n]) {
        clr_[n] = nd;
        q.emplace(nd, n);
      }
    }
  }
  for (int i = 0; i < g.size(); ++i) {
    blocked_[i] = clr_[i] < p.robot_radius ? 1 : 0;
  }
}

bool CostMap::traversable(int i) const
{
  if (blocked_[i]) {return false;}
  return p_.allow_unknown || g_.state(i) == CellState::Free;
}

double CostMap::costFactor(int i) const
{
  double f = 1.0;
  if (clr_[i] < p_.clear_pref) {f += p_.clear_weight * (p_.clear_pref - clr_[i]) / p_.clear_pref;}
  if (g_.state(i) == CellState::Unknown) {f *= p_.unknown_cost;}
  return f;
}

int CostMap::nearestTraversable(int start, double max_dist) const
{
  if (start < 0) {return -1;}
  if (traversable(start)) {return start;}
  const int maxc = static_cast<int>(std::ceil(max_dist / g_.params().res));
  std::vector<std::uint8_t> seen(static_cast<size_t>(g_.size()), 0);
  std::queue<int> q;
  q.push(start);
  seen[start] = 1;
  const int sx = g_.ix(start), sy = g_.iy(start);
  while (!q.empty()) {
    const int i = q.front();
    q.pop();
    if (traversable(i)) {return i;}
    for (int k = 0; k < 4; ++k) {
      const int nx = g_.ix(i) + kDX[k], ny = g_.iy(i) + kDY[k];
      if (!g_.inside(nx, ny) || std::abs(nx - sx) > maxc || std::abs(ny - sy) > maxc) {continue;}
      const int n = g_.index(nx, ny);
      if (!seen[n]) {
        seen[n] = 1;
        q.push(n);
      }
    }
  }
  return -1;
}

// ====================================================================== search
SearchResult search(const CostMap & cm, int start, int goal)
{
  const OccupancyGrid & g = cm.grid();
  const double res = g.params().res;
  SearchResult r;
  r.start = start;
  r.dist.assign(static_cast<size_t>(g.size()), kInf);
  r.parent.assign(static_cast<size_t>(g.size()), -1);
  if (start < 0) {return r;}
  double gx = 0, gy = 0;
  if (goal >= 0) {g.cellCenter(goal, gx, gy);}
  auto h = [&](int i) {
      if (goal < 0) {return 0.0;}
      double x, y;
      g.cellCenter(i, x, y);
      return std::hypot(x - gx, y - gy);            // admissible: every cost factor is >= 1
    };
  using QE = std::pair<double, int>;
  std::priority_queue<QE, std::vector<QE>, std::greater<QE>> q;
  r.dist[start] = 0.0;
  q.emplace(h(start), start);
  std::vector<std::uint8_t> closed(static_cast<size_t>(g.size()), 0);
  while (!q.empty()) {
    const int i = q.top().second;
    q.pop();
    if (closed[i]) {continue;}
    closed[i] = 1;
    if (i == goal) {break;}
    for (int k = 0; k < 8; ++k) {
      const int nx = g.ix(i) + kDX[k], ny = g.iy(i) + kDY[k];
      if (!g.inside(nx, ny)) {continue;}
      const int n = g.index(nx, ny);
      if (closed[n] || !cm.traversable(n)) {continue;}
      if (k >= 4) {                                  // no diagonal squeeze between two blocked cells
        if (!cm.traversable(g.index(g.ix(i) + kDX[k], g.iy(i))) ||
          !cm.traversable(g.index(g.ix(i), g.iy(i) + kDY[k]))) {continue;}
      }
      const double nd = r.dist[i] + kStep[k] * res * cm.costFactor(n);
      if (nd < r.dist[n]) {
        r.dist[n] = nd;
        r.parent[n] = i;
        q.emplace(nd + h(n), n);
      }
    }
  }
  return r;
}

std::vector<int> extractPath(const SearchResult & r, int goal)
{
  std::vector<int> p;
  if (goal < 0 || r.dist[goal] >= kInf) {return p;}
  for (int i = goal; i != -1; i = r.parent[i]) {p.push_back(i);}
  std::reverse(p.begin(), p.end());
  return p;
}

namespace
{
bool lineClear(const CostMap & cm, int a, int b)
{
  const OccupancyGrid & g = cm.grid();
  for (const auto & [cx, cy] : lineCells(g.ix(a), g.iy(a), g.ix(b), g.iy(b))) {
    const int i = g.index(cx, cy);
    if (!cm.traversable(i) || cm.clearance(i) < cm.params().los_clearance) {return false;}
  }
  return true;
}
}  // namespace

std::vector<std::pair<double, double>> simplifyPath(const CostMap & cm, const std::vector<int> & cells)
{
  std::vector<std::pair<double, double>> out;
  if (cells.empty()) {return out;}
  const OccupancyGrid & g = cm.grid();
  auto push = [&](int i) {
      double x, y;
      g.cellCenter(i, x, y);
      out.emplace_back(x, y);
    };
  size_t a = 0;
  push(cells[0]);
  while (a + 1 < cells.size()) {
    size_t b = a + 1;                                // always progress at least one cell
    for (size_t j = cells.size() - 1; j > a + 1; --j) {
      if (lineClear(cm, cells[a], cells[j])) {b = j; break;}
    }
    push(cells[b]);
    a = b;
  }
  return out;
}

Plan planPath(const CostMap & cm, double sx, double sy, double gx, double gy, double goal_snap)
{
  Plan p;
  const OccupancyGrid & g = cm.grid();
  const int s0 = g.worldToIndex(sx, sy), g0 = g.worldToIndex(gx, gy);
  if (s0 < 0 || g0 < 0) {p.message = "start or goal outside the map"; return p;}
  const int s = cm.nearestTraversable(s0, 1.5);
  if (s < 0) {p.message = "the drone is boxed in by obstacles"; return p;}
  const int t = cm.nearestTraversable(g0, goal_snap);
  if (t < 0) {p.message = "the goal is inside an obstacle"; return p;}
  const SearchResult r = search(cm, s, t);
  const auto cells = extractPath(r, t);
  if (cells.empty()) {p.message = "no path to the goal"; return p;}
  p.points.emplace_back(sx, sy);
  auto corners = simplifyPath(cm, cells);
  // keep the exact goal if it was free, else the snapped cell
  if (t == g0) {corners.back() = {gx, gy};}
  for (size_t k = 1; k < corners.size(); ++k) {p.points.push_back(corners[k]);}
  if (p.points.size() == 1) {p.points.emplace_back(gx, gy);}
  for (size_t k = 1; k < p.points.size(); ++k) {
    p.length += std::hypot(p.points[k].first - p.points[k - 1].first, p.points[k].second - p.points[k - 1].second);
  }
  p.ok = true;
  p.message = t == g0 ? "ok" : "ok (goal moved out of an obstacle)";
  return p;
}

// ====================================================================== frontiers
std::vector<Frontier> findFrontiers(const CostMap & cm, const SearchResult & r, int min_cells, double standoff)
{
  const OccupancyGrid & g = cm.grid();
  const int N = g.size();
  const double res = g.params().res;
  std::vector<std::uint8_t> is_f(static_cast<size_t>(N), 0);
  for (int i = 0; i < N; ++i) {
    if (g.state(i) != CellState::Free) {continue;}
    for (int k = 0; k < 4; ++k) {
      const int nx = g.ix(i) + kDX[k], ny = g.iy(i) + kDY[k];
      if (g.inside(nx, ny) && g.state(g.index(nx, ny)) == CellState::Unknown) {is_f[i] = 1; break;}
    }
  }
  // distance of every cell to the nearest unknown cell (chamfer, capped at 2 m)
  std::vector<float> du(static_cast<size_t>(N), 2.0f);
  {
    using QE = std::pair<float, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> q;
    for (int i = 0; i < N; ++i) {
      if (g.state(i) == CellState::Unknown) {du[i] = 0.0f; q.emplace(0.0f, i);}
    }
    while (!q.empty()) {
      const auto [d, i] = q.top();
      q.pop();
      if (d > du[i]) {continue;}
      for (int k = 0; k < 8; ++k) {
        const int nx = g.ix(i) + kDX[k], ny = g.iy(i) + kDY[k];
        if (!g.inside(nx, ny)) {continue;}
        const int n = g.index(nx, ny);
        const float nd = d + static_cast<float>(res * kStep[k]);
        if (nd < du[n]) {du[n] = nd; q.emplace(nd, n);}
      }
    }
  }
  std::vector<Frontier> out;
  std::vector<std::uint8_t> done(static_cast<size_t>(N), 0);
  for (int i = 0; i < N; ++i) {
    if (!is_f[i] || done[i]) {continue;}
    std::vector<int> cluster;                         // BFS over 8-connected frontier cells
    std::queue<int> q;
    q.push(i);
    done[i] = 1;
    while (!q.empty()) {
      const int c = q.front();
      q.pop();
      cluster.push_back(c);
      for (int k = 0; k < 8; ++k) {
        const int nx = g.ix(c) + kDX[k], ny = g.iy(c) + kDY[k];
        if (!g.inside(nx, ny)) {continue;}
        const int n = g.index(nx, ny);
        if (is_f[n] && !done[n]) {done[n] = 1; q.push(n);}
      }
    }
    if (static_cast<int>(cluster.size()) < min_cells) {continue;}
    // Long frontiers (the edge of a big room seen from far away) are split into ~2 m pieces, so each
    // piece gets its own goal near its own part of the edge (a single centre would sit far inside).
    std::map<std::pair<int, int>, std::vector<int>> pieces;
    for (int c : cluster) {
      double x, y;
      g.cellCenter(c, x, y);
      pieces[{static_cast<int>(std::floor(x / 2.0)), static_cast<int>(std::floor(y / 2.0))}].push_back(c);
    }
    for (const auto & [key, piece] : pieces) {
    if (static_cast<int>(piece.size()) < min_cells) {continue;}
    double mx = 0, my = 0;
    for (int c : piece) {double x, y; g.cellCenter(c, x, y); mx += x; my += y;}
    mx /= piece.size();
    my /= piece.size();
    // goal: reachable known-free cell near the centre, `standoff` from unknown space (relaxed if needed)
    int best = -1;
    const int rc = static_cast<int>(std::ceil(1.2 / res));
    int cx, cy;
    g.worldToCell(mx, my, cx, cy);
    // first try: well away from unknown space AND from walls; then relaxed
    for (const auto & [need, wall] : {std::pair{standoff, 0.6}, std::pair{0.5 * standoff, 0.0}}) {
      double best_d = kInf;
      for (int y = cy - rc; y <= cy + rc; ++y) {
        for (int x = cx - rc; x <= cx + rc; ++x) {
          if (!g.inside(x, y)) {continue;}
          const int c = g.index(x, y);
          if (r.dist[c] >= kInf || !cm.traversable(c) || g.state(c) != CellState::Free || du[c] < need ||
            cm.clearance(c) < wall) {continue;}
          double px, py;
          g.cellCenter(c, px, py);
          const double d = std::hypot(px - mx, py - my);
          if (d < best_d && d <= 1.2) {best_d = d; best = c;}
        }
      }
      if (best >= 0) {break;}
    }
    if (best < 0) {continue;}                         // no safe spot to look from
    Frontier f;
    g.cellCenter(best, f.x, f.y);
    f.cells = static_cast<int>(piece.size());
    f.size_m = f.cells * res;
    f.distance = r.dist[best];
    f.score = f.size_m / (f.distance + 1.0);
    out.push_back(f);
    }
  }
  std::sort(out.begin(), out.end(), [](const Frontier & a, const Frontier & b) {return a.score > b.score;});
  return out;
}

}  // namespace drone_explore
