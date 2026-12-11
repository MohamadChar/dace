#pragma once
// claim_coordination.hpp
//
// Shared by frontier_detection, frontier_selection and frontier_auction.
//
// Idea: a robot's claim (the frontier it broadcasts on /active_frontier) makes
// the area AROUND that frontier less valuable to the other robots, so they
// spread out to other rooms instead of exploring the same one from two sides.
//
// "Around" is geodesic, not Euclidean: a bounded Dijkstra expansion through
// known free cells (optionally also unknown cells at a higher cost, see
// RegionParams::unknown_cost), optionally stopped at doorways. A frontier behind a wall
// or in the next room is therefore not penalised, even if it is close in a
// straight line.
//
// Only one robot yields: when two claims are in the same area, the claim
// with priority (older, robot_id breaks ties) keeps it and the other robot
// applies the penalty. Without this both robots would push each other out
// and nobody would explore the room.
//
// Linger: a released claim (goal reached or aborted) stays in force for
// claim_linger_sec, so a robot's room stays protected while it waits for
// its next goal.
//
// Inherit: a robot that moves to a new frontier inside the region of its
// previous claim keeps that claim's seniority, so the robot that entered a
// room first keeps it while it moves between the room's frontiers. Regions
// stop at doorways, so seniority is not carried into the next room.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "map_msgs/msg/occupancy_grid_update.hpp"
#include "diffrobot_interfaces/msg/active_frontier.hpp"

namespace claim_coord
{

using Point = geometry_msgs::msg::Point;

// ======================================================================
// Grid access
// ======================================================================

// Non-owning view of an occupancy grid (values: -1 unknown, 0..100 cost).
struct GridView
{
  const std::vector<int8_t> * data = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
  double origin_x = 0.0;
  double origin_y = 0.0;
  double resolution = 0.0;

  bool valid() const
  {
    return data != nullptr && width > 0 && height > 0 && resolution > 0.0 &&
           data->size() == static_cast<size_t>(width) * height;
  }
  bool inside(long row, long col) const
  {
    return row >= 0 && col >= 0 && row < static_cast<long>(height) && col < static_cast<long>(width);
  }
  bool toCell(double x, double y, long & row, long & col) const
  {
    col = static_cast<long>(std::floor((x - origin_x) / resolution));
    row = static_cast<long>(std::floor((y - origin_y) / resolution));
    return inside(row, col);
  }
  int8_t at(long row, long col) const
  {
    return (*data)[static_cast<size_t>(row) * width + static_cast<size_t>(col)];
  }
};

// Keeps a costmap current from the full topic plus its _updates topic.
// Nav2 only republishes the full costmap occasionally; without the updates
// the BFS would run on a map that is mostly unknown.
class CostmapBuffer
{
public:
  void setFull(const nav_msgs::msg::OccupancyGrid & msg)
  {
    data_ = msg.data;
    width_ = msg.info.width;
    height_ = msg.info.height;
    origin_x_ = msg.info.origin.position.x;
    origin_y_ = msg.info.origin.position.y;
    resolution_ = msg.info.resolution;
    frame_id_ = msg.header.frame_id;
  }

  // Returns false if the update does not fit the current buffer.
  bool applyUpdate(const map_msgs::msg::OccupancyGridUpdate & msg)
  {
    if (data_.empty()) { return false; }
    if (msg.x < 0 || msg.y < 0 ||
        static_cast<uint32_t>(msg.x) + msg.width > width_ ||
        static_cast<uint32_t>(msg.y) + msg.height > height_ ||
        msg.data.size() != static_cast<size_t>(msg.width) * msg.height)
    {
      return false;
    }
    const uint32_t rx = static_cast<uint32_t>(msg.x);
    const uint32_t ry = static_cast<uint32_t>(msg.y);
    for (uint32_t r = 0; r < msg.height; r++) {
      for (uint32_t c = 0; c < msg.width; c++) {
        data_[static_cast<size_t>(ry + r) * width_ + (rx + c)] = msg.data[static_cast<size_t>(r) * msg.width + c];
      }
    }
    return true;
  }

  GridView view() const
  {
    GridView v;
    v.data = &data_;
    v.width = width_;
    v.height = height_;
    v.origin_x = origin_x_;
    v.origin_y = origin_y_;
    v.resolution = resolution_;
    return v;
  }

  bool empty() const { return data_.empty(); }
  const std::string & frameId() const { return frame_id_; }

private:
  std::vector<int8_t> data_;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  double origin_x_ = 0.0;
  double origin_y_ = 0.0;
  double resolution_ = 0.0;
  std::string frame_id_;
};

// ======================================================================
// Geodesic region around a claim
// ======================================================================

struct RegionParams
{
  double inner_radius = 2.0;       // m; full penalty within this geodesic distance
  double outer_radius = 5.0;       // m; no penalty beyond; also bounds the BFS
  int passable_cost = 85;          // cells at or above this cost are walls / inflation
  bool stop_at_doorways = true;    // do not expand past narrow passages
  double doorway_max_width = 0.7;  // m; free gap measured on the INFLATED costmap
  double doorway_min_depth = 0.5;  // m; ignore narrow cells this close to the start
  double conflict_min_overlap = 1.0;  // m^2; regions sharing at least this much area = same area
  // Cost per metre of UNKNOWN space, relative to known free space. 0 = unknown
  // blocks the expansion like a wall. 2 = each metre of unknown
  // counts double, so a region reaches about outer_radius / 2 into an
  // unexplored room: two frontiers in the same, still unknown room are then
  // connected, while a leak through a wall nobody has seen yet stays short.
  double unknown_cost = 0.0;
};

// 1 inside inner_radius, linear fade to 0 at outer_radius.
// A fade instead of a hard edge avoids score cliffs that make robots flip
// between two frontiers sitting either side of the boundary.
inline double penaltyWeight(double d, const RegionParams & p)
{
  if (!std::isfinite(d) || d >= p.outer_radius) { return 0.0; }
  if (d <= p.inner_radius || p.outer_radius <= p.inner_radius) { return 1.0; }
  return (p.outer_radius - d) / (p.outer_radius - p.inner_radius);
}

class GeodesicRegion
{
public:
  // Expands from `start` up to `max_radius` metres. If the start cell (or a
  // cell next to it) is not known free space in this map, the region falls
  // back to Euclidean distance: this happens when maps are not shared and
  // another robot's claim lands on unknown space in ours.
  void compute(const GridView & grid, const Point & start, const RegionParams & p, double max_radius)
  {
    dist_.clear();
    start_ = start;
    geodesic_ = false;
    width_ = grid.width;
    height_ = grid.height;
    origin_x_ = grid.origin_x;
    origin_y_ = grid.origin_y;
    resolution_ = grid.resolution;

    if (!grid.valid()) { return; }
    long sr = 0, sc = 0;
    if (!findPassableNear(grid, start, p.passable_cost, sr, sc)) { return; }
    geodesic_ = true;

    const float max_cells = static_cast<float>(max_radius / grid.resolution);
    const float min_depth_cells = static_cast<float>(p.doorway_min_depth / grid.resolution);
    const float kDiag = static_cast<float>(M_SQRT2);

    using Entry = std::pair<float, size_t>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> pq;
    const size_t s = static_cast<size_t>(sr) * grid.width + static_cast<size_t>(sc);
    dist_[s] = 0.0f;
    pq.push({0.0f, s});

    static constexpr int kOff[8][2] = {
      {-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};

    while (!pq.empty()) {
      const auto [d, idx] = pq.top();
      pq.pop();
      if (d > dist_[idx]) { continue; }   // stale entry

      const long r = static_cast<long>(idx / grid.width);
      const long c = static_cast<long>(idx % grid.width);

      // A doorway cell is part of the region but is not expanded further, so
      // the region stays inside the room the claim is in.
      if (p.stop_at_doorways && d >= min_depth_cells && isNarrow(grid, r, c, p)) { continue; }

      for (const auto & o : kOff) {
        const long nr = r + o[0];
        const long nc = c + o[1];
        if (!traversable(grid, nr, nc, p)) { continue; }
        const bool diagonal = (o[0] != 0 && o[1] != 0);
        // No corner cutting between two blocked orthogonal cells.
        if (diagonal && (!traversable(grid, r + o[0], c, p) ||
                         !traversable(grid, r, c + o[1], p))) { continue; }
        float step = diagonal ? kDiag : 1.0f;
        if (grid.at(nr, nc) < 0) { step *= static_cast<float>(p.unknown_cost); }   // entering unknown space
        const float nd = d + step;
        if (nd > max_cells) { continue; }
        const size_t nidx = static_cast<size_t>(nr) * grid.width + static_cast<size_t>(nc);
        auto it = dist_.find(nidx);
        if (it == dist_.end() || nd < it->second) {
          dist_[nidx] = nd;
          pq.push({nd, nidx});
        }
      }
    }
  }

  // Geodesic distance (m) from the start to p, or infinity if p is not in the
  // region. Looks at a small neighbourhood because frontier centroids often
  // sit on an unknown cell right next to free space.
  double distanceTo(const GridView & grid, const Point & p) const
  {
    if (!geodesic_ || !sameGrid(grid)) {
      return std::hypot(p.x - start_.x, p.y - start_.y);
    }
    long r = 0, c = 0;
    if (!grid.toCell(p.x, p.y, r, c)) { return std::numeric_limits<double>::infinity(); }

    static constexpr long kSearch = 2;
    double best = std::numeric_limits<double>::infinity();
    for (long dr = -kSearch; dr <= kSearch; dr++) {
      for (long dc = -kSearch; dc <= kSearch; dc++) {
        const long nr = r + dr, nc = c + dc;
        if (!grid.inside(nr, nc)) { continue; }
        auto it = dist_.find(static_cast<size_t>(nr) * grid.width + static_cast<size_t>(nc));
        if (it == dist_.end()) { continue; }
        best = std::min(best, static_cast<double>(it->second) + std::hypot(double(dr), double(dc)));
      }
    }
    return std::isfinite(best) ? best * grid.resolution : best;
  }

  // Area (m^2) shared with another region on the same grid. A Euclidean
  // fallback region has no cell set; callers handle that case.
  double overlapArea(const GeodesicRegion & other) const
  {
    if (!geodesic_ || !other.geodesic_ || width_ != other.width_ || height_ != other.height_ ||
        resolution_ != other.resolution_ || origin_x_ != other.origin_x_ || origin_y_ != other.origin_y_)
    {
      return 0.0;
    }
    const auto & small = dist_.size() <= other.dist_.size() ? dist_ : other.dist_;
    const auto & large = dist_.size() <= other.dist_.size() ? other.dist_ : dist_;
    size_t shared = 0;
    for (const auto & kv : small) { if (large.count(kv.first)) { shared++; } }
    return static_cast<double>(shared) * resolution_ * resolution_;
  }

  bool geodesic() const { return geodesic_; }
  size_t size() const { return dist_.size(); }
  const Point & start() const { return start_; }

private:
  static bool passable(const GridView & g, long r, long c, int passable_cost)
  {
    if (!g.inside(r, c)) { return false; }
    const int8_t v = g.at(r, c);
    return v >= 0 && v < passable_cost;
  }

  // Cells the expansion may enter: known free space, plus unknown space when
  // unknown_cost > 0. The start must still be known free (findPassableNear).
  static bool traversable(const GridView & g, long r, long c, const RegionParams & p)
  {
    if (!g.inside(r, c)) { return false; }
    const int8_t v = g.at(r, c);
    if (v < 0) { return p.unknown_cost > 0.0; }
    return v < p.passable_cost;
  }

  static bool findPassableNear(const GridView & g, const Point & p, int passable_cost, long & out_r, long & out_c)
  {
    long r = 0, c = 0;
    if (!g.toCell(p.x, p.y, r, c)) { return false; }
    static constexpr long kSearch = 2;
    double best = std::numeric_limits<double>::infinity();
    for (long dr = -kSearch; dr <= kSearch; dr++) {
      for (long dc = -kSearch; dc <= kSearch; dc++) {
        if (!passable(g, r + dr, c + dc, passable_cost)) { continue; }
        const double d = std::hypot(double(dr), double(dc));
        if (d < best) { best = d; out_r = r + dr; out_c = c + dc; }
      }
    }
    return std::isfinite(best);
  }

  // Steps from (r,c) along (dr,dc) until a blocked cell; returns the step
  // count, or -1 if none within k steps (map edge and unknown are not walls).
  static long blockedAlong(const GridView & g, long r, long c, int dr, int dc, long k, int passable_cost)
  {
    for (long i = 1; i <= k; i++) {
      const long rr = r + i * dr, cc = c + i * dc;
      if (!g.inside(rr, cc)) { return -1; }
      if (g.at(rr, cc) >= passable_cost) { return i; }
    }
    return -1;
  }

  // A cell is narrow if, along some axis or diagonal, walls on both sides
  // leave a free gap no wider than doorway_max_width.
  static bool isNarrow(const GridView & g, long r, long c, const RegionParams & p)
  {
    const long k = static_cast<long>(std::ceil(p.doorway_max_width / g.resolution)) + 1;
    static constexpr int kDirs[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
    for (const auto & d : kDirs) {
      const long a = blockedAlong(g, r, c, d[0], d[1], k, p.passable_cost);
      if (a < 0) { continue; }
      const long b = blockedAlong(g, r, c, -d[0], -d[1], k, p.passable_cost);
      if (b < 0) { continue; }
      const double step = (d[0] != 0 && d[1] != 0) ? M_SQRT2 : 1.0;
      if (static_cast<double>(a + b - 1) * step * g.resolution <= p.doorway_max_width) { return true; }
    }
    return false;
  }

  bool sameGrid(const GridView & g) const
  {
    return g.width == width_ && g.height == height_ && g.resolution == resolution_ &&
           g.origin_x == origin_x_ && g.origin_y == origin_y_;
  }

  std::unordered_map<size_t, float> dist_;   // cell index -> distance in cells
  Point start_;
  bool geodesic_ = false;
  uint32_t width_ = 0, height_ = 0;
  double origin_x_ = 0.0, origin_y_ = 0.0, resolution_ = 0.0;
};

// ======================================================================
// Claims and priority
// ======================================================================

struct Claim
{
  std::string robot_id;
  std::string frame_id;
  Point point;
  rclcpp::Time since;       // stamp of the first /active_frontier carrying this target
  rclcpp::Time last_seen;   // receiver time of the latest refresh
  bool lingering = false;   // robot released it (goal reached/aborted) and has no new target yet
  rclcpp::Time released;    // receiver time of the release
};

// Tracks every robot's current claim, this robot's included.
//
// Linger: a released claim stays in force for linger_s. Between reaching
// one frontier and getting the next, a robot has no target for a round or
// two; without lingering its room looks free to everyone else in that gap.
class ClaimTracker
{
public:
  void configure(const std::string & my_id, double timeout_s, double priority_epsilon_s)
  {
    my_id_ = my_id;
    timeout_s_ = timeout_s;
    priority_epsilon_s_ = priority_epsilon_s;
  }
  void setLinger(double linger_s) { linger_s_ = linger_s; }

  void update(const diffrobot_interfaces::msg::ActiveFrontier & msg, const rclcpp::Time & now)
  {
    if (msg.robot_id.empty()) { return; }
    auto it = claims_.find(msg.robot_id);

    if (msg.header.frame_id.empty()) {   // robot released its claim
      if (it == claims_.end()) { return; }
      if (linger_s_ <= 0.0) { claims_.erase(it); return; }
      if (!it->second.lingering) {         // repeated empty heartbeats don't extend the linger
        it->second.lingering = true;
        it->second.released = now;
      }
      return;
    }

    if (it != claims_.end() &&
        std::hypot(it->second.point.x - msg.frontier_centroid.x,
                   it->second.point.y - msg.frontier_centroid.y) < kSameTargetM)
    {
      // Heartbeat for the same target (or the same target resumed): keep `since`.
      it->second.last_seen = now;
      it->second.lingering = false;
      return;
    }
    // New target. The sender's stamp makes `since` comparable across robots
    // (all nodes run on sim time). Whether the robot keeps its seniority
    // (inherit) is decided by ClaimPenaltyField, which has the map.
    rclcpp::Time stamp(msg.header.stamp, now.get_clock_type());
    if (stamp.nanoseconds() == 0) { stamp = now; }
    Claim c;
    c.robot_id = msg.robot_id;
    c.frame_id = msg.header.frame_id;
    c.point = msg.frontier_centroid;
    c.since = stamp;
    c.last_seen = now;
    claims_[msg.robot_id] = c;
  }

  // Drops active claims not refreshed within the timeout (robot stopped or
  // vanished) and lingering claims whose linger ran out.
  void prune(const rclcpp::Time & now)
  {
    for (auto it = claims_.begin(); it != claims_.end(); ) {
      const Claim & c = it->second;
      const bool expired = c.lingering ? (now - c.released).seconds() > linger_s_
                                       : (now - c.last_seen).seconds() > timeout_s_;
      if (expired) { it = claims_.erase(it); } else { ++it; }
    }
  }

  const Claim * find(const std::string & robot_id) const
  {
    auto it = claims_.find(robot_id);
    return it == claims_.end() ? nullptr : &it->second;
  }
  const Claim * mine() const { return find(my_id_); }

  std::vector<const Claim *> others() const
  {
    std::vector<const Claim *> out;
    for (const auto & kv : claims_) {
      if (kv.first != my_id_) { out.push_back(&kv.second); }
    }
    return out;
  }

  // True if a keeps the area over b, given each claim's (possibly inherited)
  // seniority: the older wins; within priority_epsilon it is a tie and the
  // higher robot_id wins (same tie rule as the auction).
  bool hasPriority(const rclcpp::Time & a_since, const std::string & a_id,
                   const rclcpp::Time & b_since, const std::string & b_id) const
  {
    const double dt = (a_since - b_since).seconds();
    if (std::fabs(dt) > priority_epsilon_s_) { return dt < 0.0; }
    return a_id > b_id;
  }
  bool hasPriority(const Claim & a, const Claim & b) const
  {
    return hasPriority(a.since, a.robot_id, b.since, b.robot_id);
  }

  const std::string & myId() const { return my_id_; }

private:
  static constexpr double kSameTargetM = 0.1;   // matches isSameGoal in the goal sender
  std::string my_id_;
  double timeout_s_ = 3.0;
  double priority_epsilon_s_ = 0.5;
  double linger_s_ = 3.0;
  std::map<std::string, Claim> claims_;
};

// ======================================================================
// Penalty field: which claims this robot must keep clear of, and how much
// ======================================================================
//
// Inherit: when a robot moves on to a new frontier that lies inside the
// region of its previous claim (same room: the region stops at doorways),
// it keeps that claim's seniority. Seniority then belongs to working in an
// area, not to the latest frontier, so a robot that entered a room first
// keeps it while it moves between the room's frontiers. A frontier past a
// doorway is outside the old region, so the robot starts fresh there and
// cannot carry old seniority into a room another robot is already in.

class ClaimPenaltyField
{
public:
  void configure(const RegionParams & p, double refresh_s)
  {
    params_ = p;
    refresh_s_ = refresh_s;
  }

  // Recomputes regions for claims that moved or got stale, carries seniority
  // over where it is inherited, and decides which claims this robot yields to.
  void refresh(const ClaimTracker & tracker, const GridView & grid, const rclcpp::Time & now)
  {
    std::map<std::string, Entry> next;
    yielded_.clear();

    auto track = [&](const Claim & c) {
      Entry e;
      auto it = cache_.find(c.robot_id);
      const bool have_old = it != cache_.end();
      const bool same_point = have_old &&
        std::hypot(it->second.point.x - c.point.x, it->second.point.y - c.point.y) < 1e-3;

      if (same_point) {
        e = std::move(it->second);
        if ((now - e.computed).seconds() >= refresh_s_) {   // map grew: recompute, keep seniority
          e.region.compute(grid, c.point, params_, params_.outer_radius);
          e.computed = now;
        }
      } else {
        e.point = c.point;
        e.since = c.since;
        e.inherited = false;
        if (have_old && it->second.region.distanceTo(grid, c.point) <= params_.outer_radius &&
            it->second.since.nanoseconds() < c.since.nanoseconds())
        {
          e.since = it->second.since;   // same area as its previous claim: keep seniority
          e.inherited = true;
        }
        e.region.compute(grid, c.point, params_, params_.outer_radius);
        e.computed = now;
      }
      e.lingering = c.lingering;
      next.emplace(c.robot_id, std::move(e));
    };

    const Claim * mine = tracker.mine();
    if (mine) { track(*mine); }
    for (const Claim * c : tracker.others()) { track(*c); }

    const Entry * my_entry = nullptr;
    if (mine) { my_entry = &next.at(mine->robot_id); }

    for (const Claim * c : tracker.others()) {
      const Entry & e = next.at(c->robot_id);
      // Conflict: both claims are in the same area, i.e. one claim lies in
      // the other's region, or the regions overlap substantially (two
      // frontiers at opposite ends of one room). Only the robot without
      // priority yields; the other keeps the area. Without a conflict both
      // robots avoid each other's areas.
      bool yield = true;
      if (my_entry != nullptr && inConflict(grid, *my_entry, mine->point, e, c->point) &&
          tracker.hasPriority(my_entry->since, mine->robot_id, e.since, c->robot_id))
      {
        yield = false;
      }
      if (yield) { yielded_.push_back(c->robot_id); }
    }
    cache_ = std::move(next);
  }

  // Penalty weight in [0, 1] for a frontier at p: the strongest over all
  // claims this robot yields to (max, not sum, so penalties do not stack).
  double weight(const GridView & grid, const Point & p, std::string * by_robot = nullptr) const
  {
    double best = 0.0;
    for (const auto & id : yielded_) {
      auto it = cache_.find(id);
      if (it == cache_.end()) { continue; }
      const double w = penaltyWeight(it->second.region.distanceTo(grid, p), params_);
      if (w > best) {
        best = w;
        if (by_robot) { *by_robot = id; }
      }
    }
    return best;
  }

  const std::vector<std::string> & yielded() const { return yielded_; }
  const RegionParams & params() const { return params_; }

  // Effective seniority of a robot's claim (inherited where applicable); for logging and tests.
  bool seniority(const std::string & robot_id, rclcpp::Time & since, bool & inherited) const
  {
    auto it = cache_.find(robot_id);
    if (it == cache_.end()) { return false; }
    since = it->second.since;
    inherited = it->second.inherited;
    return true;
  }

private:
  struct Entry;
  bool inConflict(const GridView & grid, const Entry & a, const Point & a_pt,
                  const Entry & b, const Point & b_pt) const
  {
    if (a.region.distanceTo(grid, b_pt) < params_.outer_radius) { return true; }
    if (b.region.distanceTo(grid, a_pt) < params_.outer_radius) { return true; }
    if (a.region.geodesic() && b.region.geodesic()) {
      return a.region.overlapArea(b.region) >= params_.conflict_min_overlap;
    }
    // Euclidean fallback (claim off this robot's map): overlapping discs.
    return std::hypot(a_pt.x - b_pt.x, a_pt.y - b_pt.y) < 2.0 * params_.outer_radius;
  }

  struct Entry
  {
    GeodesicRegion region;
    Point point;
    rclcpp::Time computed;
    rclcpp::Time since;       // effective seniority, possibly inherited
    bool inherited = false;
    bool lingering = false;
  };
  RegionParams params_;
  double refresh_s_ = 2.0;
  std::map<std::string, Entry> cache_;   // every claim, this robot's own included
  std::vector<std::string> yielded_;
};

}  // namespace claim_coord