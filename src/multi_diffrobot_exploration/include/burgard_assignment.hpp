#pragma once
// Burgard et al. coordinated target assignment, run identically on every robot.
//
// Reference: W. Burgard, M. Moors, C. Stachniss, F. Schneider, "Coordinated
// Multi-Robot Exploration", IEEE T-RO 21(3), 2005, Algorithm 1:
//
//   1. Every target t starts with utility U_t = 1.
//   2. Pick the pair (i, t) = argmax U_t - beta * V_t^i over unassigned
//      robots i and all targets t.
//   3. Reduce the utility of every target t' by P(||t' - t||), where
//      P(d) = 1 - d / max_range for d < max_range, else 0, and P = 0 when an
//      obstacle lies between t and t' (ray cast on the grid).
//   4. Repeat until every robot has a target.
//
// Under limited communication the paper keeps the latest targets of robots
// it cannot hear and treats them as already assigned; `fixed_targets` does
// that here (each one reduces utilities before the greedy loop starts).
//
// Differences forced by our pipeline:
//   - targets are frontier-cluster centroids, not single frontier cells;
//   - V is the robot's own path cost in metres (Nav2 planner within
//     compute_path_range, else correction_factor * straight line), not the
//     occupancy-weighted value-iteration cost;
//   - the robots have separate maps, so each robot's frontiers are merged:
//     frontiers closer than match_distance are one target; a robot that did
//     not report a target cannot be assigned to it.
//
// Hybrid variant (coordination_method: burgard_ig, Params::use_scores): the
// same greedy loop, reduction and tie break, but robot i values target t as
//   max(r_t, score_floor) * S_t^i
// where r_t is the target's remaining utility fraction (starts at 1, reduced by
// P exactly as U_t above) and S_t^i is robot i's own selection score of that
// frontier (frontier_selection: U^a * exp(-b * V), U = information gain in m^2,
// no claim penalty, no hysteresis). With info_gain_weight a = 1 this is
// (r_t * U) * exp(-b * V): Burgard's assignment with our utility, so a
// comparison with our method isolates the coordination. The floor keeps
// heavily covered targets ordered by score instead of turning negative.
//
// Every robot runs this on the same bids, so they reach the same assignment
// without a coordinator. Ties are broken deterministically (robot_id, then
// target order), independent of the order the bids arrived in.
//
// No ROS types: unit-testable on its own (test/test_burgard_assignment.cpp).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace burgard
{

struct Pt
{
  double x = 0.0;
  double y = 0.0;
};

inline double dist(const Pt & a, const Pt & b) { return std::hypot(a.x - b.x, a.y - b.y); }

struct Bid
{
  std::string robot_id;
  bool needs_target = false;      // robot has no current goal (reached, aborted or never had one)
  std::vector<Pt> frontiers;      // in the robot's own map
  std::vector<double> costs;      // V: path cost in metres, same order as frontiers
  std::vector<double> scores;     // hybrid only: own selection score S per frontier (empty otherwise)
};

struct Params
{
  double beta = 1.0;              // utility vs. cost trade-off (paper default 1)
  double max_range = 12.0;        // m; maximum range of the range sensor
  double match_distance = 1.0;    // m; frontiers of different robots closer than this are one target
  bool use_scores = false;        // hybrid: value = max(utility, score_floor) * score (beta unused)
  double score_floor = 1e-3;      // hybrid: lower bound of the remaining utility fraction
};

struct Target
{
  Pt point;                                   // first-reporting (lowest robot_id) robot's position
  std::map<std::string, Pt> point_by_robot;   // each reporting robot's own copy
  std::map<std::string, double> cost;         // V_t^i for robots that reported it
  std::map<std::string, double> score;        // hybrid: S_t^i for robots that reported it
  double utility = 1.0;                       // paper: U_t; hybrid: remaining fraction r_t
};

struct Assignment
{
  std::string robot_id;
  size_t target = 0;   // index into Result::targets
  Pt own_point;        // the robot's own copy of the target (where it navigates)
  double value = 0.0;  // U_t - beta * V_t^i (hybrid: max(r_t, floor) * S_t^i) at the time of the choice
};

struct Result
{
  std::vector<Target> targets;
  std::vector<Assignment> assignments;   // in the order the greedy loop made them
  const Assignment * find(const std::string & robot_id) const
  {
    for (const auto & a : assignments) {
      if (a.robot_id == robot_id) { return &a; }
    }
    return nullptr;
  }
};

// True if nothing blocks the straight line between the two points.
using LineOfSight = std::function<bool(const Pt &, const Pt &)>;

// Ray cast between two points on a grid (Bresenham). Blocked if a cell
// strictly between the two end cells has cost >= block_threshold; unknown
// cells (-1) do not block, as in the paper only obstacles do. A point outside
// the grid counts as blocked (no reduction). Grid needs toCell/inside/at,
// e.g. claim_coord::GridView.
template <class Grid>
bool gridLineOfSight(const Grid & g, const Pt & a, const Pt & b, int block_threshold)
{
  long r0, c0, r1, c1;
  if (!g.toCell(a.x, a.y, r0, c0) || !g.toCell(b.x, b.y, r1, c1)) { return false; }
  const long dc = std::labs(c1 - c0), dr = std::labs(r1 - r0);
  const long sc = c0 < c1 ? 1 : -1, sr = r0 < r1 ? 1 : -1;
  long err = dc - dr, r = r0, c = c0;
  while (r != r1 || c != c1) {
    const long e2 = 2 * err;
    if (e2 > -dr) { err -= dr; c += sc; }
    if (e2 < dc) { err += dc; r += sr; }
    if (r == r1 && c == c1) { break; }
    if (static_cast<int>(g.at(r, c)) >= block_threshold) { return false; }
  }
  return true;
}

// P(d): probability that a target at distance d is covered by the sensor
// when the robot reaches the other target.
inline double coverageProbability(double d, double max_range)
{
  if (max_range <= 0.0 || d >= max_range) { return 0.0; }
  return 1.0 - d / max_range;
}

// Merges the robots' frontier lists into one target set. Bids are processed
// in robot_id order, frontiers in the order given, so the result does not
// depend on the order the bids arrived in. need_scores (hybrid): frontiers
// without a finite, non-negative score are left out.
inline std::vector<Target> mergeTargets(std::vector<Bid> bids, double match_distance, bool need_scores = false)
{
  std::sort(bids.begin(), bids.end(), [](const Bid & a, const Bid & b) { return a.robot_id < b.robot_id; });
  std::vector<Target> targets;
  for (const auto & bid : bids) {
    const size_t n = std::min(bid.frontiers.size(), bid.costs.size());
    for (size_t k = 0; k < n; ++k) {
      const Pt & p = bid.frontiers[k];
      const double c = bid.costs[k];
      if (!std::isfinite(c) || c < 0.0) { continue; }
      const double sc = k < bid.scores.size() ? bid.scores[k] : std::numeric_limits<double>::quiet_NaN();
      if (need_scores && (!std::isfinite(sc) || sc < 0.0)) { continue; }
      // closest existing target within match_distance
      size_t best = targets.size();
      double best_d = match_distance;
      for (size_t t = 0; t < targets.size(); ++t) {
        const double d = dist(targets[t].point, p);
        if (d < best_d) { best_d = d; best = t; }
      }
      if (best == targets.size()) {
        Target t;
        t.point = p;
        t.point_by_robot[bid.robot_id] = p;
        t.cost[bid.robot_id] = c;
        if (need_scores) { t.score[bid.robot_id] = sc; }
        targets.push_back(t);
        continue;
      }
      Target & t = targets[best];
      auto it = t.cost.find(bid.robot_id);
      if (it == t.cost.end() || c < it->second) {   // two own frontiers merged: keep the cheaper
        t.cost[bid.robot_id] = c;
        t.point_by_robot[bid.robot_id] = p;
        if (need_scores) { t.score[bid.robot_id] = sc; }
      }
    }
  }
  return targets;
}

// Subtracts P(||t - from||) from every target t that `from` can see.
inline void reduceUtilities(std::vector<Target> & targets, const Pt & from, double max_range,
                            const LineOfSight & los)
{
  for (auto & t : targets) {
    const double d = dist(t.point, from);
    const double p = coverageProbability(d, max_range);
    if (p <= 0.0) { continue; }
    if (d > 1e-9 && los && !los(from, t.point)) { continue; }   // obstacle in between: P = 0
    t.utility -= p;
  }
}

// One full assignment (Algorithm 1). fixed_targets: last known targets of
// robots that did not bid (not heard this round); they only reduce utilities.
inline Result assign(const std::vector<Bid> & bids, const std::vector<Pt> & fixed_targets,
                     const Params & params, const LineOfSight & los)
{
  Result r;
  r.targets = mergeTargets(bids, params.match_distance, params.use_scores);
  for (const auto & f : fixed_targets) { reduceUtilities(r.targets, f, params.max_range, los); }

  std::vector<std::string> robots;
  for (const auto & b : bids) { robots.push_back(b.robot_id); }
  std::sort(robots.begin(), robots.end());
  robots.erase(std::unique(robots.begin(), robots.end()), robots.end());

  std::vector<bool> done(robots.size(), false);
  for (size_t round = 0; round < robots.size(); ++round) {
    double best_v = -std::numeric_limits<double>::infinity();
    size_t best_r = robots.size(), best_t = 0;
    for (size_t i = 0; i < robots.size(); ++i) {
      if (done[i]) { continue; }
      for (size_t t = 0; t < r.targets.size(); ++t) {
        auto it = r.targets[t].cost.find(robots[i]);
        if (it == r.targets[t].cost.end()) { continue; }   // robot does not know this target
        const double v = params.use_scores
          ? std::max(r.targets[t].utility, params.score_floor) * r.targets[t].score.at(robots[i])
          : r.targets[t].utility - params.beta * it->second;
        // strict '>' with robots and targets in fixed order = deterministic tie break
        if (v > best_v + 1e-12) { best_v = v; best_r = i; best_t = t; }
      }
    }
    if (best_r == robots.size()) { break; }   // no robot knows any target
    done[best_r] = true;
    Assignment a;
    a.robot_id = robots[best_r];
    a.target = best_t;
    a.own_point = r.targets[best_t].point_by_robot.at(a.robot_id);
    a.value = best_v;
    r.assignments.push_back(a);
    const Pt chosen = r.targets[best_t].point;
    reduceUtilities(r.targets, chosen, params.max_range, los);
  }
  return r;
}

}  // namespace burgard
