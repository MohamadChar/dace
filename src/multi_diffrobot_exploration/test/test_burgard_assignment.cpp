// Unit tests for burgard_assignment.hpp (no ROS needed).
// Build alone: g++ -std=c++17 -I../include test_burgard_assignment.cpp -o t && ./t
#include "burgard_assignment.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace burgard;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)
#define CHECK_NEAR(a, b, tol) CHECK(std::fabs((a) - (b)) <= (tol))

static const LineOfSight kClear = [](const Pt &, const Pt &) { return true; };

static Bid bid(const std::string & id, std::vector<Pt> f, std::vector<double> c, bool needs = false)
{
  Bid b; b.robot_id = id; b.frontiers = std::move(f); b.costs = std::move(c); b.needs_target = needs; return b;
}

static void test_coverage_probability()
{
  CHECK_NEAR(coverageProbability(0.0, 12.0), 1.0, 1e-12);
  CHECK_NEAR(coverageProbability(6.0, 12.0), 0.5, 1e-12);
  CHECK_NEAR(coverageProbability(12.0, 12.0), 0.0, 1e-12);
  CHECK_NEAR(coverageProbability(20.0, 12.0), 0.0, 1e-12);
}

// Two robots, two targets 3 m apart, similar costs. Without the reduction
// both would pick A (cheapest for both); with it, the second robot takes B.
static void test_spreads_robots()
{
  const Pt A{0, 0}, B{3, 0};
  Params p;  // beta 1, range 12
  auto r = assign({bid("robot1", {A, B}, {2.0, 2.5}), bid("robot2", {A, B}, {2.2, 2.4})}, {}, p, kClear);
  CHECK(r.assignments.size() == 2);
  // best pair overall: robot1-A (1 - 2.0 = -1.0)
  CHECK(r.assignments[0].robot_id == "robot1");
  CHECK(r.targets[r.assignments[0].target].point.x == 0.0);
  // A drops to 0, B by P(3) = 0.75 to 0.25: robot2-A = -2.2, robot2-B = -2.15 -> B
  CHECK(r.find("robot2") && r.find("robot2")->own_point.x == 3.0);
  CHECK_NEAR(r.find("robot2")->value, 0.25 - 2.4, 1e-9);
}

// Obstacle between the targets: P = 0, so B keeps utility 1.
static void test_line_of_sight_blocks_reduction()
{
  const Pt A{0, 0}, B{3, 0};
  LineOfSight wall = [](const Pt &, const Pt &) { return false; };
  auto r = assign({bid("robot1", {A}, {1.0})}, {}, Params{}, wall);
  (void)r;
  std::vector<Target> t = mergeTargets({bid("robot1", {A, B}, {1.0, 1.0})}, 1.0);
  reduceUtilities(t, A, 12.0, wall);
  CHECK_NEAR(t[0].utility, 0.0, 1e-12);   // the chosen target itself is always covered
  CHECK_NEAR(t[1].utility, 1.0, 1e-12);   // behind the wall: untouched
}

// Beyond the sensor range there is no reduction.
static void test_range_limit()
{
  std::vector<Target> t = mergeTargets({bid("robot1", {{0, 0}, {13, 0}}, {1.0, 1.0})}, 1.0);
  reduceUtilities(t, Pt{0, 0}, 12.0, kClear);
  CHECK_NEAR(t[1].utility, 1.0, 1e-12);
}

// A silent robot's last known target reduces utilities first.
static void test_fixed_targets()
{
  const Pt A{0, 0}, B{6, 0};
  // robot1 alone would pick A (cheaper). With an unheard robot heading to A,
  // A has utility 0 and B 0.5: A = 0 - 1.0 = -1.0, B = 0.5 - 1.2 = -0.7 -> B.
  auto r = assign({bid("robot1", {A, B}, {1.0, 1.2})}, {A}, Params{}, kClear);
  CHECK(r.find("robot1") && r.find("robot1")->own_point.x == 6.0);
}

// Frontiers closer than match_distance are one target; a robot can only be
// sent to targets it reported, and navigates to its own copy.
static void test_matching()
{
  auto t = mergeTargets({bid("robot2", {{5.4, 0}}, {3.0}), bid("robot1", {{5.0, 0}, {20, 0}}, {2.0, 9.0})}, 1.0);
  CHECK(t.size() == 2);
  CHECK(t[0].point.x == 5.0);                     // lowest robot_id's copy is the reference
  CHECK(t[0].cost.count("robot1") && t[0].cost.count("robot2"));
  CHECK(t[0].point_by_robot.at("robot2").x == 5.4);
  CHECK(!t[1].cost.count("robot2"));

  auto r = assign({bid("robot1", {{5.0, 0}}, {2.0}), bid("robot2", {{5.4, 0}}, {3.0})}, {}, Params{}, kClear);
  CHECK(r.find("robot2") && r.find("robot2")->own_point.x == 5.4);
}

// Same result whatever order the bids arrive in.
static void test_order_independent()
{
  std::vector<Bid> a = {bid("robot1", {{0, 0}, {4, 0}, {8, 1}}, {1, 2, 3}),
                        bid("robot2", {{0.2, 0}, {8, 1}}, {2, 1.5}),
                        bid("robot3", {{4, 0.3}, {8, 1}}, {1.1, 2})};
  std::vector<Bid> b = {a[2], a[0], a[1]};
  auto ra = assign(a, {}, Params{}, kClear), rb = assign(b, {}, Params{}, kClear);
  CHECK(ra.assignments.size() == rb.assignments.size());
  for (size_t i = 0; i < ra.assignments.size(); ++i) {
    CHECK(ra.assignments[i].robot_id == rb.assignments[i].robot_id);
    CHECK(ra.assignments[i].own_point.x == rb.assignments[i].own_point.x);
  }
}

// Exact tie: lower robot_id is chosen first.
static void test_tie_break()
{
  auto r = assign({bid("robot2", {{0, 0}}, {1.0}), bid("robot1", {{0, 0}}, {1.0})}, {}, Params{}, kClear);
  CHECK(r.assignments.size() == 2 && r.assignments[0].robot_id == "robot1");
}

// Algorithm 1 assigns every robot, even if targets run out (utility may go to 0).
static void test_more_robots_than_targets()
{
  auto r = assign({bid("robot1", {{0, 0}}, {1.0}), bid("robot2", {{0, 0}}, {2.0})}, {}, Params{}, kClear);
  CHECK(r.assignments.size() == 2);
  CHECK_NEAR(r.find("robot2")->value, 0.0 - 2.0, 1e-9);
}

// A robot without frontiers gets nothing; invalid costs are ignored.
static void test_robot_without_targets()
{
  auto r = assign({bid("robot1", {{0, 0}}, {1.0}), bid("robot2", {}, {}), bid("robot3", {{9, 9}}, {NAN})},
                  {}, Params{}, kClear);
  CHECK(r.find("robot1") != nullptr);
  CHECK(r.find("robot2") == nullptr);
  CHECK(r.find("robot3") == nullptr);
}

// Minimal grid with the interface gridLineOfSight needs.
struct FakeGrid
{
  long w = 20, h = 20;
  std::vector<int> cells = std::vector<int>(400, 0);
  bool inside(long r, long c) const { return r >= 0 && c >= 0 && r < h && c < w; }
  bool toCell(double x, double y, long & r, long & c) const { c = (long)std::floor(x); r = (long)std::floor(y); return inside(r, c); }
  int at(long r, long c) const { return cells[r * w + c]; }
};

static void test_grid_line_of_sight()
{
  FakeGrid g;
  CHECK(gridLineOfSight(g, {1.5, 5.5}, {15.5, 5.5}, 99));
  for (long r = 0; r < 20; ++r) { g.cells[r * 20 + 8] = 100; }   // wall at column 8
  CHECK(!gridLineOfSight(g, {1.5, 5.5}, {15.5, 5.5}, 99));
  CHECK(!gridLineOfSight(g, {1.5, 1.5}, {15.5, 18.5}, 99));       // diagonal through the wall
  CHECK(gridLineOfSight(g, {1.5, 1.5}, {6.5, 18.5}, 99));         // same side
  g.cells[5 * 20 + 3] = -1;                                       // unknown does not block
  CHECK(gridLineOfSight(g, {1.5, 5.5}, {6.5, 5.5}, 99));
  g.cells[5 * 20 + 8] = 50;                                       // inflation below threshold: a gap
  CHECK(gridLineOfSight(g, {1.5, 5.5}, {15.5, 5.5}, 99));
  g.cells[5 * 20 + 15] = 100;                                     // obstacle in the end cell itself: ignored
  CHECK(gridLineOfSight(g, {1.5, 5.5}, {15.5, 5.5}, 99));
  CHECK(!gridLineOfSight(g, {1.5, 5.5}, {25.0, 5.5}, 99));        // outside the grid
}

// ---- Hybrid (burgard_ig): Burgard's assignment with our selection score ----

static Bid sbid(const std::string & id, std::vector<Pt> f, std::vector<double> c, std::vector<double> sc)
{
  Bid b = bid(id, std::move(f), std::move(c)); b.scores = std::move(sc); return b;
}

static Params hybrid()
{
  Params p; p.use_scores = true; return p;
}

// One robot: the hybrid picks its highest-scoring frontier, i.e. exactly what
// our selection would pick (the 1-robot sanity check of the experiment).
static void test_hybrid_single_robot_takes_best_score()
{
  const Pt A{0, 0}, B{8, 0}, C{0, 9};
  // B is far but scores highest; the paper's U - beta*V would take A (cheapest).
  auto h = assign({sbid("robot1", {A, B, C}, {1.0, 8.0, 9.0}, {5.0, 9.0, 2.0})}, {}, hybrid(), kClear);
  CHECK(h.find("robot1") && h.find("robot1")->own_point.x == 8.0);
  CHECK_NEAR(h.find("robot1")->value, 9.0, 1e-12);
  auto p = assign({sbid("robot1", {A, B, C}, {1.0, 8.0, 9.0}, {5.0, 9.0, 2.0})}, {}, Params{}, kClear);
  CHECK(p.find("robot1") && p.find("robot1")->own_point.x == 0.0);
}

// Two robots: both value A most. After robot1 takes A, A drops to the floor
// and B (3 m from A, P = 0.75) to 0.25 of its score, so robot2 goes to the
// far target C even though it scores lower on its own.
static void test_hybrid_spreads_robots()
{
  const Pt A{0, 0}, B{3, 0}, C{20, 0};
  auto r = assign({sbid("robot1", {A, B, C}, {1, 2, 20}, {10.0, 6.0, 3.0}),
                   sbid("robot2", {A, B, C}, {1, 2, 20}, {9.0, 6.0, 3.0})}, {}, hybrid(), kClear);
  CHECK(r.assignments.size() == 2);
  CHECK(r.assignments[0].robot_id == "robot1" && r.assignments[0].own_point.x == 0.0);
  CHECK(r.find("robot2") && r.find("robot2")->own_point.x == 20.0);
  CHECK_NEAR(r.find("robot2")->value, 3.0, 1e-12);   // C untouched (beyond 12 m)
  // the same bids without the reduction would send robot2 to A as well
  std::vector<Target> t = mergeTargets({sbid("robot2", {A, B, C}, {1, 2, 20}, {9.0, 6.0, 3.0})}, 1.0, true);
  CHECK(t.size() == 3 && t[0].score.at("robot2") == 9.0);
}

// Every target fully covered: the floor keeps them ordered by score.
static void test_hybrid_floor_keeps_score_order()
{
  const Pt A{0, 0}, B{1.5, 0};
  // fixed targets of unheard robots on top of both A and B: utilities drop to <= 0
  auto r = assign({sbid("robot1", {A, B}, {1, 1}, {2.0, 7.0})}, {A, B}, hybrid(), kClear);
  CHECK(r.find("robot1") && r.find("robot1")->own_point.x == 1.5);
  CHECK(r.find("robot1")->value > 0.0);
  CHECK_NEAR(r.find("robot1")->value, 7.0 * hybrid().score_floor, 1e-12);
}

// Hybrid: frontiers without a valid score are left out; the paper mode
// ignores scores completely (same result with and without them).
static void test_hybrid_scores_required_and_paper_unchanged()
{
  const Pt A{0, 0}, B{5, 0};
  auto h = assign({sbid("robot1", {A, B}, {1, 2}, {4.0})}, {}, hybrid(), kClear);   // B has no score
  CHECK(h.targets.size() == 1 && h.find("robot1")->own_point.x == 0.0);
  auto h2 = assign({sbid("robot1", {A, B}, {1, 2}, {-1.0, 3.0})}, {}, hybrid(), kClear);   // negative: skipped
  CHECK(h2.targets.size() == 1 && h2.find("robot1")->own_point.x == 5.0);
  auto none = assign({bid("robot1", {A, B}, {1, 2})}, {}, hybrid(), kClear);   // no scores at all
  CHECK(none.targets.empty() && none.find("robot1") == nullptr);

  const std::vector<Bid> plain = {bid("robot1", {A, B}, {2.0, 2.5}), bid("robot2", {A, B}, {2.2, 2.4})};
  const std::vector<Bid> with = {sbid("robot1", {A, B}, {2.0, 2.5}, {1.0, 99.0}), sbid("robot2", {A, B}, {2.2, 2.4}, {99.0, 1.0})};
  auto a = assign(plain, {}, Params{}, kClear), b = assign(with, {}, Params{}, kClear);
  CHECK(a.assignments.size() == b.assignments.size());
  for (size_t i = 0; i < a.assignments.size() && i < b.assignments.size(); ++i) {
    CHECK(a.assignments[i].robot_id == b.assignments[i].robot_id);
    CHECK(a.assignments[i].own_point.x == b.assignments[i].own_point.x);
    CHECK_NEAR(a.assignments[i].value, b.assignments[i].value, 1e-12);
  }
}

// Hybrid with matched copies: each robot is valued with its own score.
static void test_hybrid_own_scores_after_matching()
{
  auto r = assign({sbid("robot1", {{5.0, 0.0}}, {3.0}, {1.0}),
                   sbid("robot2", {{5.4, 0.0}}, {1.0}, {8.0})}, {}, hybrid(), kClear);
  CHECK(r.targets.size() == 1);
  CHECK(r.assignments.size() == 2 && r.assignments[0].robot_id == "robot2");   // 8.0 beats 1.0
  CHECK(r.find("robot2")->own_point.x == 5.4);
  // as in the paper, a taken target stays available at reduced utility (here: the floor)
  CHECK(r.find("robot1") && r.find("robot1")->own_point.x == 5.0);
  CHECK_NEAR(r.find("robot1")->value, 1.0 * hybrid().score_floor, 1e-12);
}

int main()
{
  test_grid_line_of_sight();
  test_coverage_probability();
  test_spreads_robots();
  test_line_of_sight_blocks_reduction();
  test_range_limit();
  test_fixed_targets();
  test_matching();
  test_order_independent();
  test_tie_break();
  test_more_robots_than_targets();
  test_robot_without_targets();
  test_hybrid_single_robot_takes_best_score();
  test_hybrid_spreads_robots();
  test_hybrid_floor_keeps_score_order();
  test_hybrid_scores_required_and_paper_unchanged();
  test_hybrid_own_scores_after_matching();
  if (failures) { std::printf("%d check(s) failed\n", failures); return 1; }
  std::printf("burgard_assignment: all tests passed\n");
  return 0;
}
