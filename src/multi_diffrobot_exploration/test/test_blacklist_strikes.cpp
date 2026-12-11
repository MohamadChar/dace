// Unit tests for blacklist_strikes.hpp (no ROS needed).
// Build alone: g++ -std=c++17 -I../include test_blacklist_strikes.cpp -o t && ./t
#include "blacklist_strikes.hpp"

#include <cstdio>

using namespace blacklist_strikes;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static Counter make(int max_strikes, double radius = 0.5)
{
  Params p; p.max_strikes = max_strikes; p.radius = radius;
  Counter c; c.configure(p); return c;
}

static void test_off_by_default()
{
  Counter c; c.configure(Params{});
  CHECK(!c.enabled());
  for (int i = 0; i < 10; ++i) { CHECK(!c.add(1.0, 2.0)); }
  CHECK(c.strikes(1.0, 2.0) == 0);
}

static void test_third_strike_is_permanent()
{
  Counter c = make(3);
  CHECK(!c.add(1.0, 2.0));
  CHECK(!c.add(1.0, 2.0));
  CHECK(c.add(1.0, 2.0));          // 3rd strike -> permanent
  CHECK(c.add(1.05, 2.0));         // later failures there stay permanent (drifted centroid)
  CHECK(c.strikes(1.0, 2.0) == 4);
}

static void test_nearby_failures_are_same_place()
{
  Counter c = make(3, 0.5);
  CHECK(!c.add(1.00, 2.00));
  CHECK(!c.add(1.20, 2.10));       // 0.22 m away: same place
  CHECK(c.add(0.90, 1.85));        // 0.18 m from the first: same place
}

static void test_distant_failures_are_separate()
{
  Counter c = make(2, 0.5);
  CHECK(!c.add(0.0, 0.0));
  CHECK(!c.add(1.0, 0.0));         // 1 m away: new place
  CHECK(c.strikes(0.0, 0.0) == 1);
  CHECK(c.strikes(1.0, 0.0) == 1);
  CHECK(c.add(1.0, 0.0));
}

static void test_one_strike()
{
  Counter c = make(1);
  CHECK(c.add(3.0, 3.0));
}

int main()
{
  test_off_by_default();
  test_third_strike_is_permanent();
  test_nearby_failures_are_same_place();
  test_distant_failures_are_separate();
  test_one_strike();
  if (failures == 0) { std::printf("test_blacklist_strikes: all passed\n"); }
  return failures == 0 ? 0 : 1;
}
