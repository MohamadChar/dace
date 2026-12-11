// Unit tests for message_loss.hpp (no ROS needed).
// Build alone: g++ -std=c++17 -I../include test_message_loss.cpp -o t && ./t
#include "message_loss.hpp"

#include <cmath>
#include <cstdio>

using namespace message_loss;

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

static Filter make(const std::string & id, double p, uint64_t seed = 7)
{
  Params prm; prm.drop_prob = p; prm.seed = seed;
  Filter f; f.configure(id, prm); return f;
}

static void test_off_by_default()
{
  Filter f; f.configure("robot1", Params{});
  CHECK(!f.enabled());
  for (int i = 0; i < 1000; ++i) { CHECK(!f.drop("frontier_bids", "robot2", 10.0)); }
  CHECK(f.counters().at("frontier_bids").received == 1000);
}

static void test_rate()
{
  for (double p : {0.2, 0.5, 0.8}) {
    Filter f = make("robot1", p);
    const int n = 100000;
    int dropped = 0;
    for (int i = 0; i < n; ++i) { dropped += f.drop("frontier_bids", "robot2", 10.0); }
    const double rate = static_cast<double>(dropped) / n;
    // 5 standard deviations
    CHECK(std::fabs(rate - p) < 5.0 * std::sqrt(p * (1 - p) / n));
  }
}

static void test_own_messages_kept()
{
  Filter f = make("robot1", 1.0);
  CHECK(!f.drop("frontier_bids", "robot1", 10.0));
  CHECK(f.drop("frontier_bids", "robot2", 10.0));
}

// Same seed -> same drops; another seed -> different drops.
static void test_repeatable()
{
  Filter a = make("robot1", 0.5, 3), b = make("robot1", 0.5, 3), c = make("robot1", 0.5, 4);
  int same_ab = 0, same_ac = 0;
  for (int i = 0; i < 2000; ++i) {
    const bool da = a.drop("peer_heartbeat", "robot2", 1.0);
    same_ab += (da == b.drop("peer_heartbeat", "robot2", 1.0));
    same_ac += (da == c.drop("peer_heartbeat", "robot2", 1.0));
  }
  CHECK(same_ab == 2000);
  CHECK(same_ac < 1200);   // ~1000 expected for independent streams
}

// Two nodes of one robot, same stamp key -> same verdict (one network link).
// Another robot receiving the same message decides independently.
static void test_consistent_per_robot()
{
  Filter auction = make("robot1", 0.5), selection = make("robot1", 0.5), other = make("robot3", 0.5);
  int agree = 0, agree_other = 0;
  for (uint64_t stamp = 1000; stamp < 3000; ++stamp) {
    const bool d1 = auction.drop("active_frontier", "robot2", 1.0, stamp);
    agree += (d1 == selection.drop("active_frontier", "robot2", 1.0, stamp));
    agree_other += (d1 == other.drop("active_frontier", "robot2", 1.0, stamp));
  }
  CHECK(agree == 2000);
  CHECK(agree_other < 1200);
}

// Window: the disconnected robot hears nobody and nobody hears it; others
// still hear each other; outside the window nothing is dropped.
static void test_disconnect_window()
{
  Params prm; prm.disconnect_robot = "robot2"; prm.disconnect_start = 100.0; prm.disconnect_duration = 60.0;
  Filter r1, r2; r1.configure("robot1", prm); r2.configure("robot2", prm);
  CHECK(r1.enabled());
  CHECK(!r1.drop("frontier_bids", "robot2", 99.9));
  CHECK(r1.check("frontier_bids", "robot2", 100.0) == Verdict::DropDisconnect);
  CHECK(r2.drop("frontier_bids", "robot1", 130.0));
  CHECK(r2.drop("frontier_bids", "robot3", 159.9));
  CHECK(!r1.drop("frontier_bids", "robot3", 130.0));
  CHECK(!r1.drop("frontier_bids", "robot2", 160.0));
  CHECK(r1.counters().at("frontier_bids").dropped_disconnect == 1);
}

int main()
{
  test_off_by_default();
  test_rate();
  test_own_messages_kept();
  test_repeatable();
  test_consistent_per_robot();
  test_disconnect_window();
  if (failures) { std::printf("%d check(s) failed\n", failures); return 1; }
  std::printf("message_loss: all tests passed\n");
  return 0;
}
