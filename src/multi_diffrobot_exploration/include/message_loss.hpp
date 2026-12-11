#pragma once
// Simulated message loss for the robustness experiments. Off by default.
//
// Every robot drops incoming coordination messages from its peers:
//   - at random, each message independently with probability drop_prob;
//   - all of them during a disconnection window: while it lasts, the robot
//     `disconnect_robot` hears nobody and nobody hears it.
// A robot never drops its own messages. SLAM traffic is not filtered.
//
// Repeatable: drops come from a hash of (seed, receiver, sender, topic, key),
// so a run with the same seed drops the same messages. For topics read by
// several nodes of one robot (/active_frontier), pass the message's own stamp
// as the key: every node of the receiving robot then gets the same verdict,
// as if the robot's network link had lost the message. For topics read by one
// node only, the key is a per-topic message counter.
//
// No ROS types: unit-testable on its own (test/test_message_loss.cpp).

#include <cstdint>
#include <map>
#include <sstream>
#include <string>

namespace message_loss
{

struct Params
{
  double drop_prob = 0.0;          // 0..1, per message
  uint64_t seed = 0;               // run_batch sets this to the run's seed
  std::string disconnect_robot;    // empty = no disconnection window
  double disconnect_start = 0.0;   // s, sim time
  double disconnect_duration = 0.0;  // s; <= 0 = no window
};

enum class Verdict { Keep, DropRandom, DropDisconnect };

struct Counters
{
  uint64_t received = 0;            // from peers, before filtering
  uint64_t dropped_random = 0;
  uint64_t dropped_disconnect = 0;
};

// FNV-1a over a string, then mixed in; stable across processes and builds
// (std::hash is not guaranteed to be).
inline uint64_t mix(uint64_t h, uint64_t v)
{
  // splitmix64 finaliser on h ^ v
  uint64_t z = h ^ (v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2));
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}
inline uint64_t mixString(uint64_t h, const std::string & s)
{
  uint64_t f = 0xCBF29CE484222325ULL;
  for (unsigned char c : s) { f ^= c; f *= 0x100000001B3ULL; }
  return mix(h, f);
}

class Filter
{
public:
  void configure(const std::string & my_id, const Params & p) { my_id_ = my_id; p_ = p; }

  bool enabled() const
  {
    return p_.drop_prob > 0.0 || (!p_.disconnect_robot.empty() && p_.disconnect_duration > 0.0);
  }

  bool inDisconnectWindow(double now_s) const
  {
    return !p_.disconnect_robot.empty() && p_.disconnect_duration > 0.0 &&
           now_s >= p_.disconnect_start && now_s < p_.disconnect_start + p_.disconnect_duration;
  }

  // Decides one incoming message. key: the message stamp in ns (consistent
  // across this robot's nodes) or 0 to use a per-topic counter.
  Verdict check(const std::string & topic, const std::string & sender, double now_s, uint64_t key = 0)
  {
    if (sender.empty() || sender == my_id_) { return Verdict::Keep; }
    Counters & c = counters_[topic];
    c.received++;
    if (inDisconnectWindow(now_s) && (sender == p_.disconnect_robot || my_id_ == p_.disconnect_robot)) {
      c.dropped_disconnect++;
      return Verdict::DropDisconnect;
    }
    if (p_.drop_prob <= 0.0) { return Verdict::Keep; }
    if (key == 0) { key = ++sequence_[topic]; }
    if (uniform(topic, sender, key) < p_.drop_prob) {
      c.dropped_random++;
      return Verdict::DropRandom;
    }
    return Verdict::Keep;
  }
  bool drop(const std::string & topic, const std::string & sender, double now_s, uint64_t key = 0)
  {
    return check(topic, sender, now_s, key) != Verdict::Keep;
  }

  // Deterministic number in [0, 1) for this receiver, sender, topic and key.
  double uniform(const std::string & topic, const std::string & sender, uint64_t key) const
  {
    uint64_t h = mix(0x6D6573736167656CULL, p_.seed);
    h = mixString(h, my_id_);
    h = mixString(h, sender);
    h = mixString(h, topic);
    h = mix(h, key);
    return static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);   // 53 bits
  }

  const std::map<std::string, Counters> & counters() const { return counters_; }

  // One line for the log, per topic: received and dropped counts.
  std::string summary() const
  {
    std::ostringstream s;
    bool first = true;
    for (const auto & kv : counters_) {
      if (!first) { s << "; "; }
      first = false;
      s << kv.first << " received " << kv.second.received << ", dropped " << kv.second.dropped_random
        << " random + " << kv.second.dropped_disconnect << " disconnect";
    }
    return s.str();
  }

private:
  std::string my_id_;
  Params p_;
  std::map<std::string, Counters> counters_;
  std::map<std::string, uint64_t> sequence_;
};

}  // namespace message_loss
