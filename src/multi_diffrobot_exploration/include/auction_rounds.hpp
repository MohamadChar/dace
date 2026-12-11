#pragma once
// auction_rounds.hpp
//
// Decentralised auction rounds, without a central clock node.
//
// Every robot derives the round from the shared clock (sim time, or chrony-
// synced time on real robots):
//
//     round  = floor(t / round_period)
//     offset = t - round * round_period
//
//   |<----- bid_window ----->|<- guard ->|<---------- rest of round ---------->|
//   ^ round starts: bid       ^ no new    ^ deadline: evaluate with whatever
//                               bids        arrived (if not already closed early)
//
// A round closes EARLY as soon as every expected bidder has either bid or
// abstained, so most rounds finish within one message round-trip.
//
// Membership comes from peer heartbeats. Each robot tracks its peers locally;
// nobody holds a global list. Robots can join and leave at any time:
//   - joining: a robot announces itself and bids from `from_round`, which is
//     at least one full round away, so every peer knows to expect it;
//   - leaving cleanly: heartbeat says participating = false;
//   - crashing: peers drop it after heartbeat_timeout.
//
// No ROS types in here, times are seconds (double), so it can be unit-tested
// and simulated without a ROS install.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace auction_rounds
{

struct Params
{
  double round_period = 2.0;      // s
  double bid_window = 0.8;        // s from round start in which a robot may start bidding
  double guard = 0.2;             // s between bid window and deadline; must exceed clock skew + latency
  int join_delay_rounds = 1;      // full rounds a new robot announces itself before its first bid
  double heartbeat_timeout = 3.0; // s without a heartbeat before a peer is dropped
  int expected_robots = 0;        // startup: wait until this many robots (self included) are ready; 0 = don't wait
  double startup_grace = 10.0;    // s; stop waiting for expected_robots after this
};

struct Slot
{
  uint64_t round = 0;
  double offset = 0.0;
  bool bidding_open = false;      // still allowed to start bidding this round
  bool deadline_passed = false;   // evaluate now, with or without all bids
};

inline Slot slotAt(double t, const Params & p)
{
  Slot s;
  if (t < 0.0) { t = 0.0; }
  const double r = std::floor(t / p.round_period);
  s.round = static_cast<uint64_t>(r);
  s.offset = t - r * p.round_period;
  s.bidding_open = s.offset < p.bid_window;
  s.deadline_passed = s.offset >= p.bid_window + p.guard;
  return s;
}

// What a robot announces about itself.
struct Heartbeat
{
  bool ready = false;            // has frontier data
  bool participating = false;    // bids in rounds >= from_round
  uint64_t from_round = 0;
  int64_t abstain_round = -1;    // latest round it sat out (-1: none)
};

enum class Action { None, StartBidding, Evaluate };

struct TickResult
{
  Action action = Action::None;
  uint64_t round = 0;
  bool new_round = false;
  bool dropped_round = false;          // previous round ended while still bidding (tick stalled)
  uint64_t dropped_round_id = 0;
  bool started_participating = false;  // startup wait just ended; announce it
  bool abstained = false;              // auto-abstained (bid window missed); announce it
  bool closed_early = false;           // Evaluate before the deadline: all expected bids were in
  std::vector<std::string> peers_lost;
  std::set<std::string> expected;      // Evaluate: robots that should have bid or abstained
  std::set<std::string> missing;       // Evaluate: expected robots with neither a bid nor an abstain
};

class RoundScheduler
{
public:
  void configure(const std::string & my_id, const Params & p)
  {
    my_id_ = my_id;
    p_ = p;
  }

  // ---- this robot ----
  void setReady(double now)
  {
    if (!ready_) { ready_ = true; ready_since_ = now; }
  }
  // Exploration over for this robot: stop bidding, tell peers not to wait.
  void setFinished() { finished_ = true; }

  bool ready() const { return ready_; }
  bool participating() const { return started_ && !finished_; }
  bool finished() const { return finished_; }
  uint64_t fromRound() const { return my_from_round_; }
  uint64_t currentRound() const { return round_; }

  Heartbeat heartbeat() const
  {
    Heartbeat hb;
    hb.ready = ready_ && !finished_;
    hb.participating = participating();
    hb.from_round = my_from_round_;
    hb.abstain_round = my_abstain_round_;
    return hb;
  }

  // My bid for the current round went out.
  void bidPlaced() { responded_[round_].insert(my_id_); }

  // Sitting out the current round (no frontier to bid on). Announce it with a
  // heartbeat right away so peers can close the round without waiting.
  void abstain()
  {
    my_abstain_round_ = static_cast<int64_t>(round_);
    responded_[round_].insert(my_id_);
    state_ = State::Done;
  }

  // ---- peers ----
  void onHeartbeat(const std::string & id, const Heartbeat & hb, double now)
  {
    if (id.empty() || id == my_id_) { return; }
    peers_[id] = Peer{now, hb};
    if (hb.abstain_round >= 0) { responded_[static_cast<uint64_t>(hb.abstain_round)].insert(id); }
  }

  void onBid(const std::string & id, uint64_t round)
  {
    if (id.empty()) { return; }
    responded_[round].insert(id);
  }

  // Robots that must bid (or abstain) in `round`: every live participant
  // whose from_round has come, this robot included.
  std::set<std::string> expectedBidders(uint64_t round) const
  {
    std::set<std::string> out;
    if (participating() && my_from_round_ <= round) { out.insert(my_id_); }
    for (const auto & kv : peers_) {
      if (kv.second.hb.participating && kv.second.hb.from_round <= round) { out.insert(kv.first); }
    }
    return out;
  }

  size_t livePeers() const { return peers_.size(); }

  size_t readyRobots() const
  {
    size_t n = ready_ ? 1 : 0;
    for (const auto & kv : peers_) { if (kv.second.hb.ready) { n++; } }
    return n;
  }

  // Call often (tens of ms). Returns at most one action.
  TickResult tick(double now)
  {
    TickResult res;
    const Slot s = slotAt(now, p_);

    // Drop silent peers.
    for (auto it = peers_.begin(); it != peers_.end(); ) {
      if (now - it->second.last_seen > p_.heartbeat_timeout) {
        res.peers_lost.push_back(it->first);
        it = peers_.erase(it);
      } else { ++it; }
    }

    // Startup: once ready (and enough robots are, or the grace ran out),
    // start participating after join_delay_rounds full rounds of announcing.
    if (ready_ && !started_ && !finished_) {
      const bool enough = p_.expected_robots <= 0 ||
                          readyRobots() >= static_cast<size_t>(p_.expected_robots);
      if (enough || now - ready_since_ >= p_.startup_grace) {
        started_ = true;
        my_from_round_ = s.round + 1 + static_cast<uint64_t>(std::max(0, p_.join_delay_rounds));
        res.started_participating = true;
      }
    }

    // Round boundary.
    if (!have_round_ || s.round != round_) {
      if (have_round_ && state_ == State::Bidding) {
        res.dropped_round = true;
        res.dropped_round_id = round_;
      }
      round_ = s.round;
      have_round_ = true;
      state_ = State::Idle;
      res.new_round = true;
      // Keep the previous round and any future ones (a peer whose clock runs
      // slightly ahead may already be bidding in the next round).
      for (auto it = responded_.begin(); it != responded_.end(); ) {
        if (it->first + 1 < round_) { it = responded_.erase(it); } else { ++it; }
      }
    }
    res.round = round_;

    const bool my_turn = participating() && round_ >= my_from_round_;

    if (state_ == State::Idle && my_turn) {
      if (s.bidding_open) {
        state_ = State::Bidding;
        res.action = Action::StartBidding;
        return res;
      }
      // Missed the window (node stalled): abstain so peers don't wait for us.
      abstain();
      res.abstained = true;
      return res;
    }

    if (state_ == State::Bidding) {
      std::set<std::string> expected = expectedBidders(round_);
      std::set<std::string> missing;
      const auto it = responded_.find(round_);
      for (const auto & id : expected) {
        if (it == responded_.end() || it->second.count(id) == 0) { missing.insert(id); }
      }
      if (missing.empty() || s.deadline_passed) {
        state_ = State::Done;
        res.action = Action::Evaluate;
        res.closed_early = !s.deadline_passed;
        res.expected = std::move(expected);
        res.missing = std::move(missing);
      }
    }
    return res;
  }

private:
  enum class State { Idle, Bidding, Done };
  struct Peer
  {
    double last_seen;
    Heartbeat hb;
  };

  std::string my_id_;
  Params p_;

  bool ready_ = false;
  double ready_since_ = 0.0;
  bool started_ = false;
  bool finished_ = false;
  uint64_t my_from_round_ = 0;
  int64_t my_abstain_round_ = -1;

  bool have_round_ = false;
  uint64_t round_ = 0;
  State state_ = State::Idle;

  std::map<std::string, Peer> peers_;
  std::map<uint64_t, std::set<std::string>> responded_;   // round -> robots that bid or abstained
};

}  // namespace auction_rounds