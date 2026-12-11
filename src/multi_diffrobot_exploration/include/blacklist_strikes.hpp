// Strike counter for failed frontier goals (ROS-free, header only).
//
// Every failed goal is a "strike" against its location. Failures closer than
// `radius` to an earlier strike count as the same place (a frontier centroid
// moves a few centimetres between detections). Once a place has
// `max_strikes` failures, add() returns true for it (also for every later
// failure there, e.g. a drifted centroid): the caller then blacklists that
// entry for good instead of for the usual timeout.
//
// max_strikes <= 0 disables the counter: add() always returns false, so the
// behaviour is exactly the timeout-only blacklist (the simulation default).
#pragma once

#include <cmath>
#include <vector>

namespace blacklist_strikes {

struct Params {
  int max_strikes = 0;   // 0 = off
  double radius = 0.5;   // m; failures closer than this are the same place
};

struct Place {
  double x;
  double y;
  int strikes;
};

class Counter {
public:
  void configure(const Params & p) { params_ = p; places_.clear(); }
  bool enabled() const { return params_.max_strikes > 0; }

  // Records one failure at (x, y). Returns true if the place now has at least
  // max_strikes failures.
  bool add(double x, double y)
  {
    if (!enabled()) { return false; }
    for (auto & pl : places_) {
      if (std::hypot(pl.x - x, pl.y - y) < params_.radius) {
        ++pl.strikes;
        return pl.strikes >= params_.max_strikes;
      }
    }
    places_.push_back({x, y, 1});
    return params_.max_strikes <= 1;
  }

  // Strikes recorded for the place containing (x, y); 0 if none.
  int strikes(double x, double y) const
  {
    for (const auto & pl : places_) {
      if (std::hypot(pl.x - x, pl.y - y) < params_.radius) { return pl.strikes; }
    }
    return 0;
  }

private:
  Params params_;
  std::vector<Place> places_;
};

}  // namespace blacklist_strikes
