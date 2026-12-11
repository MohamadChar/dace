/*
 * Peer and self masking for decentralized multi-robot slam_toolbox.
 *
 * Pure geometry, no ROS types, so it can be unit-tested on its own.
 * All poses are 2D (x, y, yaw) in one shared frame (the common odometry
 * frame); all points handed to maskNear() are in the scan's own frame.
 */

#ifndef SLAM_TOOLBOX__PEER_MASKING_HPP_
#define SLAM_TOOLBOX__PEER_MASKING_HPP_

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace slam_toolbox
{
namespace peer_masking
{

struct Pose2D
{
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
};

/** a (+) b: b is expressed in a's frame; the result is in a's parent frame.
 *  Used for sensor pose = robot base pose (+) scanner offset.
 */
inline Pose2D compose(const Pose2D & a, const Pose2D & b)
{
  const double c = std::cos(a.yaw);
  const double s = std::sin(a.yaw);
  return Pose2D{a.x + c * b.x - s * b.y, a.y + s * b.x + c * b.y, a.yaw + b.yaw};
}

/** A point (px, py) of the parent frame, expressed in `frame`. */
inline std::pair<double, double> toFrame(const Pose2D & frame, double px, double py)
{
  const double dx = px - frame.x;
  const double dy = py - frame.y;
  const double c = std::cos(frame.yaw);
  const double s = std::sin(frame.yaw);
  return {c * dx + s * dy, -s * dx + c * dy};
}

/** Sets every valid beam whose end point lies within `radius` of one of
 *  `points` (scan frame) to 0.0. 0.0 is below range_min, so Karto skips the
 *  beam entirely: no occupied cell and no free-space carving. Setting
 *  range_max instead would ray-trace through the robot and erase what is
 *  behind it. Invalid beams (inf, nan, outside [range_min, range_max]) are
 *  left untouched. Returns the number of beams masked.
 */
inline std::size_t maskNear(
  std::vector<float> & ranges, double angle_min, double angle_increment,
  double range_min, double range_max,
  const std::vector<std::pair<double, double>> & points, double radius)
{
  if (points.empty() || radius <= 0.0) {
    return 0;
  }
  const double r2 = radius * radius;
  std::size_t masked = 0;
  for (std::size_t i = 0; i < ranges.size(); ++i) {
    const float r = ranges[i];
    if (!std::isfinite(r) || r < range_min || r > range_max) {
      continue;
    }
    const double a = angle_min + static_cast<double>(i) * angle_increment;
    const double x = r * std::cos(a);
    const double y = r * std::sin(a);
    for (const auto & p : points) {
      const double dx = x - p.first;
      const double dy = y - p.second;
      if (dx * dx + dy * dy <= r2) {
        ranges[i] = 0.0f;
        ++masked;
        break;
      }
    }
  }
  return masked;
}

}  // namespace peer_masking
}  // namespace slam_toolbox

#endif  // SLAM_TOOLBOX__PEER_MASKING_HPP_