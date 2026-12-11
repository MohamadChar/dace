/*
 * Decentralized multirobot_slam_toolbox
 * Copyright Work Modifications (c) 2025, Achala Athukorala
 *
 * THE WORK (AS DEFINED BELOW) IS PROVIDED UNDER THE TERMS OF THIS CREATIVE
 * COMMONS PUBLIC LICENSE ("CCPL" OR "LICENSE"). THE WORK IS PROTECTED BY
 * COPYRIGHT AND/OR OTHER APPLICABLE LAW. ANY USE OF THE WORK OTHER THAN AS
 * AUTHORIZED UNDER THIS LICENSE OR COPYRIGHT LAW IS PROHIBITED.
 *
 * BY EXERCISING ANY RIGHTS TO THE WORK PROVIDED HERE, YOU ACCEPT AND AGREE TO
 * BE BOUND BY THE TERMS OF THIS LICENSE. THE LICENSOR GRANTS YOU THE RIGHTS
 * CONTAINED HERE IN CONSIDERATION OF YOUR ACCEPTANCE OF SUCH TERMS AND
 * CONDITIONS.
 *
 */

#ifndef SLAM_TOOLBOX__SLAM_TOOLBOX_DECENTRALIZED_MULTIROBOT_HPP_
#define SLAM_TOOLBOX__SLAM_TOOLBOX_DECENTRALIZED_MULTIROBOT_HPP_

#include <map>
#include <memory>
#include <string>
#include <utility>

#include <boost/thread.hpp>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "slam_toolbox/slam_toolbox_common.hpp"
#include "slam_toolbox/toolbox_msgs.hpp"

namespace slam_toolbox
{

class DecentralizedMultiRobotSlamToolbox : public SlamToolbox
{
public:
  explicit DecentralizedMultiRobotSlamToolbox(rclcpp::NodeOptions);
  ~DecentralizedMultiRobotSlamToolbox() {}

protected:
  LocalizedRangeScan * addExternalScan(
    LaserRangeFinder * laser,
    const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan,
    Pose2 & odom_pose);
  void publishLocalizedScan(
    const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan,
    const Pose2 & offset,
    const Pose2 & pose, const Matrix3 & cov,
    const rclcpp::Time & t);

  /** Discards laser returns that landed on a known peer robot's body.
   *  Modifies the scan in place; returns true if any beam was masked.
   */
  bool maskPeerReturns(sensor_msgs::msg::LaserScan & scan);

  /** Discards returns in a scan received from a peer that landed on this
   *  robot's own body (within self_mask_radius_ of this robot's own pose at
   *  the scan's time stamp). Modifies the scan in place; returns the number
   *  of beams masked, or -1 if this robot's pose at that time is unknown
   *  (the scan is then left unchanged).
   */
  long maskSelfReturns(
    sensor_msgs::msg::LaserScan & scan,
    const slam_toolbox::msg::LocalizedLaserScan & localized_scan);

  /** Stores a peer's position if it is newer than the one already known. */
  void updatePeerPose(const std::string & ns, double x, double y, double stamp_sec);

  /** Publishes this robot's own pose on the shared peer pose topic (timer). */
  void publishOwnPose();
  void peerPoseCallback(geometry_msgs::msg::PoseStamped::ConstSharedPtr msg);

  // callbacks
  void laserCallback(sensor_msgs::msg::LaserScan::ConstSharedPtr scan) override;
  bool deserializePoseGraphCallback(
    const std::shared_ptr<rmw_request_id_t> request_header,
    const std::shared_ptr<slam_toolbox::srv::DeserializePoseGraph::Request> req,
    std::shared_ptr<slam_toolbox::srv::DeserializePoseGraph::Response> resp) override;
  void localizedScanCallback(
    slam_toolbox::msg::LocalizedLaserScan::ConstSharedPtr localized_scan);
  LaserRangeFinder * getLaser(
    const slam_toolbox::msg::LocalizedLaserScan::ConstSharedPtr localized_scan);
  using SlamToolbox::getLaser;

  std::shared_ptr<rclcpp::Publisher<slam_toolbox::msg::LocalizedLaserScan>> localized_scan_pub_;
  rclcpp::Subscription<slam_toolbox::msg::LocalizedLaserScan>::SharedPtr localized_scan_sub_;
  std::string localized_scan_topic_;
  std::string host_ns_;

  /** Last known position of each peer, keyed by namespace, in the shared
   *  odometry frame, with the sim time it refers to. Populated from incoming
   *  LocalizedLaserScan and peer pose messages; the newest one wins. Never
   *  expires: a failed robot stays where it stopped, so its last pose is
   *  still correct.
   */
  struct PeerPose
  {
    double x;
    double y;
    double stamp;  // seconds
  };
  std::map<std::string, PeerPose> peer_odom_poses_;
  boost::mutex peer_mutex_;
  double peer_radius_{0.35};

  /** Self masking (scans received from peers). 0 disables it. */
  double self_mask_radius_{0.35};
  /** Max. difference between the scan's time stamp and the newest own pose
   *  if the pose at the exact time stamp is not available. */
  double self_mask_max_pose_age_{0.5};

  /** Fresh peer poses on a shared topic. Rate 0 disables publishing. */
  std::string peer_pose_topic_;
  double peer_pose_rate_{10.0};
  std::shared_ptr<rclcpp::Publisher<geometry_msgs::msg::PoseStamped>> peer_pose_pub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr peer_pose_sub_;
  rclcpp::TimerBase::SharedPtr peer_pose_timer_;
  rclcpp::TimerBase::SharedPtr stats_timer_;

  /** Counters for the periodic summary log line (guarded by stats_mutex_). */
  boost::mutex stats_mutex_;
  std::size_t stat_peer_masked_beams_{0};
  std::size_t stat_self_masked_beams_{0};
  std::size_t stat_self_masked_scans_{0};
  std::size_t stat_self_mask_skipped_{0};
  std::size_t stat_peer_pose_msgs_{0};
  void logMaskStats();
};

}  // namespace slam_toolbox

#endif   // SLAM_TOOLBOX__SLAM_TOOLBOX_DECENTRALIZED_MULTIROBOT_HPP_