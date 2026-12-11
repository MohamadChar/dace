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

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>

#include "slam_toolbox/slam_toolbox_decentralized_multirobot.hpp"
#include "slam_toolbox/peer_masking.hpp"

namespace slam_toolbox
{

/*****************************************************************************/
DecentralizedMultiRobotSlamToolbox::DecentralizedMultiRobotSlamToolbox(rclcpp::NodeOptions options)
: SlamToolbox(options)
/*****************************************************************************/
{
  /** For decentralized multi-robot slam, each robot runs a slam_toolbox instance
   *  Each slam_toolbox instace should be run with a unique namespace
   *  This namespace acts as the 'identity' of the particular slam_toolbox instance
   */
  host_ns_ = this->get_namespace(); 
  // Remove namespace leading slash
  if (!host_ns_.empty() && host_ns_.front() == '/') host_ns_.erase(0,1); 
  if (host_ns_.empty()) {
    RCLCPP_ERROR(get_logger(), "This node must run in a non-root namespace (e.g., /robot1).");
    throw std::runtime_error("Namespace required");
  }

  if (!this->has_parameter("scan_share_topic")) {
    this->declare_parameter("scan_share_topic", "/localized_scan");
  }
  localized_scan_topic_ = this->get_parameter("scan_share_topic").as_string();
  RCLCPP_INFO(get_logger(), "Sharing scans on:  %s topic", localized_scan_topic_.c_str());

  /** Radius (metres) around a known peer's base within which laser returns are
   *  discarded before the scan enters the mapper or is shared with peers.
   *  Set this to the robot's circumscribed radius plus a small margin.
   */
  if (!this->has_parameter("peer_radius")) {
    this->declare_parameter("peer_radius", 0.35);
  }
  peer_radius_ = this->get_parameter("peer_radius").as_double();
  RCLCPP_INFO(get_logger(), "Masking peer returns within %.2f m", peer_radius_);

  /** Radius (metres) around this robot's own base within which returns in
   *  scans received from peers are discarded (a peer's LiDAR hitting this
   *  robot). Uses this robot's own pose at the scan's time stamp, so it does
   *  not depend on how fresh the peers' information about this robot is.
   *  This robot's own LiDAR covers that zone, so a generous radius loses
   *  nothing. 0 disables self masking.
   */
  if (!this->has_parameter("self_mask_radius")) {
    this->declare_parameter("self_mask_radius", 0.35);
  }
  self_mask_radius_ = this->get_parameter("self_mask_radius").as_double();
  if (!this->has_parameter("self_mask_max_pose_age")) {
    this->declare_parameter("self_mask_max_pose_age", 0.5);
  }
  self_mask_max_pose_age_ = this->get_parameter("self_mask_max_pose_age").as_double();
  RCLCPP_INFO(get_logger(), "Masking own body in peer scans within %.2f m", self_mask_radius_);

  /** Each robot publishes its own pose on a shared topic, so peers can mask
   *  it from their scans with a fresh position (shared scans alone only
   *  arrive every ~0.3 m of travel). Rate 0 disables publishing.
   */
  if (!this->has_parameter("peer_pose_topic")) {
    this->declare_parameter("peer_pose_topic", "/peer_pose");
  }
  peer_pose_topic_ = this->get_parameter("peer_pose_topic").as_string();
  if (!this->has_parameter("peer_pose_rate")) {
    this->declare_parameter("peer_pose_rate", 10.0);
  }
  peer_pose_rate_ = this->get_parameter("peer_pose_rate").as_double();

  /** transient_local so a node that starts late still receives the last shared
   *  scan from a peer that is already stationary, and therefore learns its pose.
   */
  auto share_qos = rclcpp::QoS(rclcpp::KeepLast(10)).transient_local();

  localized_scan_pub_ = this->create_publisher<slam_toolbox::msg::LocalizedLaserScan>(
    localized_scan_topic_, share_qos);
  localized_scan_sub_ = this->create_subscription<slam_toolbox::msg::LocalizedLaserScan>(
    localized_scan_topic_, share_qos, std::bind(
      &DecentralizedMultiRobotSlamToolbox::localizedScanCallback,
      this, std::placeholders::_1));

  auto pose_qos = rclcpp::QoS(rclcpp::KeepLast(10));
  peer_pose_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
    peer_pose_topic_, pose_qos);
  peer_pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
    peer_pose_topic_, pose_qos, std::bind(
      &DecentralizedMultiRobotSlamToolbox::peerPoseCallback,
      this, std::placeholders::_1));

  /** Both timers run on the node clock (sim time in simulation), so they
   *  keep their rate relative to the simulation if it runs slower.
   */
  if (peer_pose_rate_ > 0.0) {
    peer_pose_timer_ = rclcpp::create_timer(
      this->get_node_base_interface(), this->get_node_timers_interface(),
      this->get_clock(), rclcpp::Duration::from_seconds(1.0 / peer_pose_rate_),
      std::bind(&DecentralizedMultiRobotSlamToolbox::publishOwnPose, this));
    RCLCPP_INFO(
      get_logger(), "Sharing own pose on: %s topic at %.1f Hz",
      peer_pose_topic_.c_str(), peer_pose_rate_);
  }
  stats_timer_ = rclcpp::create_timer(
    this->get_node_base_interface(), this->get_node_timers_interface(),
    this->get_clock(), rclcpp::Duration::from_seconds(30.0),
    std::bind(&DecentralizedMultiRobotSlamToolbox::logMaskStats, this));
}

/*****************************************************************************/
void DecentralizedMultiRobotSlamToolbox::laserCallback(
  sensor_msgs::msg::LaserScan::ConstSharedPtr scan)
/*****************************************************************************/
{
  /** Remove returns that landed on a known peer robot's body before this scan
   *  reaches the mapper or gets shared. Done here so the peer is absent from
   *  our own map and from every peer map we contribute to.
   */
  auto masked = std::make_shared<sensor_msgs::msg::LaserScan>(*scan);
  maskPeerReturns(*masked);
  scan = masked;

  // store scan header
  scan_header = scan->header;
  // no odom info
  Pose2 pose;
  if (!pose_helper_->getOdomPose(pose, scan->header.stamp)) {
    RCLCPP_WARN(get_logger(), "Failed to compute odom pose");
    return;
  }

  // ensure the laser can be used
  LaserRangeFinder * laser = getLaser(scan);

  if (!laser) {
    RCLCPP_WARN(
      get_logger(), "Failed to create laser device for"
      " %s; discarding scan", scan->header.frame_id.c_str());
    return;
  }

  // Note: When paused, only host scan processing will be paused.
  // Scan data from peers will still be processed -> refer to localizedScanCallback
  if (shouldProcessScan(scan, pose)) {
    LocalizedRangeScan * range_scan = addScan(laser, scan, pose);
    if (range_scan != nullptr) {
      Matrix3 covariance;
      covariance.SetToIdentity();
      publishLocalizedScan(
        scan, laser->GetOffsetPose(),
        range_scan->GetOdometricPose(), covariance, scan->header.stamp);
    }
  }
}

/*****************************************************************************/
bool DecentralizedMultiRobotSlamToolbox::maskPeerReturns(
  sensor_msgs::msg::LaserScan & scan)
/*****************************************************************************/
{
  // Copy the peer positions first, so the TF wait below does not block the
  // peer pose and shared scan callbacks.
  std::vector<std::pair<double, double>> peers_odom;
  {
    boost::mutex::scoped_lock lock(peer_mutex_);
    for (const auto & kv : peer_odom_poses_) {
      peers_odom.emplace_back(kv.second.x, kv.second.y);
    }
  }
  if (peers_odom.empty()) {
    return false;
  }

  /** Peer poses are cached in the shared odometry frame, so they stay valid
   *  regardless of how either pose graph shifts under optimization.
   */
  geometry_msgs::msg::TransformStamped t;
  try {
    t = tf_->lookupTransform(
      scan.header.frame_id, odom_frame_, scan.header.stamp,
      tf2::durationFromSec(0.1));
  } catch (const tf2::TransformException & e) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "Peer mask: no %s -> %s transform (%s)",
      odom_frame_.c_str(), scan.header.frame_id.c_str(), e.what());
    return false;
  }

  tf2::Transform odom_to_laser;
  tf2::fromMsg(t.transform, odom_to_laser);
  std::vector<std::pair<double, double>> peers;
  for (const auto & po : peers_odom) {
    tf2::Vector3 p = odom_to_laser * tf2::Vector3(po.first, po.second, 0.0);
    peers.emplace_back(p.x(), p.y());
  }

  const std::size_t masked = peer_masking::maskNear(
    scan.ranges, scan.angle_min, scan.angle_increment,
    scan.range_min, scan.range_max, peers, peer_radius_);
  if (masked > 0) {
    boost::mutex::scoped_lock lock(stats_mutex_);
    stat_peer_masked_beams_ += masked;
  }
  return masked > 0;
}

/*****************************************************************************/
long DecentralizedMultiRobotSlamToolbox::maskSelfReturns(
  sensor_msgs::msg::LaserScan & scan,
  const slam_toolbox::msg::LocalizedLaserScan & localized_scan)
/*****************************************************************************/
{
  if (self_mask_radius_ <= 0.0 || !tf_) {
    return 0;
  }

  /** This robot's own pose in the shared odometry frame at the time the peer
   *  took the scan. If that exact time is not in the TF buffer (the scan is
   *  slightly newer than our latest odometry, or very old, e.g. replayed to a
   *  late joiner), fall back to the newest pose only if it is close enough
   *  in time; otherwise leave the scan unchanged.
   */
  geometry_msgs::msg::TransformStamped t;
  bool have_pose = false;
  try {
    t = tf_->lookupTransform(
      odom_frame_, base_frame_, scan.header.stamp, tf2::durationFromSec(0.0));
    have_pose = true;
  } catch (const tf2::TransformException &) {
  }
  if (!have_pose) {
    try {
      t = tf_->lookupTransform(
        odom_frame_, base_frame_, tf2::TimePointZero, tf2::durationFromSec(0.0));
      const double age = std::fabs(
        rclcpp::Time(t.header.stamp).seconds() - rclcpp::Time(scan.header.stamp).seconds());
      have_pose = age <= self_mask_max_pose_age_;
    } catch (const tf2::TransformException &) {
    }
  }
  if (!have_pose) {
    return -1;
  }

  /** Sensor pose of the peer when it took the scan: its base pose (+) the
   *  scanner offset, both as shared in the message.
   */
  tf2::Quaternion q_base, q_offset;
  tf2::convert(localized_scan.pose.pose.pose.orientation, q_base);
  tf2::convert(localized_scan.scanner_offset.transform.rotation, q_offset);
  const peer_masking::Pose2D base{
    localized_scan.pose.pose.pose.position.x,
    localized_scan.pose.pose.pose.position.y,
    tf2::getYaw(q_base)};
  const peer_masking::Pose2D offset{
    localized_scan.scanner_offset.transform.translation.x,
    localized_scan.scanner_offset.transform.translation.y,
    tf2::getYaw(q_offset)};
  const peer_masking::Pose2D sensor = peer_masking::compose(base, offset);

  const std::vector<std::pair<double, double>> me{
    peer_masking::toFrame(sensor, t.transform.translation.x, t.transform.translation.y)};
  return static_cast<long>(peer_masking::maskNear(
           scan.ranges, scan.angle_min, scan.angle_increment,
           scan.range_min, scan.range_max, me, self_mask_radius_));
}

/*****************************************************************************/
void DecentralizedMultiRobotSlamToolbox::updatePeerPose(
  const std::string & ns, double x, double y, double stamp_sec)
/*****************************************************************************/
{
  boost::mutex::scoped_lock lock(peer_mutex_);
  auto it = peer_odom_poses_.find(ns);
  if (it == peer_odom_poses_.end() || stamp_sec >= it->second.stamp) {
    peer_odom_poses_[ns] = PeerPose{x, y, stamp_sec};
  }
}

/*****************************************************************************/
void DecentralizedMultiRobotSlamToolbox::publishOwnPose()
/*****************************************************************************/
{
  if (!tf_ || !peer_pose_pub_) {
    return;  // not configured yet
  }
  geometry_msgs::msg::TransformStamped t;
  try {
    t = tf_->lookupTransform(
      odom_frame_, base_frame_, tf2::TimePointZero, tf2::durationFromSec(0.0));
  } catch (const tf2::TransformException &) {
    return;  // no odometry yet
  }

  geometry_msgs::msg::PoseStamped msg;
  msg.header.stamp = t.header.stamp;
  // Sender identity in the frame name, like the shared scans: "<ns>/<odom frame>"
  msg.header.frame_id = (*(odom_frame_.cbegin()) == '/') ?
    host_ns_ + odom_frame_ :
    host_ns_ + "/" + odom_frame_;
  msg.pose.position.x = t.transform.translation.x;
  msg.pose.position.y = t.transform.translation.y;
  msg.pose.position.z = 0.0;
  msg.pose.orientation = t.transform.rotation;
  peer_pose_pub_->publish(msg);
}

/*****************************************************************************/
void DecentralizedMultiRobotSlamToolbox::peerPoseCallback(
  geometry_msgs::msg::PoseStamped::ConstSharedPtr msg)
/*****************************************************************************/
{
  const std::string ns = msg->header.frame_id.substr(0, msg->header.frame_id.find('/'));
  if (ns.empty() || ns == host_ns_) {
    return;  // ignore our own messages
  }
  updatePeerPose(
    ns, msg->pose.position.x, msg->pose.position.y,
    rclcpp::Time(msg->header.stamp).seconds());
  boost::mutex::scoped_lock lock(stats_mutex_);
  ++stat_peer_pose_msgs_;
}

/*****************************************************************************/
void DecentralizedMultiRobotSlamToolbox::logMaskStats()
/*****************************************************************************/
{
  std::size_t peers = 0;
  {
    boost::mutex::scoped_lock lock(peer_mutex_);
    peers = peer_odom_poses_.size();
  }
  boost::mutex::scoped_lock lock(stats_mutex_);
  if (peers == 0 && stat_peer_masked_beams_ == 0 && stat_self_masked_beams_ == 0) {
    return;  // nothing to report yet
  }
  // Totals since start; the last line of a run is the run's total.
  RCLCPP_INFO(
    get_logger(),
    "Ghost masking totals: peers known %zu, peer pose msgs %zu, "
    "peer-masked beams %zu (own scans), self-masked beams %zu in %zu peer scans, "
    "self mask skipped (no own pose) %zu",
    peers, stat_peer_pose_msgs_, stat_peer_masked_beams_,
    stat_self_masked_beams_, stat_self_masked_scans_, stat_self_mask_skipped_);
}

/*****************************************************************************/
void DecentralizedMultiRobotSlamToolbox::localizedScanCallback(
  slam_toolbox::msg::LocalizedLaserScan::ConstSharedPtr localized_scan)
{
  std::string scan_ns = localized_scan->scan.header.frame_id.substr(
    0, localized_scan->scan.header.frame_id.find('/'));
  if (scan_ns == host_ns_) {
    return;  // Ignore callbacks from ourself
  }

  /** Cache the peer's odometric pose. This is what maskPeerReturns() uses to
   *  find the peer in our own scans (the peer pose topic usually has a newer
   *  one; the newest wins).
   */
  updatePeerPose(
    scan_ns,
    localized_scan->pose.pose.pose.position.x,
    localized_scan->pose.pose.pose.position.y,
    rclcpp::Time(localized_scan->pose.header.stamp).seconds());

  /** Remove the returns where the peer's LiDAR hit this robot before the scan
   *  enters our map. Otherwise this robot appears as an obstacle at its own
   *  position, which its own scans cannot clear (it stands on it).
   */
  auto masked_scan = std::make_shared<sensor_msgs::msg::LaserScan>(localized_scan->scan);
  const long self_masked = maskSelfReturns(*masked_scan, *localized_scan);
  {
    boost::mutex::scoped_lock lock(stats_mutex_);
    if (self_masked < 0) {
      ++stat_self_mask_skipped_;
    } else if (self_masked > 0) {
      stat_self_masked_beams_ += static_cast<std::size_t>(self_masked);
      ++stat_self_masked_scans_;
    }
  }
  sensor_msgs::msg::LaserScan::ConstSharedPtr scan = masked_scan;
  tf2::Quaternion quat_tf;
  tf2::convert(localized_scan->pose.pose.pose.orientation, quat_tf);
  Pose2 pose(localized_scan->pose.pose.pose.position.x,
    localized_scan->pose.pose.pose.position.y,
    tf2::getYaw(quat_tf));

  LaserRangeFinder * laser = getLaser(localized_scan);
  if (!laser) {
    RCLCPP_WARN(
      get_logger(), "Failed to create device for received localizedScanner"
      " %s; discarding scan", scan->header.frame_id.c_str());
    return;
  }
  LocalizedRangeScan * range_scan = addExternalScan(laser, scan, pose);

  if (range_scan != nullptr) {
    // Publish transform
    pose = range_scan->GetCorrectedPose();
    tf2::Quaternion q(0., 0., 0., 1.0);
    geometry_msgs::msg::TransformStamped tf_msg;
    q.setRPY(0., 0., pose.GetHeading());
    tf2::Transform transform(q, tf2::Vector3(pose.GetX(), pose.GetY(), 0.0));
    tf2::toMsg(transform, tf_msg.transform);
    tf_msg.header.frame_id = map_frame_;
    tf_msg.header.stamp = localized_scan->pose.header.stamp;
    tf_msg.child_frame_id = localized_scan->scanner_offset.header.frame_id;
    tfB_->sendTransform(tf_msg);
  }
}

/*****************************************************************************/
LocalizedRangeScan * DecentralizedMultiRobotSlamToolbox::addExternalScan(
  LaserRangeFinder * laser,
  const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan,
  Pose2 & odom_pose)
/*****************************************************************************/
{
  // get our localized range scan
  LocalizedRangeScan * range_scan = getLocalizedRangeScan(
    laser, scan, odom_pose);

  // Add the localized range scan to the smapper
  boost::mutex::scoped_lock lock(smapper_mutex_);
  bool processed = false, update_reprocessing_transform = false;

  Matrix3 covariance;
  covariance.SetToIdentity();

  if (processor_type_ == PROCESS) {
    processed = smapper_->getMapper()->Process(range_scan, &covariance);
  } else if (processor_type_ == PROCESS_FIRST_NODE) {
    processed = smapper_->getMapper()->ProcessAtDock(range_scan, &covariance);
    processor_type_ = PROCESS;
    update_reprocessing_transform = true;
  } else if (processor_type_ == PROCESS_NEAR_REGION) {
    boost::mutex::scoped_lock l(pose_mutex_);
    if (!process_near_pose_) {
      RCLCPP_ERROR(
        get_logger(), "Process near region called without a "
        "valid region request. Ignoring scan.");
      return nullptr;
    }
    range_scan->SetOdometricPose(*process_near_pose_);
    range_scan->SetCorrectedPose(range_scan->GetOdometricPose());
    process_near_pose_.reset(nullptr);
    processed = smapper_->getMapper()->ProcessAgainstNodesNearBy(
      range_scan, false, &covariance);
    update_reprocessing_transform = true;
    processor_type_ = PROCESS;
  } else {
    RCLCPP_FATAL(
      get_logger(), "SlamToolbox: No valid processor type set! Exiting.");
    exit(-1);
  }

  // if successfully processed, create odom to map transformation
  // and add our scan to storage
  if (processed) {
    if (enable_interactive_mode_) {
      scan_holder_->addScan(*scan);
    }
  } else {
    delete range_scan;
    range_scan = nullptr;
  }

  return range_scan;
}

/*****************************************************************************/
LaserRangeFinder * DecentralizedMultiRobotSlamToolbox::getLaser(
  const slam_toolbox::msg::LocalizedLaserScan::ConstSharedPtr localized_scan)
/*****************************************************************************/
{
  const std::string & frame = localized_scan->scan.header.frame_id;
  if (lasers_.find(frame) == lasers_.end()) {
    try {
      lasers_[frame] = laser_assistant_->toLaserMetadata(
        localized_scan->scan, localized_scan->scanner_offset);
      dataset_->Add(lasers_[frame].getLaser(), true);
    } catch (tf2::TransformException & e) {
      RCLCPP_ERROR(
        get_logger(), "Failed to compute laser pose[%s], "
        "aborting initialization (%s)", frame.c_str(), e.what());
      return nullptr;
    }
  }

  return lasers_[frame].getLaser();
}

/*****************************************************************************/
void DecentralizedMultiRobotSlamToolbox::publishLocalizedScan(
  const sensor_msgs::msg::LaserScan::ConstSharedPtr & scan,
  const Pose2 & offset,
  const Pose2 & pose,
  const Matrix3 & cov,
  const rclcpp::Time & t)
/*****************************************************************************/
{
  slam_toolbox::msg::LocalizedLaserScan scan_msg;

  scan_msg.scan = *scan;

  tf2::Quaternion q_offset(0., 0., 0., 1.0);
  q_offset.setRPY(0., 0., offset.GetHeading());
  tf2::Transform scanner_offset(q_offset, tf2::Vector3(offset.GetX(), offset.GetY(), 0.0));
  tf2::toMsg(scanner_offset, scan_msg.scanner_offset.transform);
  scan_msg.scanner_offset.header.stamp = t;

  tf2::Quaternion q(0., 0., 0., 1.0);
  q.setRPY(0., 0., pose.GetHeading());
  tf2::Transform transform(q, tf2::Vector3(pose.GetX(), pose.GetY(), 0.0));
  tf2::toMsg(transform, scan_msg.pose.pose.pose);

  scan_msg.pose.pose.covariance[0] = cov(0, 0) * position_covariance_scale_;  // x
  scan_msg.pose.pose.covariance[1] = cov(0, 1) * position_covariance_scale_;  // xy
  scan_msg.pose.pose.covariance[6] = cov(1, 0) * position_covariance_scale_;  // xy
  scan_msg.pose.pose.covariance[7] = cov(1, 1) * position_covariance_scale_;  // y
  scan_msg.pose.pose.covariance[35] = cov(2, 2) * yaw_covariance_scale_;      // yaw
  scan_msg.pose.header.stamp = t;

  // Prefix frame names with unique robot namespace identifier
  scan_msg.scan.header.frame_id = (*(scan->header.frame_id.cbegin()) == '/') ?
    host_ns_ + scan->header.frame_id :
    host_ns_ + "/" + scan->header.frame_id;

  scan_msg.pose.header.frame_id = (*(map_frame_.cbegin()) == '/') ?
    host_ns_ + map_frame_ :
    host_ns_ + "/" + map_frame_;

  scan_msg.scanner_offset.child_frame_id = scan_msg.scan.header.frame_id;

  scan_msg.scanner_offset.header.frame_id = (*(base_frame_.cbegin()) == '/') ?
    host_ns_ + base_frame_ :
    host_ns_ + "/" + base_frame_;

  localized_scan_pub_->publish(scan_msg);
}

/*****************************************************************************/
bool DecentralizedMultiRobotSlamToolbox::deserializePoseGraphCallback(
  const std::shared_ptr<rmw_request_id_t> request_header,
  const std::shared_ptr<slam_toolbox::srv::DeserializePoseGraph::Request> req,
  std::shared_ptr<slam_toolbox::srv::DeserializePoseGraph::Response> resp)
/*****************************************************************************/
{
  if (req->match_type == procType::LOCALIZE_AT_POSE) {
    RCLCPP_WARN(
      get_logger(), "Requested a localization deserialization "
      "in non-localization mode.");
    return false;
  }

  return SlamToolbox::deserializePoseGraphCallback(request_header, req, resp);
}

}  // namespace slam_toolbox

#include "rclcpp_components/register_node_macro.hpp"

// Register the component with class_loader.
// This acts as a sort of entry point, allowing the component to be discoverable when its library
// is being loaded into a running process.
RCLCPP_COMPONENTS_REGISTER_NODE(slam_toolbox::DecentralizedMultiRobotSlamToolbox)