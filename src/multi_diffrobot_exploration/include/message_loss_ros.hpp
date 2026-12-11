#pragma once
// Reads the message-loss parameters into a message_loss::Filter and logs the
// drop counts periodically. Shared by frontier_auction, frontier_selection and
// frontier_detection so all nodes of a robot use the same settings.

#include "message_loss.hpp"
#include "builtin_interfaces/msg/time.hpp"
#include "rclcpp/rclcpp.hpp"

#include <stdexcept>
#include <string>

namespace message_loss
{

inline Filter makeFilter(rclcpp::Node & node, const std::string & my_id)
{
  node.declare_parameter("msg_drop_prob", 0.0);
  node.declare_parameter("msg_drop_seed", 0);
  node.declare_parameter("disconnect_robot", std::string(""));
  node.declare_parameter("disconnect_start_s", 0.0);
  node.declare_parameter("disconnect_duration_s", 0.0);
  Params p;
  p.drop_prob = node.get_parameter("msg_drop_prob").as_double();
  p.seed = static_cast<uint64_t>(node.get_parameter("msg_drop_seed").as_int());
  p.disconnect_robot = node.get_parameter("disconnect_robot").as_string();
  p.disconnect_start = node.get_parameter("disconnect_start_s").as_double();
  p.disconnect_duration = node.get_parameter("disconnect_duration_s").as_double();
  if (p.drop_prob < 0.0 || p.drop_prob > 1.0) {
    throw std::runtime_error("msg_drop_prob must be in [0, 1]");
  }
  Filter f;
  f.configure(my_id, p);
  if (f.enabled()) {
    RCLCPP_WARN(node.get_logger(),
      "MESSAGE LOSS ON: drop_prob %.3f, seed %lu, disconnect '%s' from %.1f s for %.1f s",
      p.drop_prob, static_cast<unsigned long>(p.seed), p.disconnect_robot.c_str(),
      p.disconnect_start, p.disconnect_duration);
  }
  return f;
}

// Logs the counters every period_s of sim time (only when loss is on).
inline rclcpp::TimerBase::SharedPtr makeReportTimer(rclcpp::Node & node, const Filter & f, double period_s = 30.0)
{
  if (!f.enabled()) { return nullptr; }
  const Filter * fp = &f;
  rclcpp::Node * np = &node;
  return rclcpp::create_timer(&node, node.get_clock(), rclcpp::Duration::from_seconds(period_s),
    [fp, np]() { RCLCPP_INFO(np->get_logger(), "msg_loss: %s", fp->summary().c_str()); });
}

inline uint64_t stampKey(const builtin_interfaces::msg::Time & t)
{
  const uint64_t k = static_cast<uint64_t>(t.sec) * 1000000000ULL + t.nanosec;
  return k == 0 ? 1 : k;   // 0 means "use a counter" in Filter::check
}

}  // namespace message_loss
