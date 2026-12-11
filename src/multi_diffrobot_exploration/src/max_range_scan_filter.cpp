#include <cmath>
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/laser_scan.hpp"

using std::placeholders::_1;

class MaxRangeScanFilter : public rclcpp::Node
{
public:
    MaxRangeScanFilter() : Node("max_range_scan_filter")
    {
        this->declare_parameter("input_topic", "scan");
        this->declare_parameter("output_topic", "scan_filtered");
        this->declare_parameter("clear_range_cap", 6.0);   // meters - conservative distance to trust as "free"
        this->declare_parameter("epsilon", 0.02);          // stay just under range_max/cap so it reads as a valid, non-obstacle hit

        input_topic_     = this->get_parameter("input_topic").as_string();
        output_topic_    = this->get_parameter("output_topic").as_string();
        clear_range_cap_ = this->get_parameter("clear_range_cap").as_double();
        epsilon_         = this->get_parameter("epsilon").as_double();

        auto qos = rclcpp::SensorDataQoS();
        subscriber_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
            input_topic_, qos, std::bind(&MaxRangeScanFilter::callbackScan, this, _1));
        publisher_ = this->create_publisher<sensor_msgs::msg::LaserScan>(output_topic_, qos);

        RCLCPP_INFO(this->get_logger(),
            "max_range_scan_filter: '%s' -> '%s', clamping inf/max-range beams to %.2fm",
            input_topic_.c_str(), output_topic_.c_str(), clear_range_cap_);
    }

private:
    void callbackScan(const sensor_msgs::msg::LaserScan::SharedPtr msg)
    {
        auto out = *msg;

        // don't clamp further than the sensor's own max range
        const float cap = std::min(static_cast<float>(clear_range_cap_), msg->range_max) - static_cast<float>(epsilon_);

        for (auto& r : out.ranges)
        {
            const bool no_return = std::isinf(r) || std::isnan(r) || r >= msg->range_max;
            if (no_return && cap > msg->range_min)
            {
                r = cap;
            }
        }

        publisher_->publish(out);
    }

    rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr subscriber_;
    rclcpp::Publisher<sensor_msgs::msg::LaserScan>::SharedPtr publisher_;

    std::string input_topic_;
    std::string output_topic_;
    double clear_range_cap_;
    double epsilon_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<MaxRangeScanFilter>());
    rclcpp::shutdown();
    return 0;
}