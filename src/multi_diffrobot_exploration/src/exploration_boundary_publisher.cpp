#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/point_stamped.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "visualization_msgs/msg/marker.hpp"

using namespace std::placeholders;

class ExplorationBoundaryPublisher : public rclcpp::Node
{
public:
    ExplorationBoundaryPublisher() : Node("exploration_boundary_publisher"), click_count_(0)
    {
        auto latched_qos = rclcpp::QoS(1).transient_local().reliable();

        boundary_pub_ = this->create_publisher<geometry_msgs::msg::PolygonStamped>(
            "/exploration_boundary", latched_qos);

        marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>(
            "/exploration_boundary_visual", latched_qos);

        // Check if boundary was provided via parameters
        this->declare_parameter("min_x", std::numeric_limits<double>::quiet_NaN());
        this->declare_parameter("min_y", std::numeric_limits<double>::quiet_NaN());
        this->declare_parameter("max_x", std::numeric_limits<double>::quiet_NaN());
        this->declare_parameter("max_y", std::numeric_limits<double>::quiet_NaN());
        this->declare_parameter("frame_id", "map");

        double min_x = this->get_parameter("min_x").as_double();
        double min_y = this->get_parameter("min_y").as_double();
        double max_x = this->get_parameter("max_x").as_double();
        double max_y = this->get_parameter("max_y").as_double();

        if (!std::isnan(min_x) && !std::isnan(min_y) &&
            !std::isnan(max_x) && !std::isnan(max_y))
        {
            min_x_ = std::min(min_x, max_x);
            max_x_ = std::max(min_x, max_x);
            min_y_ = std::min(min_y, max_y);
            max_y_ = std::max(min_y, max_y);
            frame_id_ = this->get_parameter("frame_id").as_string();

            RCLCPP_INFO(this->get_logger(),
                "\n\033[32m Boundary set from parameters: (%.2f, %.2f) -> (%.2f, %.2f) \033[0m",
                min_x_, min_y_, max_x_, max_y_);

            publishBoundary();
            publishMarker();
            click_count_ = 2;
        }
        else
        {
            RCLCPP_INFO(this->get_logger(),
                "\n\033[36m Exploration Boundary Publisher started.\n"
                " Use the 'Publish Point' tool in RViz to click two opposite corners.\n"
                " Tip: reduce Grid cell size in RViz for more clickable area.\n"
                " Or relaunch with: --ros-args -p min_x:=-5.0 -p min_y:=-5.0 -p max_x:=10.0 -p max_y:=10.0\033[0m");
        }

        clicked_point_sub_ = this->create_subscription<geometry_msgs::msg::PointStamped>(
            "/clicked_point", 10,
            std::bind(&ExplorationBoundaryPublisher::callbackClickedPoint, this, _1));
    }

private:
    void callbackClickedPoint(const geometry_msgs::msg::PointStamped::SharedPtr msg)
    {
        if (click_count_ == 0)
        {
            corner1_ = msg->point;
            frame_id_ = msg->header.frame_id;
            click_count_ = 1;

            RCLCPP_INFO(this->get_logger(),
                "\n\033[33m First corner set: (%.2f, %.2f). Click the opposite corner.\033[0m",
                corner1_.x, corner1_.y);
        }
        else if (click_count_ == 1)
        {
            geometry_msgs::msg::Point corner2 = msg->point;
            click_count_ = 2;

            min_x_ = std::min(corner1_.x, corner2.x);
            max_x_ = std::max(corner1_.x, corner2.x);
            min_y_ = std::min(corner1_.y, corner2.y);
            max_y_ = std::max(corner1_.y, corner2.y);

            RCLCPP_INFO(this->get_logger(),
                "\n\033[32m Boundary set: min(%.2f, %.2f) max(%.2f, %.2f) \033[0m",
                min_x_, min_y_, max_x_, max_y_);

            publishBoundary();
            publishMarker();
        }
        else
        {
            corner1_ = msg->point;
            frame_id_ = msg->header.frame_id;
            click_count_ = 1;

            RCLCPP_INFO(this->get_logger(),
                "\n\033[33m Resetting boundary. New first corner: (%.2f, %.2f). "
                "Click the opposite corner.\033[0m",
                corner1_.x, corner1_.y);
        }
    }

    void publishBoundary()
    {
        auto msg = geometry_msgs::msg::PolygonStamped();
        msg.header.frame_id = frame_id_;
        msg.header.stamp = this->now();

        geometry_msgs::msg::Point32 min_pt, max_pt;
        min_pt.x = static_cast<float>(min_x_);
        min_pt.y = static_cast<float>(min_y_);
        min_pt.z = 0.0f;
        max_pt.x = static_cast<float>(max_x_);
        max_pt.y = static_cast<float>(max_y_);
        max_pt.z = 0.0f;

        msg.polygon.points.push_back(min_pt);
        msg.polygon.points.push_back(max_pt);

        boundary_pub_->publish(msg);
    }

    void publishMarker()
    {
        auto marker = visualization_msgs::msg::Marker();
        marker.header.frame_id = frame_id_;
        marker.header.stamp = this->now();
        marker.ns = "exploration_boundary";
        marker.id = 0;
        marker.type = visualization_msgs::msg::Marker::LINE_STRIP;
        marker.action = visualization_msgs::msg::Marker::ADD;
        marker.pose.orientation.w = 1.0;

        marker.scale.x = 0.05;
        marker.color.r = 0.0f;
        marker.color.g = 1.0f;
        marker.color.b = 1.0f;
        marker.color.a = 0.9f;

        geometry_msgs::msg::Point p;
        p.z = 0.05;

        p.x = min_x_; p.y = min_y_; marker.points.push_back(p);
        p.x = max_x_; p.y = min_y_; marker.points.push_back(p);
        p.x = max_x_; p.y = max_y_; marker.points.push_back(p);
        p.x = min_x_; p.y = max_y_; marker.points.push_back(p);
        p.x = min_x_; p.y = min_y_; marker.points.push_back(p);

        marker_pub_->publish(marker);
    }

    rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr clicked_point_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PolygonStamped>::SharedPtr boundary_pub_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_pub_;

    geometry_msgs::msg::Point corner1_;
    std::string frame_id_;
    int click_count_;
    double min_x_ = 0.0, max_x_ = 0.0, min_y_ = 0.0, max_y_ = 0.0;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<ExplorationBoundaryPublisher>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}