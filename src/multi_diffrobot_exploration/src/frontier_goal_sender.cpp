#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "nav2_msgs/action/follow_path.hpp"
#include "nav2_msgs/action/compute_path_to_pose.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/pose_array.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "std_msgs/msg/color_rgba.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"
#include "diffrobot_interfaces/msg/active_frontier.hpp"
#include "blacklist_strikes.hpp"
#include <cmath>
#include <algorithm>

using namespace std::placeholders;
using namespace std::chrono_literals;

class FrontierGoalSenderNode : public rclcpp::Node
{
public:
    using NavigateToPoseAction = nav2_msgs::action::NavigateToPose;
    using GoalHandle = rclcpp_action::ClientGoalHandle<NavigateToPoseAction>;

    FrontierGoalSenderNode() : Node("frontier_goal_sender"), end_of_exploration_(false)
    {
        active_frontier_ = nullptr;
        this->declare_parameter("map_resolution", 0.05);
        this->declare_parameter("multi_robot_aware", false);
        this->declare_parameter("blacklist_timeout_sec", 15.0);
        this->declare_parameter("return_to_init", false);
        map_resolution_ = this->get_parameter("map_resolution").as_double();
        multi_robot_aware_ = this->get_parameter("multi_robot_aware").as_bool();
        blacklist_timeout_ = this->get_parameter("blacklist_timeout_sec").as_double();
        return_to_init_ = this->get_parameter("return_to_init").as_bool();

        this->declare_parameter("active_frontier_broadcast_period", 1.0);
        double active_frontier_broadcast_period = this->get_parameter("active_frontier_broadcast_period").as_double();

        // Return-home retries: once exploration ends nothing else will resend
        // the home goal, so this node has to retry it itself.
        this->declare_parameter("max_return_attempts", 5);
        this->declare_parameter("return_retry_delay_sec", 2.0);
        // TF aborts on frontier goals: retry this many times before treating
        // the failure as persistent and blacklisting the frontier.
        this->declare_parameter("max_consecutive_tf_failures", 3);
        this->declare_parameter("home_tolerance", 0.5);   // m; a "reached" home goal farther than this is retried
        max_return_attempts_ = static_cast<int>(this->get_parameter("max_return_attempts").as_int());
        return_retry_delay_ = this->get_parameter("return_retry_delay_sec").as_double();
        max_consecutive_tf_failures_ = static_cast<int>(this->get_parameter("max_consecutive_tf_failures").as_int());
        home_tolerance_ = this->get_parameter("home_tolerance").as_double();

        // Permanent blacklist after repeated failures at the same place.
        // 0 = off (timeout-only blacklist, the simulation default).
        this->declare_parameter("max_blacklist_strikes", 0);
        this->declare_parameter("blacklist_strike_radius", 0.5);   // m
        blacklist_strikes::Params strike_params;
        strike_params.max_strikes = static_cast<int>(this->get_parameter("max_blacklist_strikes").as_int());
        strike_params.radius = this->get_parameter("blacklist_strike_radius").as_double();
        strikes_.configure(strike_params);
        if (strikes_.enabled()) {
            RCLCPP_INFO(this->get_logger(), "Permanent blacklist after %d failed goals within %.2f m",
                        strike_params.max_strikes, strike_params.radius);
        }

        action_client_ = rclcpp_action::create_client<NavigateToPoseAction>(
            this, "navigate_to_pose");
        best_frontier_subscriber_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "best_frontier", 10,
            std::bind(&FrontierGoalSenderNode::callbackSelectedFrontier, this, _1));
        // Claims go on the shared topic only when coordinating. Uncoordinated
        // (multi_robot_aware false): the claim stays on this robot's own
        // namespace, so its selection still sees its own target (hysteresis)
        // and no other robot hears it.
        const std::string claim_topic = multi_robot_aware_ ? "/active_frontier" : "active_frontier";
        active_frontier_publisher_ = this->create_publisher<diffrobot_interfaces::msg::ActiveFrontier>(claim_topic, 10);
        active_frontier_timer_ = this->create_wall_timer(std::chrono::duration<double>(active_frontier_broadcast_period), std::bind(&FrontierGoalSenderNode::publishActiveFrontierTick, this));
        active_frontier_visuals_publisher_ = this->create_publisher<visualization_msgs::msg::Marker>(
            "active_frontier_visual", 10);
        frontier_blacklist_publisher_ = this->create_publisher<geometry_msgs::msg::PolygonStamped>("frontier_blacklist", 10);
        frontier_blacklist_visuals_publisher_ = this->create_publisher<visualization_msgs::msg::Marker>("frontier_blacklist_visuals", 10);
        blacklist_cleanup_timer_ = this->create_wall_timer(5s, std::bind(&FrontierGoalSenderNode::cleanupBlacklist, this));

        if (return_to_init_)
        {
            tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
            tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

            tf_timer_ = this->create_wall_timer(
                500ms,
                [this]() {
                    try {
                        robot_initial_pose_ =
                            tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero);

                        RCLCPP_INFO(this->get_logger(), "Got initial pose");
                        tf_timer_->cancel();
                    }
                    catch (const tf2::TransformException&) {
                        RCLCPP_WARN(this->get_logger(), "Waiting for map->base_footprint TF...");
                    }
                });
        }

        RCLCPP_INFO(this->get_logger(), "\nFrontier Goal Sender has been started.");
    }

    ~FrontierGoalSenderNode()
    {
        RCLCPP_INFO(this->get_logger(), "\nStopping Exploration");
        action_client_->async_cancel_all_goals();
    }

    // Returns true if a goal was actually sent.
    // bypass_checks skips the duplicate and blacklist filters; the return-home
    // goal needs that, since a retry is by definition the same goal again.
    bool send_goal(const geometry_msgs::msg::PoseStamped::SharedPtr new_frontier, bool bypass_checks = false)
    {
        // Wait for action server
        if (!action_client_->wait_for_action_server(1s))
        {
            RCLCPP_WARN(this->get_logger(), "\nNav2 action server not up yet");
            return false;
        }
        // Ignore if it's the same goal
        if (!bypass_checks && active_frontier_ && isSameGoal(active_frontier_, new_frontier))
        {
            RCLCPP_INFO(this->get_logger(), "\nIgnoring duplicate/same frontier goal");
            return false;
        }
        if (!bypass_checks && isBlackListed(new_frontier))
        {
            RCLCPP_WARN(this->get_logger(), "\nNew frontier is blacklisted — not sending goal");
            return false;
        }
        // Create Goal message
        auto goal_msg = NavigateToPoseAction::Goal();
        goal_msg.pose.header.frame_id = new_frontier->header.frame_id;
        goal_msg.pose.header.stamp = this->now();
        goal_msg.pose.pose.position.x = new_frontier->pose.position.x;
        goal_msg.pose.pose.position.y = new_frontier->pose.position.y;

        // Use the goal's own orientation (frontiers carry identity, the home
        // goal carries the initial heading); guard against a zero quaternion.
        const auto &q = new_frontier->pose.orientation;
        if (q.x == 0.0 && q.y == 0.0 && q.z == 0.0 && q.w == 0.0)
            goal_msg.pose.pose.orientation.w = 1.0;
        else
            goal_msg.pose.pose.orientation = q;

        active_frontier_ = new_frontier;
        const uint64_t epoch = ++goal_epoch_;

        // Add callbacks
        auto options = rclcpp_action::Client<NavigateToPoseAction>::SendGoalOptions();
        options.result_callback = [this, new_frontier, epoch](const GoalHandle::WrappedResult& result) {
            if (epoch != goal_epoch_) { return; }
            this->reachedGoal(result, *new_frontier);
        };
        options.goal_response_callback = [this, new_frontier, epoch](const GoalHandle::SharedPtr& goal_handle) {
            if (epoch != goal_epoch_) { return; }
            this->goalStatusCheck(goal_handle, new_frontier);
        };

        action_client_->async_send_goal(goal_msg, options);
        render_goal();
        return true;
    }
    void cancelGoals()
    {
        RCLCPP_INFO(this->get_logger(), "\nStopping Exploration");
        returning_home_ = false;   // a shutdown cancel must not trigger a retry
        if (!action_client_ || !rclcpp::ok()) return;   // ROS already shut down (Ctrl+C): nothing left to cancel
        auto future = action_client_->async_cancel_all_goals();
        rclcpp::spin_until_future_complete(this->get_node_base_interface(),
                                           future, std::chrono::seconds(2));
    }

private:
    void callbackSelectedFrontier(const geometry_msgs::msg::PoseStamped::SharedPtr selected_frontier_msg)
    {
        if (return_to_init_ &&
            robot_initial_pose_.header.frame_id.empty())
        {
            RCLCPP_WARN(this->get_logger(), "Initial TF not ready yet");
            return;
        }
        if(end_of_exploration_) { return; }

        // Empty frame id = auction says exploration is over
        if(selected_frontier_msg->header.frame_id.empty())
        {
            if (return_to_init_)
                RCLCPP_INFO(this->get_logger(), "\033[32m Congratulations! Done with exploration, returning to initial position :) \033[0m");
            else
                RCLCPP_INFO(this->get_logger(), "\033[32m Congratulations! Done with exploration. \033[0m");

            // Release the claim before end_of_exploration_ blocks publishing
            publishActiveFrontier("", geometry_msgs::msg::Point());
            clear_goal_marker();
            active_frontier_ = nullptr;
            end_of_exploration_ = true;
            active_frontier_timer_->cancel();

            if (return_to_init_)
            {
                returning_home_ = true;
                return_home_attempts_ = 0;
                sendReturnHome();
            }
            return;
        }
        blacklist_frame_id_ = selected_frontier_msg->header.frame_id;
        latest_selected_frontier_ = selected_frontier_msg;
        send_goal(latest_selected_frontier_);
    }

    //---------------------
    // RETURN-HOME PHASE
    //---------------------
    void sendReturnHome()
    {
        if (!returning_home_) { return; }
        return_home_attempts_++;

        auto home = std::make_shared<geometry_msgs::msg::PoseStamped>();
        home->header.frame_id = robot_initial_pose_.header.frame_id;   // "map"
        home->header.stamp = this->now();
        home->pose.position.x = robot_initial_pose_.transform.translation.x;
        home->pose.position.y = robot_initial_pose_.transform.translation.y;
        home->pose.position.z = 0.0;
        home->pose.orientation = robot_initial_pose_.transform.rotation;   // full quaternion, not just w

        RCLCPP_INFO(this->get_logger(), "Sending return-home goal (attempt %d/%d)",
                    return_home_attempts_, max_return_attempts_);

        if (!send_goal(home, /*bypass_checks=*/true))
        {
            scheduleReturnRetry();
        }
    }

    void scheduleReturnRetry()
    {
        if (!returning_home_) { return; }
        if (return_home_attempts_ >= max_return_attempts_)
        {
            RCLCPP_ERROR(this->get_logger(),
                "\033[31m Giving up on returning home after %d attempts — check the errors above \033[0m",
                return_home_attempts_);
            returning_home_ = false;
            return;
        }
        RCLCPP_WARN(this->get_logger(), "Retrying return-home in %.1f s", return_retry_delay_);
        if (return_retry_timer_) { return_retry_timer_->cancel(); }
        return_retry_timer_ = this->create_wall_timer(
            std::chrono::duration<double>(return_retry_delay_),
            [this]() {
                return_retry_timer_->cancel();   // one-shot
                sendReturnHome();
            });
    }

    void handleReturnHomeResult(const GoalHandle::WrappedResult& result)
    {
        clear_goal_marker();
        active_frontier_ = nullptr;

        switch (result.code)
        {
            case rclcpp_action::ResultCode::SUCCEEDED:
            {
                // Nav2 can report SUCCEEDED for a goal that preempted a nearly finished one:
                // the old path completes before the new one is planned (replanning runs at 1 Hz).
                // Only trust it if the robot is really home.
                double dist = -1.0;
                try {
                    const auto now_tf = tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero);
                    dist = std::hypot(now_tf.transform.translation.x - robot_initial_pose_.transform.translation.x,
                                      now_tf.transform.translation.y - robot_initial_pose_.transform.translation.y);
                } catch (const tf2::TransformException& e) {
                    RCLCPP_WARN(this->get_logger(), "Cannot check the home position: %s", e.what());
                }
                if (dist > home_tolerance_)
                {
                    RCLCPP_WARN(this->get_logger(),
                        "Return-home goal reported as reached, but the robot is %.2f m from home — sending it again",
                        dist);
                    scheduleReturnRetry();
                    return;
                }
                RCLCPP_INFO(this->get_logger(), "\033[32m Back at initial position. \033[0m");
                returning_home_ = false;
                return;
            }
            case rclcpp_action::ResultCode::CANCELED:
                RCLCPP_WARN(this->get_logger(), "Return-home goal was canceled — not retrying");
                returning_home_ = false;
                return;
            default:
            {
                const uint16_t code = result.result ? result.result->error_code : 0;
                const std::string msg = result.result ? result.result->error_msg : "";
                RCLCPP_WARN(this->get_logger(), "Return-home goal failed (error_code=%u%s): %s",
                            static_cast<unsigned>(code), isTfError(code) ? ", TF error" : "", msg.c_str());
                scheduleReturnRetry();
                return;
            }
        }
    }

    static bool isTfError(uint16_t code)
    {
        return code == nav2_msgs::action::FollowPath::Result::TF_ERROR ||
               code == nav2_msgs::action::ComputePathToPose::Result::TF_ERROR ||
               code == nav2_msgs::action::NavigateToPose::Result::TF_ERROR;
    }

    void goalStatusCheck(const GoalHandle::SharedPtr &goal_handle,
                         const geometry_msgs::msg::PoseStamped::SharedPtr &frontier)
    {
        if (!goal_handle) {
            RCLCPP_WARN(this->get_logger(), "\nGoal was rejected by Nav2 server");
            active_frontier_ = nullptr;
            clear_goal_marker();
            publishActiveFrontier("", geometry_msgs::msg::Point());
            // During exploration the next best_frontier triggers a new goal.
            // During return-home nothing will, so retry here.
            if (returning_home_) { scheduleReturnRetry(); }
        } else {
            RCLCPP_INFO(this->get_logger(), "\nGoal accepted by Nav2 server");
            active_goal_id_ =  goal_handle->get_goal_id();
            publishActiveFrontier(frontier->header.frame_id, frontier->pose.position);
        }
    }
    void publishActiveFrontier(const std::string& frame_id, const geometry_msgs::msg::Point& centroid)
    {
        if (end_of_exploration_)
        {
            return;
        }
        auto active_frontier_msg = diffrobot_interfaces::msg::ActiveFrontier();
        active_frontier_msg.header.frame_id = frame_id;
        active_frontier_msg.header.stamp = this->now();
        active_frontier_msg.robot_id = this->get_namespace();
        if (!active_frontier_msg.robot_id.empty() && active_frontier_msg.robot_id[0] == '/')
        { active_frontier_msg.robot_id = active_frontier_msg.robot_id.substr(1); }
        active_frontier_msg.frontier_centroid = centroid;

        active_frontier_publisher_->publish(active_frontier_msg);
    }

    void publishActiveFrontierTick()
    {
        if(end_of_exploration_ && !(active_frontier_timer_->is_canceled()))
        {
            publishActiveFrontier("", geometry_msgs::msg::Point());
            active_frontier_ = nullptr;
            active_frontier_timer_->cancel();
            return;
        }

        if (active_frontier_)
            publishActiveFrontier(active_frontier_->header.frame_id, active_frontier_->pose.position);
        else
            publishActiveFrontier("", geometry_msgs::msg::Point());
    }

    void reachedGoal(const GoalHandle::WrappedResult& result,
                     const geometry_msgs::msg::PoseStamped& frontier_goal)
    {
        // discard stale callbacks from previously preempted goals
        if (result.goal_id != active_goal_id_) {
            return;
        }

        if (returning_home_)
        {
            handleReturnHomeResult(result);
            return;
        }

        switch(result.code) {
            case rclcpp_action::ResultCode::SUCCEEDED:
                RCLCPP_INFO(this->get_logger(), "\nGoal was reached");
                consecutive_tf_failures_ = 0;
                active_frontier_ = nullptr;
                clear_goal_marker();
                publishActiveFrontier("", geometry_msgs::msg::Point());
                break;
            case rclcpp_action::ResultCode::ABORTED:
            {
                active_frontier_ = nullptr;
                clear_goal_marker();
                publishActiveFrontier("", geometry_msgs::msg::Point());

                if (!result.result || result.result->error_code == 0) {
                    RCLCPP_WARN(this->get_logger(), "Goal aborted with error_code=0 — likely a preemption, not blacklisting");
                    break;
                }

                const uint16_t code = result.result->error_code;
                const std::string &msg = result.result->error_msg;

                if (isTfError(code)) {
                    consecutive_tf_failures_++;
                    RCLCPP_WARN(this->get_logger(), "Goal aborted: TF error (error_code=%u, %d in a row): %s",
                                static_cast<unsigned>(code), consecutive_tf_failures_, msg.c_str());
                    if (consecutive_tf_failures_ < max_consecutive_tf_failures_) { break; }   // let the auction retry it
                    RCLCPP_ERROR(this->get_logger(),
                        "TF errors persist — not transient, check the TF tree. Blacklisting frontier to stop the retry loop.");
                    consecutive_tf_failures_ = 0;
                } else {
                    consecutive_tf_failures_ = 0;
                    RCLCPP_WARN(this->get_logger(), "Goal aborted (error_code=%u): %s",
                                static_cast<unsigned>(code), msg.c_str());
                }

                // Always blacklist: this is the robot's own memory of failed
                // goals (per-robot topic), needed with and without coordination.
                geometry_msgs::msg::Point32 p;
                p.x = frontier_goal.pose.position.x;
                p.y = frontier_goal.pose.position.y;
                const bool permanent = strikes_.add(p.x, p.y);
                if (permanent) {
                    RCLCPP_WARN(this->get_logger(),
                        "Frontier (%.2f, %.2f) failed %d times: blacklisted permanently",
                        p.x, p.y, strikes_.strikes(p.x, p.y));
                }
                blacklist_entries_.push_back({p, this->now(), permanent});
                publishBlacklist();
                renderBlacklist();
                
                break;
            }
            case rclcpp_action::ResultCode::CANCELED:
                RCLCPP_WARN(this->get_logger(), "Goal was canceled");
                active_frontier_ = nullptr;
                clear_goal_marker();
                publishActiveFrontier("", geometry_msgs::msg::Point());
                return;
            default:
                RCLCPP_WARN(this->get_logger(), "\nUnknown result code from move base nav2");
                break;
        }
    }
    void publishBlacklist()
    {
        auto blacklist_msg = geometry_msgs::msg::PolygonStamped();
        blacklist_msg.header.frame_id = blacklist_frame_id_;
        blacklist_msg.header.stamp = this->now();
        for (const auto& entry : blacklist_entries_) {
            blacklist_msg.polygon.points.push_back(entry.point);
        }
        frontier_blacklist_publisher_->publish(blacklist_msg);
    }

    bool isBlackListed(const geometry_msgs::msg::PoseStamped::SharedPtr frontier)
    {
        constexpr static size_t tolerance = 5;
        for (auto& entry : blacklist_entries_) {
            double x_diff = fabs(frontier->pose.position.x - entry.point.x);
            double y_diff = fabs(frontier->pose.position.y - entry.point.y);
            if (x_diff < tolerance * map_resolution_ && y_diff < tolerance * map_resolution_)
                return true;
        }
        return false;
    }

    void render_goal()
    {
        const auto blue = std_msgs::msg::ColorRGBA().set__b(1.0).set__a(0.5);

        auto displayed_markers_msg = visualization_msgs::msg::Marker();
        displayed_markers_msg.id = 0;
        displayed_markers_msg.ns = "active_frontier";
        displayed_markers_msg.header.frame_id = active_frontier_->header.frame_id;
        displayed_markers_msg.header.stamp = active_frontier_->header.stamp;
        displayed_markers_msg.type = visualization_msgs::msg::Marker::SPHERE;
        displayed_markers_msg.action = visualization_msgs::msg::Marker::ADD;
        displayed_markers_msg.color = blue;
        displayed_markers_msg.scale.x = map_resolution_*7;
        displayed_markers_msg.scale.y = map_resolution_*7;
        displayed_markers_msg.scale.z = map_resolution_*7;
        displayed_markers_msg.pose.orientation.w = 1.0;
        displayed_markers_msg.pose.orientation.x = 0.0;
        displayed_markers_msg.pose.orientation.y = 0.0;
        displayed_markers_msg.pose.orientation.z = 0.0;

        displayed_markers_msg.pose.position.x = active_frontier_->pose.position.x;
        displayed_markers_msg.pose.position.y = active_frontier_->pose.position.y;
        displayed_markers_msg.pose.position.z = 0;

        active_frontier_visuals_publisher_->publish(displayed_markers_msg);
    }
    void clear_goal_marker()
    {
        auto displayed_markers_msg = visualization_msgs::msg::Marker();
        displayed_markers_msg.id = 0;
        displayed_markers_msg.ns = "active_frontier";
        displayed_markers_msg.header.frame_id = "map";
        displayed_markers_msg.header.stamp = this->now();
        displayed_markers_msg.action = visualization_msgs::msg::Marker::DELETE;

        active_frontier_visuals_publisher_->publish(displayed_markers_msg);
    }
    void renderBlacklist()
    {
        const auto red = std_msgs::msg::ColorRGBA().set__r(1.0).set__a(0.9);

        auto displayed_markers_msg = visualization_msgs::msg::Marker();
        displayed_markers_msg.id = 0;
        displayed_markers_msg.ns = "frontier_blacklist";
        displayed_markers_msg.header.frame_id = blacklist_frame_id_;
        displayed_markers_msg.header.stamp = this->now();
        displayed_markers_msg.type = visualization_msgs::msg::Marker::SPHERE_LIST;
        displayed_markers_msg.action = visualization_msgs::msg::Marker::ADD;
        displayed_markers_msg.color = red;
        displayed_markers_msg.scale.x = map_resolution_*7;
        displayed_markers_msg.scale.y = map_resolution_*7;
        displayed_markers_msg.scale.z = map_resolution_*7;
        displayed_markers_msg.pose.orientation.w = 1.0;
        displayed_markers_msg.pose.orientation.x = 0.0;
        displayed_markers_msg.pose.orientation.y = 0.0;
        displayed_markers_msg.pose.orientation.z = 0.0;

        for(const auto& entry: blacklist_entries_)
        {
            geometry_msgs::msg::Point p;
            p.x = entry.point.x;
            p.y = entry.point.y;
            p.z = 0.0;
            displayed_markers_msg.points.push_back(p);
        }

        frontier_blacklist_visuals_publisher_->publish(displayed_markers_msg);
    }

    void cleanupBlacklist()
    {
        auto now = this->now();
        auto it = std::remove_if(blacklist_entries_.begin(), blacklist_entries_.end(),
            [now, this](const BlacklistEntry& entry) {
                return !entry.permanent && (now - entry.added_time).seconds() > blacklist_timeout_;
            });
        if (it != blacklist_entries_.end())
        {
            RCLCPP_INFO(this->get_logger(), "\nCLEARING GLOBAL BLACKLIST");
            blacklist_entries_.erase(it, blacklist_entries_.end());
        }
        publishBlacklist();
        renderBlacklist();
    }

    bool isSameGoal(const geometry_msgs::msg::PoseStamped::SharedPtr& a,
                    const geometry_msgs::msg::PoseStamped::SharedPtr& b)
    {
        if (!a || !b) return false;

        const double dx = a->pose.position.x - b->pose.position.x;
        const double dy = a->pose.position.y - b->pose.position.y;

        const double dist = std::sqrt(dx*dx + dy*dy);

        return dist < 0.1;
    }

    rclcpp_action::Client<NavigateToPoseAction>::SharedPtr action_client_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr best_frontier_subscriber_;
    geometry_msgs::msg::PoseStamped::SharedPtr latest_selected_frontier_;
    geometry_msgs::msg::PoseStamped::SharedPtr active_frontier_;
    rclcpp::Publisher<diffrobot_interfaces::msg::ActiveFrontier>::SharedPtr active_frontier_publisher_;
    rclcpp::TimerBase::SharedPtr active_frontier_timer_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr active_frontier_visuals_publisher_;
    rclcpp_action::GoalUUID active_goal_id_;
    rclcpp::Publisher<geometry_msgs::msg::PolygonStamped>::SharedPtr frontier_blacklist_publisher_;
    rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr frontier_blacklist_visuals_publisher_;
    struct BlacklistEntry {
        geometry_msgs::msg::Point32 point;
        rclcpp::Time added_time;
        bool permanent = false;   // never removed by cleanupBlacklist()
    };
    blacklist_strikes::Counter strikes_;
    std::vector<BlacklistEntry> blacklist_entries_;
    rclcpp::TimerBase::SharedPtr blacklist_cleanup_timer_;
    double blacklist_timeout_;

    double map_resolution_;
    bool multi_robot_aware_;
    std::string blacklist_frame_id_;

    // saving initial pose of robot
    tf2_ros::Buffer::SharedPtr tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    bool return_to_init_;
    geometry_msgs::msg::TransformStamped robot_initial_pose_;
    rclcpp::TimerBase::SharedPtr tf_timer_;

    bool end_of_exploration_;
    uint64_t goal_epoch_ = 0;

    // return-home phase
    bool returning_home_ = false;
    int return_home_attempts_ = 0;
    int max_return_attempts_;
    double home_tolerance_;
    double return_retry_delay_;
    rclcpp::TimerBase::SharedPtr return_retry_timer_;

    // TF failures on frontier goals
    int consecutive_tf_failures_ = 0;
    int max_consecutive_tf_failures_;
};


int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<FrontierGoalSenderNode>();
    rclcpp::spin(node);
    node->cancelGoals();
    rclcpp::shutdown();
    return 0;
}