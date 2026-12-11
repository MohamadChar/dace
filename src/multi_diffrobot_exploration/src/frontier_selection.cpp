#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/pose_array.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"
#include "diffrobot_interfaces/msg/frontier_data.hpp"
#include "diffrobot_interfaces/msg/auction_data.hpp"
#include "diffrobot_interfaces/msg/active_frontier.hpp"
#include "diffrobot_interfaces/msg/frontier_costs.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "nav2_msgs/action/compute_path_to_pose.hpp"
#include "nav_msgs/msg/path.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "map_msgs/msg/occupancy_grid_update.hpp"
#include "claim_coordination.hpp"
#include "message_loss_ros.hpp"
#include <cmath>
#include <numeric>
#include <queue>
#include <limits>
 
using namespace std::chrono_literals;
using namespace std::placeholders;
 
class FrontierSelectionNode : public rclcpp::Node
{
public:
    using ComputePathToPose = nav2_msgs::action::ComputePathToPose;
    using GoalHandleComputePath = rclcpp_action::ClientGoalHandle<ComputePathToPose>;
 
    FrontierSelectionNode() : Node("frontier_selection"), action_server_failure_count_(0)
    {
        this->declare_parameter("map_resolution", 0.05);
        map_resolution_ = this->get_parameter("map_resolution").as_double();
 
        this->declare_parameter("info_gain_weight", 1.0);
        info_gain_weight_ = this->get_parameter("info_gain_weight").as_double();
 
        this->declare_parameter("distance_weight", 2.5);
        distance_weight_ = this->get_parameter("distance_weight").as_double();
 
        this->declare_parameter("compute_path_range", 15.0);
        compute_path_range_ = this->get_parameter("compute_path_range").as_double();
 
        this->declare_parameter("correction_factor", 1.2);
        correction_factor_ = this->get_parameter("correction_factor").as_double();
 
        this->declare_parameter("same_centroid_checking_tolerance", 30.0);
        same_centroid_checking_tolerance_ = this->get_parameter("same_centroid_checking_tolerance").as_double();
 
        this->declare_parameter("hysteresis_factor", 1.2);
        hysteresis_factor_ = this->get_parameter("hysteresis_factor").as_double();

        // Claim coordination: frontiers near another robot's claim cost extra
        // metres of travel, so this robot prefers other rooms. See claim_coordination.hpp.
        this->declare_parameter("global_costmap_topic", "global_costmap/costmap");
        this->declare_parameter("claim_penalty_m", 4.0);
        this->declare_parameter("claim_timeout", 3.0);
        this->declare_parameter("claim_priority_epsilon", 0.5);
        this->declare_parameter("claim_region_refresh_sec", 2.0);
        this->declare_parameter("claim_inner_radius", 2.0);
        this->declare_parameter("claim_outer_radius", 5.0);
        this->declare_parameter("claim_passable_cost", 85);
        this->declare_parameter("claim_stop_at_doorways", true);
        this->declare_parameter("claim_doorway_max_width", 0.7);
        this->declare_parameter("claim_doorway_min_depth", 0.5);
        this->declare_parameter("claim_linger_sec", 3.0);
        this->declare_parameter("claim_conflict_min_overlap", 1.0);
        this->declare_parameter("claim_unknown_cost", 0.0);
        claim_penalty_m_ = this->get_parameter("claim_penalty_m").as_double();

        claim_coord::RegionParams region_params;
        region_params.inner_radius      = this->get_parameter("claim_inner_radius").as_double();
        region_params.outer_radius      = this->get_parameter("claim_outer_radius").as_double();
        region_params.passable_cost     = static_cast<int>(this->get_parameter("claim_passable_cost").as_int());
        region_params.stop_at_doorways  = this->get_parameter("claim_stop_at_doorways").as_bool();
        region_params.doorway_max_width = this->get_parameter("claim_doorway_max_width").as_double();
        region_params.doorway_min_depth = this->get_parameter("claim_doorway_min_depth").as_double();
        region_params.conflict_min_overlap = this->get_parameter("claim_conflict_min_overlap").as_double();
        region_params.unknown_cost      = this->get_parameter("claim_unknown_cost").as_double();
        claim_field_.configure(region_params, this->get_parameter("claim_region_refresh_sec").as_double());

        std::string my_id = this->get_namespace();
        if (!my_id.empty() && my_id[0] == '/') { my_id = my_id.substr(1); }
        claims_.configure(my_id,
                          this->get_parameter("claim_timeout").as_double(),
                          this->get_parameter("claim_priority_epsilon").as_double());
        claims_.setLinger(this->get_parameter("claim_linger_sec").as_double());

        // Burgard baseline: publish plain path costs for frontier_auction and
        // leave out everything that belongs to our coordination (claim penalty,
        // hysteresis). See burgard_assignment.hpp.
        this->declare_parameter("coordination_method", std::string("claims"));
        const std::string method = this->get_parameter("coordination_method").as_string();
        if (method != "claims" && method != "burgard" && method != "burgard_ig") { throw std::runtime_error("coordination_method must be 'claims', 'burgard' or 'burgard_ig'"); }
        burgard_ = (method == "burgard" || method == "burgard_ig");
        burgard_ig_ = (method == "burgard_ig");   // hybrid: also send our score per frontier
        if (burgard_) {
            frontier_costs_publisher_ = this->create_publisher<diffrobot_interfaces::msg::FrontierCosts>("frontier_costs", 10);
            RCLCPP_WARN(this->get_logger(), "coordination_method: %s (no claim penalty, no hysteresis%s)",
                        method.c_str(), burgard_ig_ ? "; scores = our utility for the assignment" : "");
        }
        msg_loss_ = message_loss::makeFilter(*this, my_id);
        msg_loss_timer_ = message_loss::makeReportTimer(*this, msg_loss_);

        const std::string costmap_topic = this->get_parameter("global_costmap_topic").as_string();
        costmap_subscriber_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
            costmap_topic, rclcpp::QoS(1).transient_local().reliable(),
            [this](const nav_msgs::msg::OccupancyGrid::SharedPtr msg) { costmap_.setFull(*msg); });
        costmap_update_subscriber_ = this->create_subscription<map_msgs::msg::OccupancyGridUpdate>(
            costmap_topic + "_updates", rclcpp::QoS(20).reliable(),
            [this](const map_msgs::msg::OccupancyGridUpdate::SharedPtr msg) { costmap_.applyUpdate(*msg); });
 
        frontier_data_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::FrontierData>(
                                                                        "centroids", 10,
                                                                        std::bind(&FrontierSelectionNode::callbackCentroids, this, _1));
        auction_data_publisher_ = this->create_publisher<diffrobot_interfaces::msg::AuctionData>("auction_data", 10);
        // Coordinating: all robots' claims (shared topic). Uncoordinated: only
        // this robot's own claim (namespaced topic, see frontier_goal_sender),
        // which keeps the hysteresis bonus and applies no claim penalty.
        this->declare_parameter("multi_robot_aware", false);
        const bool multi_robot_aware = this->get_parameter("multi_robot_aware").as_bool();
        const std::string claim_topic = multi_robot_aware ? "/active_frontier" : "active_frontier";
        active_frontier_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::ActiveFrontier>(
                                                                        claim_topic, 10,
                                                                        std::bind(&FrontierSelectionNode::callbackActiveFrontier, this, _1));
        compute_path_client_ = rclcpp_action::create_client<ComputePathToPose>(this, "compute_path_to_pose");
 
        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
 
        RCLCPP_INFO(this->get_logger(), "Frontier Selection Node has been started.");
    }
 
private:
    struct CentroidPathResult {
        geometry_msgs::msg::Pose centroid;
        double path_length;
        double info_gain;   // unknown cells reachable from the centroid (from frontier_detection)
    };
    std::vector<CentroidPathResult> path_results_;
    struct PendingCentroid {
        geometry_msgs::msg::Pose centroid;
        double info_gain;
    };
    std::queue<PendingCentroid> path_queue_;
 
    void callbackCentroids(const diffrobot_interfaces::msg::FrontierData::SharedPtr frontier_data_msg)
    {
        geometry_msgs::msg::PoseArray centroids_msg = frontier_data_msg->centroids;
        const std::vector<double> &info_gains_msg = frontier_data_msg->info_gains;
        if (info_gains_msg.size() != centroids_msg.poses.size())
        {
            RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
                "info_gains has %zu entries for %zu centroids — is frontier_detection rebuilt? Skipping.",
                info_gains_msg.size(), centroids_msg.poses.size());
            return;
        }
        
        geometry_msgs::msg::TransformStamped robot_transform_map;
        try
        {
            robot_transform_map = tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero);
        }
        catch(const tf2::TransformException& ex)
        {
            RCLCPP_WARN(this->get_logger(), "Could not get transform: %s", ex.what());
            // Publish all frontiers with zero scores so the system can continue (no distance weighting)
            std::vector<double> equal_scores(centroids_msg.poses.size(), 0.0f);
            publishAuctionDataMsg(centroids_msg, equal_scores, 0.0, 0.0);
            return; 
        }
        
        double robot_x = robot_transform_map.transform.translation.x;
        double robot_y = robot_transform_map.transform.translation.y;
        
        if (centroids_msg.poses.empty())
        {
            geometry_msgs::msg::PoseArray empty_msg;
            empty_msg.header = centroids_msg.header;
 
            std::vector<double> empty_scores;
 
            publishAuctionDataMsg(empty_msg, empty_scores, robot_x, robot_y);
            publishFrontierCosts({}, {}, robot_x, robot_y);   // Burgard: no frontiers
            return;
        }
 
        geometry_msgs::msg::PoseStamped selected_frontier;
        selected_frontier.header = centroids_msg.header;
        
        if(!path_queue_.empty())
        {
            RCLCPP_WARN(this->get_logger(), "\nPrevious path computation still in progress, skipping");
            return;
        }
 
        path_results_.clear();
        pending_header_ = centroids_msg.header;
        computePathToCentroids(centroids_msg, info_gains_msg, robot_x, robot_y);
    }
 
    geometry_msgs::msg::Pose selectFirstCentroid(const geometry_msgs::msg::PoseArray& centroids_msg)
    {
        return centroids_msg.poses[0];
    }
 
    geometry_msgs::msg::Pose selectClosestCentroid(const geometry_msgs::msg::PoseArray& centroids_msg, double robot_x, double robot_y)
    {
 
        double min_distance = std::numeric_limits<double>::infinity();
        size_t min_index = 0;
        for(size_t i = 0; i < centroids_msg.poses.size(); i++)
        {
            double frontier_x = centroids_msg.poses[i].position.x;
            double frontier_y = centroids_msg.poses[i].position.y;
            
            double distance = calculateDistance(robot_x, robot_y, frontier_x, frontier_y); 
            if(distance < min_distance)
            {
                min_distance = distance;
                min_index = i;
            }
        }
        return centroids_msg.poses[min_index];
    }
    double calculateDistance(double x1, double y1, double x2, double y2)
    { return sqrt( (x1 - x2)*(x1 - x2) + (y1 - y2)*(y1 - y2) ); }
 
    void computePathToCentroids(const geometry_msgs::msg::PoseArray& centroids, const std::vector<double>& info_gains, double robot_x, double robot_y)
    {
        path_queue_ = std::queue<PendingCentroid>();
        pending_header_ = centroids.header;
        if (!compute_path_client_->wait_for_action_server(1s))
        {
            RCLCPP_WARN(this->get_logger(), "\nCompute Path action server not up yet");
            action_server_failure_count_++;
            if(action_server_failure_count_ > 2)
            {
                action_server_failure_count_ = 0;
                for(size_t i=0; i < centroids.poses.size(); i++)
                {
                    path_results_.push_back({
                        centroids.poses[i],
                        correction_factor_ * calculateDistance(robot_x, robot_y, centroids.poses[i].position.x, centroids.poses[i].position.y),
                        info_gains[i]
                    });
                }
                scoreIncomingFrontiers(robot_x, robot_y);
            }
            return;
        }
        action_server_failure_count_ = 0;
 
        for(size_t i=0; i<centroids.poses.size(); i++)
        { 
            double dist = calculateDistance(robot_x, robot_y, centroids.poses[i].position.x, centroids.poses[i].position.y);
            if(dist >= compute_path_range_)
            {
                path_results_.push_back({
                    centroids.poses[i],
                    correction_factor_ * dist,
                    info_gains[i]
                });
                continue;
            }
            path_queue_.push({centroids.poses[i], info_gains[i]});
        }
        sendNextPathRequest(robot_x, robot_y);
    }
    void sendNextPathRequest(double robot_x, double robot_y)
    {
        if(path_queue_.empty()) 
        {
            scoreIncomingFrontiers(robot_x, robot_y);
            return;
        }
        auto pending = path_queue_.front(); path_queue_.pop();
 
        auto goal_msg = ComputePathToPose::Goal();
        goal_msg.use_start = true;
        goal_msg.start.header = pending_header_;
        goal_msg.start.pose.position.x = robot_x;
        goal_msg.start.pose.position.y = robot_y;
        goal_msg.start.pose.orientation.w = 1.0;
        goal_msg.goal.header = pending_header_;
        goal_msg.planner_id = "FrontierScorer";
 
        auto centroid = pending.centroid;
        auto info_gain = pending.info_gain;
 
        goal_msg.goal.pose = centroid;
 
        // Add callbacks
        auto options = rclcpp_action::Client<ComputePathToPose>::SendGoalOptions();
        options.result_callback = [this, centroid, info_gain, robot_x, robot_y](const GoalHandleComputePath::WrappedResult& result) {
            this->getResult(result, centroid, info_gain, robot_x, robot_y);
        };
        options.goal_response_callback = [this, centroid, info_gain, robot_x, robot_y](const GoalHandleComputePath::SharedPtr& goal_handle) {
            if(!goal_handle)
            {
                RCLCPP_WARN(this->get_logger(), "Error with ComputePathtoPose - Goal rejected; falling back to Euclidean distance");
                double fallback_dist = correction_factor_ * calculateDistance(centroid.position.x, centroid.position.y, robot_x, robot_y);
                path_results_.push_back({centroid, fallback_dist, info_gain});
                sendNextPathRequest(robot_x, robot_y);
            }
        };
        compute_path_client_->async_send_goal(goal_msg, options);
    }
    void getResult(const GoalHandleComputePath::WrappedResult& result, const geometry_msgs::msg::Pose& centroid, double info_gain, double robot_x, double robot_y)
    {
        double path_length = 0.0;
        switch(result.code)
        {
            case rclcpp_action::ResultCode::SUCCEEDED:
                if(result.result->error_code != 0)
                {
                    RCLCPP_WARN(this->get_logger(), "Path computed but with error code: %d, falling back to Euclidean distance", result.result->error_code);
                    // Straight-line distance underestimates travel; correct it.
                    path_length = correction_factor_ * calculateDistance(centroid.position.x, centroid.position.y, robot_x, robot_y);
                }
                else
                {
                    // Real planned path: already the travel distance.
                    path_length = computePathLength(result.result->path.poses);
                }
                break;
            default:
                RCLCPP_WARN(this->get_logger(), "Error with getting path length with code: %d, falling back to Euclidean distance",  static_cast<int>(result.code));
                path_length = correction_factor_ * calculateDistance(centroid.position.x, centroid.position.y, robot_x, robot_y);
                break;
        }
        path_results_.push_back({centroid, path_length, info_gain});
        sendNextPathRequest(robot_x, robot_y);
    }
    double computePathLength(const std::vector<geometry_msgs::msg::PoseStamped>& poses)
    {
        double path_length = 0.0;
        for(size_t i = 1; i < poses.size(); i++)
        {
            path_length += calculateDistance(
                poses[i-1].pose.position.x,
                poses[i-1].pose.position.y,
                poses[i].pose.position.x,
                poses[i].pose.position.y);
        }
        return path_length;
    }
 
    void scoreIncomingFrontiers(double robot_x, double robot_y)
    {
        const size_t N = path_results_.size();
        std::vector<double> scores(N);

        // Refresh the claim regions once per scoring pass.
        const rclcpp::Time now = this->now();
        claims_.prune(now);
        const claim_coord::GridView grid = costmap_.view();
        claim_field_.refresh(claims_, grid, now);
        size_t penalised = 0;
 
        for (size_t i = 0; i < N; ++i)
        {
            double utility = utilityFunction(path_results_[i].info_gain);
            double cost = costFunction(i);

            // Claim penalty as extra travel distance, so it is directly
            // comparable to the path length: with distance_weight 1.0, every
            // metre multiplies the score by ~0.37. A multiplicative discount
            // of 0.5 would only be worth ~0.7 m and would rarely change the choice.
            if (!burgard_ && !claim_field_.yielded().empty())
            {
                std::string by;
                const double w = claim_field_.weight(grid, path_results_[i].centroid.position, &by);
                if (w > 0.0)
                {
                    cost += claim_penalty_m_ * w;
                    penalised++;
                    RCLCPP_DEBUG(this->get_logger(), "Frontier (%.2f, %.2f) near %s's claim: +%.2f m",
                                 path_results_[i].centroid.position.x, path_results_[i].centroid.position.y,
                                 by.c_str(), claim_penalty_m_ * w);
                }
            }
            // Value and distance trade off through the two weights: doubling a
            // frontier's value is worth 0.69 * info_gain_weight / distance_weight
            // metres of extra travel.
            scores[i] = std::pow(utility, info_gain_weight_) * std::exp(-distance_weight_ * cost) * 1e6;
        }
 
        if (penalised > 0)
        {
            RCLCPP_INFO(this->get_logger(), "Claim penalty applied to %zu/%zu frontiers (yielding to %zu robot(s))",
                        penalised, N, claim_field_.yielded().size());
        }

        // Hysteresis on this robot's own target. A higher-priority claim's
        // penalty (e^-4 at full weight) still overrides it, which is the point.
        const claim_coord::Claim* mine = burgard_ ? nullptr : claims_.mine();
        if(mine)
        {
            for(size_t i = 0; i < N; i++)
            {
                if(isSameCentroid(path_results_[i].centroid.position, mine->point))
                {
                    scores[i] *= hysteresis_factor_;
                    break;
                }
            }
        }
 
        // Create index array 0..N-1
        std::vector<size_t> indices(N);
        std::iota(indices.begin(), indices.end(), 0);
 
        // Sort indices by descending score
        std::sort(indices.begin(), indices.end(),
                [&](size_t a, size_t b) { return scores[a] > scores[b]; });
 
        // Build the sorted messages using the index order
        geometry_msgs::msg::PoseArray sorted_centroids;
        sorted_centroids.header = pending_header_;  // preserve header
        std::vector<double> sorted_scores(N);
        for (size_t i = 0; i < N; ++i)
        {
            sorted_centroids.poses.push_back(path_results_[indices[i]].centroid);
            sorted_scores[i] = scores[indices[i]];
        }
 
        publishAuctionDataMsg(sorted_centroids, sorted_scores, robot_x, robot_y);
        publishFrontierCosts(path_results_, scores, robot_x, robot_y);   // scores: same order as path_results_
    }
    // Burgard: every frontier with its plain path cost V (metres). Hybrid
    // (burgard_ig): also our score of each frontier, computed above without
    // claim penalty and hysteresis (both are off in Burgard modes).
    void publishFrontierCosts(const std::vector<CentroidPathResult> & results, const std::vector<double> & scores,
                              double robot_x, double robot_y)
    {
        if (!burgard_) { return; }
        diffrobot_interfaces::msg::FrontierCosts msg;
        msg.header = pending_header_;
        for (size_t i = 0; i < results.size(); ++i)
        {
            msg.frontiers.push_back(results[i].centroid.position);
            msg.costs.push_back(results[i].path_length);
            if (burgard_ig_ && i < scores.size()) { msg.scores.push_back(scores[i]); }
        }
        msg.robot_position.x = robot_x;
        msg.robot_position.y = robot_y;
        frontier_costs_publisher_->publish(msg);
    }
    // Unknown area (m^2) the rays from the centroid reach: cell count times
    // cell area. Replaces frontier length, which scored the unseen side of a
    // box as highly as a doorway into an unmapped room.
    double utilityFunction(double info_gain)
    {
        return info_gain * map_resolution_ * map_resolution_;
    }
    double costFunction(size_t index)
    {
        double cost = path_results_[index].path_length;
        return cost;
    }
	bool isSameCentroid(const geometry_msgs::msg::Point& p1,
						const geometry_msgs::msg::Point& p2)
	{
        double_t tolerance = same_centroid_checking_tolerance_;
 
    	bool x_condition = fabs(p1.x - p2.x) <= map_resolution_ * tolerance;
    	bool y_condition = fabs(p1.y - p2.y) <= map_resolution_ * tolerance;
    	return (x_condition && y_condition);
	}
    void publishAuctionDataMsg(const geometry_msgs::msg::PoseArray& sorted_centroids, std::vector<double> sorted_frontier_scores, double robot_x, double robot_y)
    {   
        auto auction_data_msg = diffrobot_interfaces::msg::AuctionData();
        auction_data_msg.sorted_frontiers = sorted_centroids;
        auction_data_msg.sorted_frontier_scores = sorted_frontier_scores;
        auction_data_msg.robot_position.x = robot_x;
        auction_data_msg.robot_position.y = robot_y;
        auction_data_msg.robot_position.z = 0.0;
        auction_data_publisher_->publish(auction_data_msg);
    }
 
    // Tracks every robot's claim, this robot's own included (own claim drives
    // hysteresis; others drive the claim penalty). An empty frame id releases
    // the claim.
    void callbackActiveFrontier(const diffrobot_interfaces::msg::ActiveFrontier& active_frontier_msg)
    {
        if (msg_loss_.drop("active_frontier", active_frontier_msg.robot_id, this->now().seconds(),
                           message_loss::stampKey(active_frontier_msg.header.stamp))) { return; }
        claims_.update(active_frontier_msg, this->now());
    }
 
    rclcpp::Subscription<diffrobot_interfaces::msg::FrontierData>::SharedPtr frontier_data_subscriber_;
    rclcpp::Publisher<diffrobot_interfaces::msg::AuctionData>::SharedPtr auction_data_publisher_;
    tf2_ros::Buffer::SharedPtr tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
    
    double map_resolution_;
    double info_gain_weight_;
    double distance_weight_;
 
    rclcpp_action::Client<nav2_msgs::action::ComputePathToPose>::SharedPtr compute_path_client_;
    uint8_t action_server_failure_count_;
    std_msgs::msg::Header pending_header_;
 
    double compute_path_range_;
    double correction_factor_;
 
    rclcpp::Subscription<diffrobot_interfaces::msg::ActiveFrontier>::SharedPtr active_frontier_subscriber_;

    // claim coordination
    rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr costmap_subscriber_;
    rclcpp::Subscription<map_msgs::msg::OccupancyGridUpdate>::SharedPtr costmap_update_subscriber_;
    claim_coord::CostmapBuffer costmap_;
    claim_coord::ClaimTracker claims_;
    claim_coord::ClaimPenaltyField claim_field_;
    double claim_penalty_m_;
 
    double same_centroid_checking_tolerance_;
    double hysteresis_factor_;

    // Burgard baseline and message loss (both off by default)
    bool burgard_ = false;
    bool burgard_ig_ = false;
    rclcpp::Publisher<diffrobot_interfaces::msg::FrontierCosts>::SharedPtr frontier_costs_publisher_;
    message_loss::Filter msg_loss_;
    rclcpp::TimerBase::SharedPtr msg_loss_timer_;
};
 
int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<FrontierSelectionNode>(); 
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}