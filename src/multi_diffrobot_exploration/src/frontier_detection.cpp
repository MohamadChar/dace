#include <vector>
#include <set>
#include <tuple>
#include <queue>
#include <array>
#include <cmath>
#include <algorithm>
#include <map>
#include <stdexcept>
#include <chrono>
#include "rclcpp/rclcpp.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "map_msgs/msg/occupancy_grid_update.hpp"
#include "nav2_msgs/srv/get_costmap.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "visualization_msgs/msg/marker_array.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/pose_array.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "diffrobot_interfaces/msg/frontier_data.hpp"
#include "diffrobot_interfaces/msg/active_frontier.hpp"
#include "tf2_ros/buffer.hpp"
#include "tf2_ros/transform_listener.hpp"
#include "claim_coordination.hpp"
#include "message_loss_ros.hpp"

using namespace std::chrono_literals;
using namespace std::placeholders;

struct RGB
{
    float r;
    float g;
    float b;
};

class FrontierDetectionNode : public rclcpp::Node 
{
public:
    FrontierDetectionNode() : Node("frontier_detection")
    {
		this->declare_parameter("frontier_cell_detection_threshold", 50);
		this->declare_parameter("map_edge_margin", 3);
		this->declare_parameter("global_costmap_topic", "global_costmap/costmap");
		this->declare_parameter("min_frontier_size", 6);
		this->declare_parameter("local_processing_range", 20.0);
		this->declare_parameter("processing_frequency", 1.0);
		this->declare_parameter("lethal_cost_threshold", 90);
		this->declare_parameter("clearance_check_radius_cells", 2);
		this->declare_parameter("use_eight_connected", true);
		this->declare_parameter("min_unknown_neighbors", 2);
		this->declare_parameter("robot_clearance_radius", 0.2);
		frontier_cell_detection_threshold_ = this->get_parameter("frontier_cell_detection_threshold").as_int();
		map_edge_margin_ = static_cast<uint32_t>(this->get_parameter("map_edge_margin").as_int());
		std::string global_costmap_topic = this->get_parameter("global_costmap_topic").as_string();
		min_frontier_size_ = this->get_parameter("min_frontier_size").as_int();
		local_processing_range_ = this->get_parameter("local_processing_range").as_double();
		double processing_frequency = this->get_parameter("processing_frequency").as_double();
		lethal_cost_threshold_ = this->get_parameter("lethal_cost_threshold").as_int();
		clearance_check_radius_cells_ = this->get_parameter("clearance_check_radius_cells").as_int();
		use_eight_connected_ = this->get_parameter("use_eight_connected").as_bool();
		min_unknown_neighbors_ = this->get_parameter("min_unknown_neighbors").as_int();
		robot_clearance_radius_ = this->get_parameter("robot_clearance_radius").as_double();

		this->declare_parameter("frontier_match_distance", 0.5);
		this->declare_parameter("min_observations_to_confirm", 2);
		this->declare_parameter("max_missed_cycles", 3);
		this->declare_parameter("max_tracked_frontiers", 50);
		frontier_match_distance_ = this->get_parameter("frontier_match_distance").as_double();
		min_observations_to_confirm_ = this->get_parameter("min_observations_to_confirm").as_int();
		max_missed_cycles_ = this->get_parameter("max_missed_cycles").as_int();
		max_tracked_frontiers_ = this->get_parameter("max_tracked_frontiers").as_int();

		std::string map_update_topic = global_costmap_topic + "_updates";
		auto costmap_qos = rclcpp::QoS(1).transient_local().reliable();
		auto update_qos  = rclcpp::QoS(20).reliable();

		globalcostmap_subscriber_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(global_costmap_topic, costmap_qos, std::bind(&FrontierDetectionNode::callbackGlobalCostmap, this, _1));
		frontier_visuals_publisher_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("frontier_cells_markers", 10);
		centroid_visuals_publisher_ = this->create_publisher<visualization_msgs::msg::Marker>("frontier_centroid_markers", 10);
		frontier_data_publisher_ = this->create_publisher<diffrobot_interfaces::msg::FrontierData>("centroids", 10);
		globalcostmap_update_subscriber_ = this->create_subscription<map_msgs::msg::OccupancyGridUpdate>(map_update_topic, update_qos, std::bind(&FrontierDetectionNode::callbackCostmapUpdate, this, _1));
		processing_timer_ = this->create_wall_timer(
			std::chrono::duration<double>(1.0 / processing_frequency),
			std::bind(&FrontierDetectionNode::runDetectionCycle, this));

		// Start-up fallback: Nav2 publishes the full costmap only at start and on
		// resize, and only if someone is subscribed at that moment. If no one was
		// (e.g. no RViz), only updates ever arrive and detection never starts.
		// So if no full costmap has arrived after a few seconds, request it once
		// from Nav2's get_costmap service.
		this->declare_parameter("costmap_request_delay", 3.0);   // s; <= 0 disables the fallback
		const double costmap_request_delay = this->get_parameter("costmap_request_delay").as_double();
		const auto slash = global_costmap_topic.find_last_of('/');
		const std::string default_costmap_service = (slash == std::string::npos)
			? "get_" + global_costmap_topic
			: global_costmap_topic.substr(0, slash + 1) + "get_" + global_costmap_topic.substr(slash + 1);
		this->declare_parameter("costmap_service", default_costmap_service);   // global_costmap/get_costmap
		costmap_service_name_ = this->get_parameter("costmap_service").as_string();
		if (costmap_request_delay > 0.0)
		{
			costmap_client_ = this->create_client<nav2_msgs::srv::GetCostmap>(costmap_service_name_);
			costmap_request_timer_ = this->create_wall_timer(
				std::chrono::duration<double>(costmap_request_delay),
				std::bind(&FrontierDetectionNode::requestCostmapIfMissing, this));
		}

        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);


		this->declare_parameter("use_bounding_rectangle", false);
		use_bounding_rectangle_ = this->get_parameter("use_bounding_rectangle").as_bool();

		if (use_bounding_rectangle_)
		{
		    auto latched_qos = rclcpp::QoS(1).transient_local().reliable();
		    boundary_subscriber_ = this->create_subscription<geometry_msgs::msg::PolygonStamped>(
		        "/exploration_boundary", latched_qos,
		        std::bind(&FrontierDetectionNode::callbackBoundary, this, _1));
		    RCLCPP_INFO(this->get_logger(),
		        "\033[33m Bounding rectangle enabled — waiting for boundary before detecting frontiers.\033[0m");
		}

		// Frontiers other robots are heading to. They must not keep this robot
		// in local mode: it would wait for the other robot instead of exploring.
		this->declare_parameter("local_blacklist_checking_tolerance", 30.0);  // cells, same test as the auction
		this->declare_parameter("claim_timeout", 3.0);                        // s without a refresh before a claim is dropped
		claim_tolerance_cells_ = this->get_parameter("local_blacklist_checking_tolerance").as_double();
		claim_timeout_ = this->get_parameter("claim_timeout").as_double();

		my_robot_id_ = this->get_namespace();
		if (!my_robot_id_.empty() && my_robot_id_[0] == '/') { my_robot_id_ = my_robot_id_.substr(1); }

		// Coordinating: all robots' claims (shared topic). Uncoordinated: only
		// this robot's own claim (namespaced topic, see frontier_goal_sender),
		// so other robots never affect the local/global scan mode.
		this->declare_parameter("multi_robot_aware", false);
		const bool multi_robot_aware = this->get_parameter("multi_robot_aware").as_bool();
		const std::string claim_topic = multi_robot_aware ? "/active_frontier" : "active_frontier";
		active_frontier_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::ActiveFrontier>(
			claim_topic, 10,
			std::bind(&FrontierDetectionNode::callbackActiveFrontier, this, _1));

		// Claim regions: a frontier inside the area of a claim this robot
		// yields to is heavily penalised by frontier_selection, so it must not
		// hold this robot in local mode either, or the robot would only ever
		// see the room it is supposed to leave.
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
		this->declare_parameter("scan_mode_yield_weight", 0.5);   // penalty weight at which a frontier stops counting
		scan_mode_yield_weight_ = this->get_parameter("scan_mode_yield_weight").as_double();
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
		claims_.configure(my_robot_id_, claim_timeout_, this->get_parameter("claim_priority_epsilon").as_double());
		claims_.setLinger(this->get_parameter("claim_linger_sec").as_double());

		// Burgard baseline: claims are part of our coordination, so they must
		// not shape the scan mode there (every confirmed frontier counts).
		this->declare_parameter("coordination_method", std::string("claims"));
		const std::string method = this->get_parameter("coordination_method").as_string();
		if (method != "claims" && method != "burgard" && method != "burgard_ig") { throw std::runtime_error("coordination_method must be 'claims', 'burgard' or 'burgard_ig'"); }
		burgard_ = (method == "burgard" || method == "burgard_ig");   // both: claims do not affect the scan mode
		msg_loss_ = message_loss::makeFilter(*this, my_robot_id_);
		msg_loss_timer_ = message_loss::makeReportTimer(*this, msg_loss_);

		// Information gain: rays cast from each frontier's centroid, counting
		// unknown cells until a wall, the map edge or the ray range.
		this->declare_parameter("info_gain_num_rays", 32);
		this->declare_parameter("info_gain_ray_range", 4.0);   // m
		info_gain_num_rays_ = static_cast<int>(this->get_parameter("info_gain_num_rays").as_int());
		info_gain_ray_range_ = this->get_parameter("info_gain_ray_range").as_double();
		if (info_gain_num_rays_ <= 0 || info_gain_ray_range_ <= 0.0) {
			RCLCPP_ERROR(this->get_logger(), "info_gain_num_rays and info_gain_ray_range must be positive");
			throw std::runtime_error("Invalid info gain parameters");
		}
		// Info-gain filter: clusters whose rays reach fewer unknown cells than this are noise
		this->declare_parameter("min_info_gain_cells", 40.0);
		// Free cells a ray may cross before reaching unknown; stops gain borrowed from other frontiers
		this->declare_parameter("max_free_lead_cells", 15);
		min_info_gain_cells_ = this->get_parameter("min_info_gain_cells").as_double();
		max_free_lead_cells_ = static_cast<int>(this->get_parameter("max_free_lead_cells").as_int());


		
		RCLCPP_INFO(this->get_logger(), "Frontier Cells Detection Node has been started.");
    }

private:
	struct TrackedFrontier
	{
		int id;
		geometry_msgs::msg::Point centroid;
		uint32_t size;
		int observation_count;
		int missed_count;
		bool confirmed;
		double info_gain;
	};

	void callbackGlobalCostmap(const nav_msgs::msg::OccupancyGrid::SharedPtr msg)
	{
		loadFullCostmap(msg->data, msg->info.width, msg->info.height,
			msg->info.origin.position.x, msg->info.origin.position.y,
			msg->info.resolution, msg->header.frame_id, "topic");
	}

	// Replaces the buffer and resets everything derived from it (a full rescan follows).
	void loadFullCostmap(std::vector<int8_t> data, uint32_t width, uint32_t height,
		double origin_x, double origin_y, double resolution,
		const std::string& frame_id, const char* source)
	{
		costmap_buffer_    = std::move(data);
		buffer_width_      = width;
		buffer_height_     = height;
		buffer_origin_x_   = origin_x;
		buffer_origin_y_   = origin_y;
		buffer_resolution_ = resolution;
		buffer_frame_id_   = frame_id;

		frontier_cells_.clear();
		frontier_clusters_.clear();
		cluster_sizes_.clear();
		cluster_centroids_.clear();
		cluster_gains_.clear();

		dirty_valid_ = false;
		need_full_rescan_ = true;

		RCLCPP_INFO(this->get_logger(),
			"\n\033[35m Full costmap received (%s) — %ux%u, origin (%.2f, %.2f) — derived state reset \033[0m",
			source, buffer_width_, buffer_height_, buffer_origin_x_, buffer_origin_y_);
	}

	// Nav2 cost (0..255) -> OccupancyGrid value (-1..100), exactly as Nav2's
	// Costmap2DPublisher translates it for the topic, so later costmap updates
	// patch a consistent buffer.
	static int8_t nav2CostToOccupancy(uint8_t cost)
	{
		if (cost == 0)   { return 0; }     // free
		if (cost == 253) { return 99; }    // inscribed
		if (cost == 254) { return 100; }   // lethal
		if (cost == 255) { return -1; }    // unknown
		return static_cast<int8_t>(1 + (97 * (cost - 1)) / 251);   // 1..252 -> 1..98
	}

	// Start-up fallback (see constructor). Runs every costmap_request_delay s
	// until a full costmap is in the buffer, from the topic or the service.
	void requestCostmapIfMissing()
	{
		if (!costmap_buffer_.empty())
		{
			costmap_request_timer_->cancel();   // done: the topic keeps it up to date from here
			return;
		}
		const auto now = std::chrono::steady_clock::now();
		if (costmap_request_pending_ && now - costmap_request_sent_ < std::chrono::seconds(10))
		{
			return;   // still waiting for the answer
		}
		if (!costmap_client_->service_is_ready())
		{
			RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
				"No full costmap yet and service '%s' is not available — waiting", costmap_service_name_.c_str());
			return;
		}
		if (costmap_request_pending_)
		{
			RCLCPP_WARN(this->get_logger(), "No answer from '%s' after 10 s — asking again",
				costmap_service_name_.c_str());
			costmap_client_->prune_pending_requests();
		}
		RCLCPP_INFO(this->get_logger(),
			"No full costmap on the topic yet — requesting it from '%s'", costmap_service_name_.c_str());
		costmap_request_pending_ = true;
		costmap_request_sent_ = now;
		auto request = std::make_shared<nav2_msgs::srv::GetCostmap::Request>();
		costmap_client_->async_send_request(request,
			[this](rclcpp::Client<nav2_msgs::srv::GetCostmap>::SharedFuture future)
			{
				costmap_request_pending_ = false;
				if (!costmap_buffer_.empty()) { return; }   // the topic was faster: keep that one
				const auto& map = future.get()->map;
				const uint32_t width = map.metadata.size_x;
				const uint32_t height = map.metadata.size_y;
				if (width == 0 || height == 0 || map.data.size() != static_cast<size_t>(width) * height)
				{
					RCLCPP_WARN(this->get_logger(), "Costmap from '%s' is malformed (%zu cells for %ux%u) — will retry",
						costmap_service_name_.c_str(), map.data.size(), width, height);
					return;
				}
				std::vector<int8_t> data(map.data.size());
				std::transform(map.data.begin(), map.data.end(), data.begin(),
					[](uint8_t c) { return nav2CostToOccupancy(c); });
				loadFullCostmap(std::move(data), width, height,
					map.metadata.origin.position.x, map.metadata.origin.position.y,
					map.metadata.resolution, map.header.frame_id, "service");
			});
	}

	void callbackCostmapUpdate(const map_msgs::msg::OccupancyGridUpdate::SharedPtr msg)
	{
		if (costmap_buffer_.empty()) { return; }

		if (msg->x < 0 || msg->y < 0 ||
			static_cast<uint32_t>(msg->x) + msg->width  > buffer_width_ ||
			static_cast<uint32_t>(msg->y) + msg->height > buffer_height_)
		{
			RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
				"Update rect outside buffer bounds — dropping, waiting for full costmap");
			return;
		}

		// origin of the update rectangle
		const uint32_t rx = static_cast<uint32_t>(msg->x);
		const uint32_t ry = static_cast<uint32_t>(msg->y);

		// overwrite the buffer only where the rectangle is by looping and indexing with an offset of rx,ry 
		for (uint32_t r = 0; r < msg->height; r++)
		{
			for (uint32_t c = 0; c < msg->width; c++)
			{
				costmap_buffer_[(ry + r) * buffer_width_ + (rx + c)] = msg->data[r * msg->width + c];
			}
		}
		// saving the rectangle dimensions where we modified the buffer, but + 1-cell halo
		const uint32_t halo = static_cast<uint32_t>(std::max(1, clearance_check_radius_cells_));
		const uint32_t r0 = (ry < halo) ? 0 : ry - halo;
		const uint32_t c0 = (rx < halo) ? 0 : rx - halo;
		const uint32_t r1 = std::min(ry + msg->height + halo, buffer_height_);
		const uint32_t c1 = std::min(rx + msg->width  + halo, buffer_width_);

		if (!dirty_valid_)
		{
			dirty_min_row_ = r0; dirty_max_row_ = r1;
			dirty_min_col_ = c0; dirty_max_col_ = c1;
			dirty_valid_ = true;
		}
		else
		{
			dirty_min_row_ = std::min(dirty_min_row_, r0);
			dirty_max_row_ = std::max(dirty_max_row_, r1);
			dirty_min_col_ = std::min(dirty_min_col_, c0);
			dirty_max_col_ = std::max(dirty_max_col_, c1);
		}
	}

	void runDetectionCycle()
	{
		if (costmap_buffer_.empty())
		{
			RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
				"No full costmap received yet — check QoS and node start order");
			return;
		}
		if (use_bounding_rectangle_ && !boundary_received_)
		{
		    RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
		        "Waiting for exploration boundary...");
		    return;
		}

		geometry_msgs::msg::TransformStamped robot_tf;
		try {
			robot_tf = tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero);
		}
		catch (const tf2::TransformException& ex) {
			RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
				"Could not get transform: %s", ex.what());
			return;
		}
		const double robot_x = robot_tf.transform.translation.x;
		const double robot_y = robot_tf.transform.translation.y;

		bool cells_changed = true;

		if (scan_mode_ == ScanMode::Local)
		{
			frontier_cells_.clear();

			const long robot_row = static_cast<long>(std::floor((robot_y - buffer_origin_y_) / buffer_resolution_));
			const long robot_col = static_cast<long>(std::floor((robot_x - buffer_origin_x_) / buffer_resolution_));
			const long radius    = static_cast<long>(std::floor((local_processing_range_ / 2.0) / buffer_resolution_));

			const long r0_signed = robot_row - radius;
			const long c0_signed = robot_col - radius;
			const uint32_t r0 = (r0_signed < 0) ? 0 : static_cast<uint32_t>(r0_signed);
			const uint32_t c0 = (c0_signed < 0) ? 0 : static_cast<uint32_t>(c0_signed);

			const long r1 = std::min<long>(robot_row + radius, buffer_height_);
			const long c1 = std::min<long>(robot_col + radius, buffer_width_);
			if (r1 > static_cast<long>(r0) && c1 > static_cast<long>(c0))
			{
				detectFrontierCells(costmap_buffer_, r0, c0,
									static_cast<uint32_t>(c1 - c0),   // width
									static_cast<uint32_t>(r1 - r0),   // height
									buffer_width_, buffer_height_);
			}

			need_full_rescan_ = false;
			dirty_valid_ = false;
		}
		else if (need_full_rescan_)
		{
			frontier_cells_.clear();
			detectFrontierCells(costmap_buffer_, 0, 0,
								buffer_width_, buffer_height_,
								buffer_width_, buffer_height_);
			need_full_rescan_ = false;
			dirty_valid_ = false;
			RCLCPP_INFO(this->get_logger(), "\n\033[35m FULL MAP SCAN \033[0m");
		}
		else if (dirty_valid_)
		{
			for (auto it = frontier_cells_.begin(); it != frontier_cells_.end(); )
			{
				const uint32_t row = std::get<0>(*it), col = std::get<1>(*it);
				if (row >= dirty_min_row_ && row < dirty_max_row_ &&
					col >= dirty_min_col_ && col < dirty_max_col_)
					it = frontier_cells_.erase(it);
				else
					++it;
			}

			detectFrontierCells(costmap_buffer_, dirty_min_row_, dirty_min_col_,
								dirty_max_col_ - dirty_min_col_,
								dirty_max_row_ - dirty_min_row_,
								buffer_width_, buffer_height_);
			dirty_valid_ = false;
		}
		else
		{
			cells_changed = false;
		}

		if (cells_changed)
		{
			clusterFrontierCells();
			calculateCentroids();
		}
		updateFrontierTracker(); // every cycle: confirms stable frontiers, ages out stale ones
		
		publishFrontierData();
		renderFrontierClusters();
		renderCentroids();
		updateScanMode(robot_x, robot_y);
	}

	void detectFrontierCells(const std::vector<int8_t>& map_data, uint32_t origin_row, uint32_t origin_column, uint32_t window_width, uint32_t window_height,
							 uint32_t real_map_width, uint32_t real_map_height)
	{
		uint32_t row_end = std::min(origin_row + window_height, real_map_height);
		uint32_t col_end = std::min(origin_column + window_width, real_map_width);


		for (uint32_t row = origin_row; row < row_end; row++)
		{
			for (uint32_t column = origin_column; column < col_end; column++)
			{
				uint32_t current_index = row * real_map_width + column;
				// filter 1: must be within detection threshold 
				if (!(map_data[current_index] >= 0 && map_data[current_index] <= frontier_cell_detection_threshold_)) continue;
				// filter 2: must not be on map edge
				if(isCellOutsideMap(row, column, real_map_width, real_map_height)) { continue; }
				//filter 3: must not have neighbouring lethal cells
				if(hasNearbyLethalCell(row, column, map_data, real_map_width, real_map_height, clearance_check_radius_cells_)) { continue; }

				// filter 4: must have enough unknown neighbors
				static constexpr int32_t offsets_4[][2] = {
					{-1, 0}, {1, 0}, {0, -1}, {0, 1}
				};
				static constexpr int32_t offsets_8[][2] = {
					{-1, 0}, {1, 0}, {0, -1}, {0, 1},
					{-1, -1}, {-1, 1}, {1, -1}, {1, 1}
				};

				const auto& offsets = use_eight_connected_ ? offsets_8 : offsets_4;
				int neighbor_count = use_eight_connected_ ? 8 : 4;
				int unknown_count = 0;

				for (int i = 0; i < neighbor_count; i++)
				{
					int32_t nr = static_cast<int32_t>(row) + offsets[i][0];
					int32_t nc = static_cast<int32_t>(column) + offsets[i][1];

					if (nr < 0 || nc < 0 ||
						nr >= static_cast<int32_t>(real_map_height) ||
						nc >= static_cast<int32_t>(real_map_width)) { continue; }

					uint32_t neighbor_index = static_cast<uint32_t>(nr) * real_map_width + static_cast<uint32_t>(nc);
					if (map_data[neighbor_index] == -1) { unknown_count++; }
				}

				if (unknown_count >= min_unknown_neighbors_)
				{
					// filter 5: must be within exploration boundary
					if (use_bounding_rectangle_ && boundary_received_)
					{
						double cell_x = buffer_origin_x_ + (column + 0.5) * buffer_resolution_;
						double cell_y = buffer_origin_y_ + (row + 0.5) * buffer_resolution_;
						if (cell_x < boundary_min_x_ || cell_x > boundary_max_x_ ||
							cell_y < boundary_min_y_ || cell_y > boundary_max_y_)
						{
							continue;
						}
					}
					frontier_cells_.insert({row, column});
				}
			}
		}
	}
	
	bool isCellOutsideMap(uint32_t row, uint32_t col, uint32_t real_map_width, uint32_t real_map_height)
	{
		return ((row < map_edge_margin_) ||
				(row >= real_map_height - map_edge_margin_) ||
				(col < map_edge_margin_) ||
				(col >= real_map_width - map_edge_margin_)
				);
	}

	bool hasNearbyLethalCell(uint32_t row, uint32_t col, const std::vector<int8_t>& map_data, uint32_t real_map_width, uint32_t real_map_height, int radius)
	{
		for(int32_t r = -radius; r < (radius + 1); r++)
		{
			for(int32_t c = -radius; c < (radius + 1); c++)
			{
				int32_t nr = static_cast<int32_t>(row) + r;
				int32_t nc = static_cast<int32_t>(col) + c;
				if (nr < 0 || nc < 0 ||
					nr >= static_cast<int32_t>(real_map_height) ||
					nc >= static_cast<int32_t>(real_map_width)) { continue; }

            	uint32_t current_index = static_cast<uint32_t>(nr) * real_map_width + static_cast<uint32_t>(nc);
				if(map_data[current_index] >= lethal_cost_threshold_) { return true; }
			}
		}
		return false;
	}


	void clusterFrontierCells()
	{
		frontier_clusters_.clear();
		cluster_sizes_.clear();
		std::set<std::tuple<uint32_t, uint32_t>> visited_frontier_cells;
		
		uint32_t map_width = buffer_width_;
		uint32_t map_height = buffer_height_;

		for (const auto& cell : frontier_cells_)
		{
			// if cell is visited, then skip it
			if(visited_frontier_cells.find(cell) != visited_frontier_cells.end()) { continue; }


			std::vector<std::tuple<uint32_t, uint32_t>> cluster;
			std::queue<std::tuple<uint32_t, uint32_t>> q;
			q.push(cell);
			visited_frontier_cells.insert(cell);

			while(!q.empty())
			{
				std::tuple<uint32_t, uint32_t> current_cell = q.front(); q.pop();
				cluster.push_back(current_cell);
				uint32_t row = std::get<0>(current_cell);
				uint32_t column = std::get<1>(current_cell);

				if (row > 0)
				{
					std::tuple<uint32_t, uint32_t> up_cell = {row-1 , column};
					if ( (frontier_cells_.find(up_cell) != frontier_cells_.end()) &&
						!(visited_frontier_cells.find(up_cell) != visited_frontier_cells.end()) )
					{
						visited_frontier_cells.insert(up_cell);
						q.push(up_cell);
					}
					if(column > 0)
					{
						std::tuple<uint32_t, uint32_t> up_left_cell = {row-1 , column-1};
						if ( (frontier_cells_.find(up_left_cell) != frontier_cells_.end()) &&
							!(visited_frontier_cells.find(up_left_cell) != visited_frontier_cells.end()) )
						{
							visited_frontier_cells.insert(up_left_cell);
							q.push(up_left_cell);
						}						
					}
					if(column < map_width - 1)
					{
						std::tuple<uint32_t, uint32_t> up_right_cell = {row-1 , column+1};
						if ( (frontier_cells_.find(up_right_cell) != frontier_cells_.end()) &&
							!(visited_frontier_cells.find(up_right_cell) != visited_frontier_cells.end()) )
						{
							visited_frontier_cells.insert(up_right_cell);
							q.push(up_right_cell);
						}							
					}
				}

				if (row < map_height - 1)
				{
					std::tuple<uint32_t, uint32_t> down_cell = {row+1 , column};
					if ( (frontier_cells_.find(down_cell) != frontier_cells_.end()) &&
						!(visited_frontier_cells.find(down_cell) != visited_frontier_cells.end()) )
					{
						visited_frontier_cells.insert(down_cell);
						q.push(down_cell);
					}
					if(column > 0)
					{
						std::tuple<uint32_t, uint32_t> down_left_cell = {row+1 , column-1};
						if ( (frontier_cells_.find(down_left_cell) != frontier_cells_.end()) &&
							!(visited_frontier_cells.find(down_left_cell) != visited_frontier_cells.end()) )
						{
							visited_frontier_cells.insert(down_left_cell);
							q.push(down_left_cell);
						}						
					}
					if(column < map_width - 1)
					{
						std::tuple<uint32_t, uint32_t> down_right_cell = {row+1 , column+1};
						if ( (frontier_cells_.find(down_right_cell) != frontier_cells_.end()) &&
							!(visited_frontier_cells.find(down_right_cell) != visited_frontier_cells.end()) )
						{
							visited_frontier_cells.insert(down_right_cell);
							q.push(down_right_cell);
						}							
					}
				}

				if (column > 0)
				{
					std::tuple<uint32_t, uint32_t> left_cell = {row , column-1};
					if ( (frontier_cells_.find(left_cell) != frontier_cells_.end()) &&
						!(visited_frontier_cells.find(left_cell) != visited_frontier_cells.end()) )
					{
						visited_frontier_cells.insert(left_cell);
						q.push(left_cell);
					}
				}

				if (column < map_width - 1)
				{
					std::tuple<uint32_t, uint32_t> right_cell = {row , column+1};
					if ( (frontier_cells_.find(right_cell) != frontier_cells_.end()) &&
						!(visited_frontier_cells.find(right_cell) != visited_frontier_cells.end()) )
					{
						visited_frontier_cells.insert(right_cell);
						q.push(right_cell);
					}
				}

			}
			if(cluster.size() >= min_frontier_size_)
			{ 
				frontier_clusters_.push_back(cluster);
				cluster_sizes_.push_back(cluster.size());
			}
		}
	}

	void renderFrontierClusters()
	{
		size_t id_counter = 1;
		auto displayed_clusters_msg = visualization_msgs::msg::MarkerArray();
		
		double costmap_resolution = buffer_resolution_;
		double origin_x = buffer_origin_x_;
		double origin_y = buffer_origin_y_;
		
		auto delete_marker = visualization_msgs::msg::Marker();
		delete_marker.action = visualization_msgs::msg::Marker::DELETEALL;
		delete_marker.ns = "frontier_clusters";
		displayed_clusters_msg.markers.push_back(delete_marker);


		float r=1.0, g=0.5, b=0;
		
		for(const auto& cluster: frontier_clusters_)
		{
			auto displayed_markers_msg = visualization_msgs::msg::Marker();

			displayed_markers_msg.id = id_counter++;
			displayed_markers_msg.ns = "frontier_clusters";
			displayed_markers_msg.header.frame_id = buffer_frame_id_;
			displayed_markers_msg.header.stamp = this->now();
			displayed_markers_msg.type = visualization_msgs::msg::Marker::POINTS;
			displayed_markers_msg.action = visualization_msgs::msg::Marker::ADD;
			displayed_markers_msg.color.r = r;
			displayed_markers_msg.color.g = g;
			displayed_markers_msg.color.b = b;
			displayed_markers_msg.color.a = 0.7f;
			displayed_markers_msg.scale.x = costmap_resolution;
			displayed_markers_msg.scale.y = costmap_resolution;
			displayed_markers_msg.scale.z = costmap_resolution;
			displayed_markers_msg.pose.position.z = costmap_resolution;
			displayed_markers_msg.pose.orientation.w = 1.0;
			for (const auto& cell : cluster)
			{
				uint32_t row = std::get<0>(cell);
				uint32_t column = std::get<1>(cell);

				double x = origin_x + (column+0.5) * costmap_resolution;
				double y = origin_y + (row+0.5) * costmap_resolution;

				auto point = geometry_msgs::msg::Point();
				point.x = x;
				point.y = y;

				displayed_markers_msg.points.push_back(point);
			}

			displayed_clusters_msg.markers.push_back(displayed_markers_msg);
		}
		frontier_visuals_publisher_->publish(displayed_clusters_msg);
	}

	void calculateCentroids()
	{
		cluster_centroids_.clear();
		cluster_gains_.clear();
		std::vector<uint32_t> filtered_sizes;

		for (size_t i = 0; i < frontier_clusters_.size(); i++)
		{
			const auto& cluster = frontier_clusters_[i];
			if (cluster.empty()) { continue; }
			
			double weights_sum = 0;
			double sum_x = 0, sum_y = 0;
			for (const auto& cell : cluster)
			{
				uint32_t row = std::get<0>(cell);
				uint32_t column = std::get<1>(cell);
				double x = buffer_origin_x_+ (column + 0.5) * buffer_resolution_;
				double y = buffer_origin_y_ + (row + 0.5) * buffer_resolution_;

				int8_t cell_cost = costmap_buffer_[row*buffer_width_+column]; 
				double cell_weight = 1.0 + (frontier_cell_detection_threshold_ - cell_cost);

				sum_x += cell_weight*x;
				sum_y += cell_weight*y;
				weights_sum += cell_weight;
			}
			geometry_msgs::msg::Point centroid;
			centroid.x = sum_x / weights_sum;
			centroid.y = sum_y / weights_sum;
			centroid.z = 0.0;
			
			// Checking if centroid is reachable
			long int centroid_row = static_cast<long int>( std::floor((centroid.y - buffer_origin_y_) / buffer_resolution_) );
			long int centroid_column = static_cast<long int>( std::floor((centroid.x - buffer_origin_x_) / buffer_resolution_) );

			if (centroid_row < 0 || centroid_column < 0 ||
			    centroid_row >= (long int)buffer_height_ ||
			    centroid_column >= (long int)buffer_width_) { continue; }
			// make sure that surrounding cells of the centroid doesn't have lethal cells
			int32_t radius_cells = std::ceil(robot_clearance_radius_ / buffer_resolution_);
			if(hasNearbyLethalCell(centroid_row, centroid_column, costmap_buffer_, buffer_width_, buffer_height_, radius_cells))
			{
				continue;
			}
			

			// Info-gain filter: drop clusters with almost nothing unknown behind them
			const double gain = computeInfoGain(centroid);
			if (gain < min_info_gain_cells_)
			{
				// Big clusters are rarely noise: flag them, it is likely a real frontier
				// whose centroid sits too far from its unknown edge
				if (cluster.size() >= 2 * min_frontier_size_)
				{
					RCLCPP_WARN(this->get_logger(),
						"Large frontier (%zu cells) rejected for low info gain (%.0f) at (%.2f, %.2f)",
						cluster.size(), gain, centroid.x, centroid.y);
				}
				continue;
			}

			cluster_centroids_.push_back(centroid);
			cluster_gains_.push_back(gain);
			filtered_sizes.push_back(cluster_sizes_[i]);
		}
		cluster_sizes_ = filtered_sizes;
	}

	void renderCentroids()
	{
		double costmap_resolution = buffer_resolution_;

		visualization_msgs::msg::Marker centroid_marker;
		centroid_marker.header.frame_id = buffer_frame_id_;
		centroid_marker.header.stamp = this->now();
		centroid_marker.ns = "frontier_centroids";
		centroid_marker.id = 0;
		centroid_marker.type = visualization_msgs::msg::Marker::SPHERE_LIST;
		centroid_marker.action = visualization_msgs::msg::Marker::ADD;

		centroid_marker.scale.x = costmap_resolution * 4.0;
		centroid_marker.scale.y = costmap_resolution * 4.0;
		centroid_marker.scale.z = costmap_resolution * 4.0;

		centroid_marker.color.r = 0.0f;
		centroid_marker.color.g = 1.0f;
		centroid_marker.color.b = 0.0f;
		centroid_marker.color.a = 1.0f;

		for (const auto& tf : tracked_frontiers_)
		{
			if (!tf.confirmed) { continue; }
			centroid_marker.points.push_back(tf.centroid);
		}
		centroid_visuals_publisher_->publish(centroid_marker);
	}

	void updateFrontierTracker()
	{
    	std::vector<bool> matched_tracked(tracked_frontiers_.size(), false);
    	std::vector<bool> consumed_new(cluster_centroids_.size(), false);

    	for (size_t i = 0; i < cluster_centroids_.size(); i++)
    	{
    	    double best_distance = frontier_match_distance_;
    	    int best_j = -1;

    	    for (size_t j = 0; j < tracked_frontiers_.size(); j++)
    	    {
    	        if (matched_tracked[j]) { continue; }

    	        double dx = cluster_centroids_[i].x - tracked_frontiers_[j].centroid.x;
    	        double dy = cluster_centroids_[i].y - tracked_frontiers_[j].centroid.y;
    	        double distance = std::sqrt(dx*dx + dy*dy);

    	        if (distance < best_distance)
    	        {
    	            best_distance = distance;
    	            best_j = static_cast<int>(j);
    	        }
    	    }

    	    if (best_j >= 0)
    	    {
    	        TrackedFrontier& track = tracked_frontiers_[best_j];
    	        track.centroid = cluster_centroids_[i];
    	        track.size = cluster_sizes_[i];
    	        track.info_gain = cluster_gains_[i];
    	        track.observation_count++;
    	        track.missed_count = 0;
    	        if (track.observation_count >= min_observations_to_confirm_)
    	        {
    	            track.confirmed = true;
    	        }
    	        matched_tracked[best_j] = true;
    	        consumed_new[i] = true;
    	    }
    	}

    	for (size_t j = 0; j < tracked_frontiers_.size(); j++)
    	{
    	    if (!matched_tracked[j])
    	    {
    	        tracked_frontiers_[j].missed_count++;
    	    }
    	}

    	tracked_frontiers_.erase(
    	    std::remove_if(tracked_frontiers_.begin(), tracked_frontiers_.end(),
    	        [this](const TrackedFrontier& tf) {
    	            return tf.missed_count > max_missed_cycles_;
    	        }),
    	    tracked_frontiers_.end());

    	for (size_t i = 0; i < cluster_centroids_.size(); i++)
    	{
    	    if (consumed_new[i]) { continue; }
		
    	    TrackedFrontier track;
    	    track.id = next_frontier_id_++;
    	    track.centroid = cluster_centroids_[i];
    	    track.size = cluster_sizes_[i];
    	    track.info_gain = cluster_gains_[i];
    	    track.observation_count = 1;
    	    track.missed_count = 0;
    	    track.confirmed = false;
    	    tracked_frontiers_.push_back(track);
    	}

		if (tracked_frontiers_.size() > static_cast<size_t>(max_tracked_frontiers_))
		{
			std::sort(tracked_frontiers_.begin(), tracked_frontiers_.end(),
				[](const TrackedFrontier& a, const TrackedFrontier& b) {
					return a.size > b.size;
				});
			tracked_frontiers_.resize(max_tracked_frontiers_);
		}
	}

	// Unknown cells reachable from a frontier. A doorway into an unmapped
	// room scores high; the unseen side of a box scores low, because its
	// rays hit the box's other, already-mapped sides almost at once.
	double computeInfoGain(const geometry_msgs::msg::Point &c) const
	{
		if (buffer_width_ == 0 || buffer_resolution_ <= 0.0) { return 0.0; }

		if (gain_stamp_.size() != costmap_buffer_.size()) { gain_stamp_.assign(costmap_buffer_.size(), 0); }
		++gain_epoch_;

		const int steps = static_cast<int>(info_gain_ray_range_ / buffer_resolution_);
		size_t unknown = 0;

		for (int k = 0; k < info_gain_num_rays_; k++)
		{
			const double angle = 2.0 * M_PI * k / info_gain_num_rays_;
			const double dx = std::cos(angle) * buffer_resolution_;
			const double dy = std::sin(angle) * buffer_resolution_;

			bool entered_unknown = false;
			for (int s = 1; s <= steps; s++)
			{
				const long col = static_cast<long>(std::floor((c.x + s * dx - buffer_origin_x_) / buffer_resolution_));
				const long row = static_cast<long>(std::floor((c.y + s * dy - buffer_origin_y_) / buffer_resolution_));
				if (row < 0 || col < 0 ||
					row >= static_cast<long>(buffer_height_) ||
					col >= static_cast<long>(buffer_width_)) { break; }

				const size_t idx = static_cast<size_t>(row) * buffer_width_ + col;
				const int8_t cost = costmap_buffer_[idx];
				if (cost == -1) {
					entered_unknown = true;
					if (gain_stamp_[idx] != gain_epoch_) { gain_stamp_[idx] = gain_epoch_; unknown++; }
					continue;
				}
				if (cost >= lethal_cost_threshold_) { break; }   // wall or inflation
				if (entered_unknown) { break; }                  // left this frontier's unknown region
				if (s > max_free_lead_cells_) { break; }         // no unknown close to this frontier
			}
		}
		return static_cast<double>(unknown);
	}

	void publishFrontierData()
	{
		auto centroids_msg = geometry_msgs::msg::PoseArray();
    	centroids_msg.header.stamp = this->now();
    	centroids_msg.header.frame_id = buffer_frame_id_;

		std::vector<uint32_t> confirmed_sizes;
		std::vector<double> info_gains;
		for (const auto& tf : tracked_frontiers_)
		{
			if (!tf.confirmed) { continue; }

			geometry_msgs::msg::Pose p;
			p.position = tf.centroid;
			p.position.z = 0.0;
			p.orientation.w = 1.0;
			centroids_msg.poses.push_back(p);

			confirmed_sizes.push_back(tf.size);
			info_gains.push_back(tf.info_gain);
		}

		auto frontier_data_msg = diffrobot_interfaces::msg::FrontierData();
		frontier_data_msg.centroids = centroids_msg;
		frontier_data_msg.cluster_sizes = confirmed_sizes;
		frontier_data_msg.info_gains = info_gains;
		frontier_data_publisher_->publish(frontier_data_msg);
	}

	void callbackActiveFrontier(const diffrobot_interfaces::msg::ActiveFrontier::SharedPtr msg)
	{
		if (msg_loss_.drop("active_frontier", msg->robot_id, this->now().seconds(),
		                   message_loss::stampKey(msg->header.stamp))) { return; }
		claims_.update(*msg, this->now());   // all robots, own included (needed for priority)
		if (msg->robot_id == my_robot_id_) { return; }

		// An empty frame means that robot has no target any more.
		if (msg->header.frame_id.empty()) {
			other_claims_.erase(msg->robot_id);
			return;
		}
		other_claims_[msg->robot_id] = {msg->frontier_centroid, this->now()};
	}

	// True if another robot is heading to this frontier. Claims not refreshed
	// within claim_timeout are dropped (that robot stopped or disappeared).
	bool isClaimedByOther(const geometry_msgs::msg::Point &p)
	{
		const rclcpp::Time now = this->now();
		const double tolerance = buffer_resolution_ * claim_tolerance_cells_;

		for (auto it = other_claims_.begin(); it != other_claims_.end(); )
		{
			if ((now - it->second.last_seen).seconds() > claim_timeout_) {
				it = other_claims_.erase(it);
				continue;
			}
			if (std::fabs(p.x - it->second.point.x) <= tolerance &&
			    std::fabs(p.y - it->second.point.y) <= tolerance) {
				return true;
			}
			++it;
		}
		return false;
	}

	void updateScanMode(double robot_x, double robot_y)
	{
		// Only frontiers this robot could actually get count. A frontier another
		// robot is already heading to must not hold this robot in local mode.
		const rclcpp::Time now = this->now();
		claims_.prune(now);
		claim_field_.refresh(claims_, gridView(), now);

		size_t available_count = 0;
		for (const auto& tf : tracked_frontiers_)
		{
			if (isAvailable(tf)) { available_count++; }
		}

	    if (scan_mode_ == ScanMode::Local)
	    {
	        if (available_count == 0)
	        {
	            scan_mode_ = ScanMode::Global;
				need_full_rescan_ = true;
	            RCLCPP_INFO(this->get_logger(),
	                "\n\033[35m No unclaimed frontiers in local window — switching to GLOBAL scan \033[0m");
	        }
	        return;
	    }

	    for (const auto& tf : tracked_frontiers_)
	    {
			// Same rule going back: a claimed frontier nearby is no reason to
			// return to local mode, or the robot would flip between modes.
			if (!isAvailable(tf)) { continue; }
	        double dx = robot_x - tf.centroid.x;
	        double dy = robot_y - tf.centroid.y;
	        if (std::sqrt(dx*dx + dy*dy) <= (local_processing_range_ / 2.0))
	        {
	            scan_mode_ = ScanMode::Local;
	            need_full_rescan_ = true;
	            RCLCPP_INFO(this->get_logger(),
	                "\n\033[36m Target within local range — switching back to LOCAL \033[0m");
	            return;
	        }
	    }
	}

	// Confirmed, not another robot's exact target, and not deep inside the
	// area of a claim this robot yields to.
	bool isAvailable(const TrackedFrontier& tf)
	{
		if (!tf.confirmed) { return false; }
		if (burgard_) { return true; }
		if (isClaimedByOther(tf.centroid)) { return false; }
		if (claim_field_.yielded().empty()) { return true; }
		return claim_field_.weight(gridView(), tf.centroid) < scan_mode_yield_weight_;
	}

	claim_coord::GridView gridView() const
	{
		claim_coord::GridView g;
		g.data = &costmap_buffer_;
		g.width = buffer_width_;
		g.height = buffer_height_;
		g.origin_x = buffer_origin_x_;
		g.origin_y = buffer_origin_y_;
		g.resolution = buffer_resolution_;
		return g;
	}

	void callbackBoundary(const geometry_msgs::msg::PolygonStamped::SharedPtr msg)
	{
	    if (msg->polygon.points.size() < 2) { return; }
	    boundary_min_x_ = msg->polygon.points[0].x;
	    boundary_min_y_ = msg->polygon.points[0].y;
	    boundary_max_x_ = msg->polygon.points[1].x;
	    boundary_max_y_ = msg->polygon.points[1].y;
	    boundary_received_ = true;
	    need_full_rescan_ = true; // re-filter with new boundary
	    RCLCPP_INFO(this->get_logger(),
	        "\n\033[32m Exploration boundary received: (%.2f, %.2f) -> (%.2f, %.2f) \033[0m",
	        boundary_min_x_, boundary_min_y_, boundary_max_x_, boundary_max_y_);
	}

	rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr globalcostmap_subscriber_;
	rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr frontier_visuals_publisher_;
	rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr centroid_visuals_publisher_;
	rclcpp::Publisher<diffrobot_interfaces::msg::FrontierData>::SharedPtr frontier_data_publisher_;
	rclcpp::Subscription<map_msgs::msg::OccupancyGridUpdate>::SharedPtr globalcostmap_update_subscriber_;

	std::set<std::tuple<uint32_t, uint32_t>> frontier_cells_;
	std::vector<std::vector<std::tuple<uint32_t, uint32_t>>> frontier_clusters_;
	std::vector<geometry_msgs::msg::Point> cluster_centroids_;
	std::vector<uint32_t> cluster_sizes_;

	int frontier_cell_detection_threshold_;
	uint32_t map_edge_margin_;
	long unsigned int min_frontier_size_;
	double local_processing_range_;

	int lethal_cost_threshold_;
	int clearance_check_radius_cells_;
	bool use_eight_connected_;
	int min_unknown_neighbors_;
	
    tf2_ros::Buffer::SharedPtr tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

	std::vector<int8_t> costmap_buffer_;
	uint32_t buffer_width_ = 0;
	uint32_t buffer_height_ = 0;
	double buffer_origin_x_ = 0.0;
	double buffer_origin_y_ = 0.0;
	double buffer_resolution_ = 0.0;
	std::string buffer_frame_id_;

	// start-up fallback: request the full costmap if the topic never delivered it
	rclcpp::Client<nav2_msgs::srv::GetCostmap>::SharedPtr costmap_client_;
	rclcpp::TimerBase::SharedPtr costmap_request_timer_;
	std::string costmap_service_name_;
	bool costmap_request_pending_ = false;
	std::chrono::steady_clock::time_point costmap_request_sent_;

	bool need_full_rescan_ = true;
	bool dirty_valid_ = false;
	uint32_t dirty_min_row_ = 0, dirty_max_row_ = 0;
	uint32_t dirty_min_col_ = 0, dirty_max_col_ = 0;

	enum class ScanMode { Local, Global };
	ScanMode scan_mode_ = ScanMode::Local;
	rclcpp::TimerBase::SharedPtr processing_timer_;

	// Exploration boundary
	rclcpp::Subscription<geometry_msgs::msg::PolygonStamped>::SharedPtr boundary_subscriber_;
	bool use_bounding_rectangle_ = false;
	bool boundary_received_ = false;
	double boundary_min_x_ = 0.0, boundary_max_x_ = 0.0;
	double boundary_min_y_ = 0.0, boundary_max_y_ = 0.0;

	double robot_clearance_radius_;

	// for the Tracked frontiers
	// --------------------------------
	std::vector<TrackedFrontier> tracked_frontiers_;
	int next_frontier_id_ = 0;

	double frontier_match_distance_;
	int min_observations_to_confirm_;
	int max_missed_cycles_;
	int max_tracked_frontiers_;
	//----------------------------------

	// Frontiers other robots are heading to, by robot id
	struct Claim
	{
		geometry_msgs::msg::Point point;
		rclcpp::Time last_seen;
	};
	std::map<std::string, Claim> other_claims_;
	rclcpp::Subscription<diffrobot_interfaces::msg::ActiveFrontier>::SharedPtr active_frontier_subscriber_;
	std::string my_robot_id_;
	double claim_tolerance_cells_;
	double claim_timeout_;

	int info_gain_num_rays_;
	double info_gain_ray_range_;
	mutable std::vector<uint32_t> gain_stamp_;   // per-cell "already counted" marker
	mutable uint32_t gain_epoch_ = 0;            // changes every call, so no clearing needed

	double min_info_gain_cells_;
	int max_free_lead_cells_;
	std::vector<double> cluster_gains_;          // parallel to cluster_centroids_

	// claim regions (scan-mode decision)
	claim_coord::ClaimTracker claims_;
	claim_coord::ClaimPenaltyField claim_field_;
	double scan_mode_yield_weight_;

	// Burgard baseline and message loss (both off by default)
	bool burgard_ = false;
	message_loss::Filter msg_loss_;
	rclcpp::TimerBase::SharedPtr msg_loss_timer_;
};
 
int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<FrontierDetectionNode>(); 
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}