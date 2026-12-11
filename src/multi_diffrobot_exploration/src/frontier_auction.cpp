#include "rclcpp/rclcpp.hpp"
#include "diffrobot_interfaces/msg/auction_data.hpp"
#include "diffrobot_interfaces/msg/peer_heartbeat.hpp"
#include "diffrobot_interfaces/msg/frontier_bid.hpp"
#include "diffrobot_interfaces/msg/active_frontier.hpp"
#include "diffrobot_interfaces/msg/burgard_bid.hpp"
#include "diffrobot_interfaces/msg/frontier_costs.hpp"
#include "geometry_msgs/msg/pose_array.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/point.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "std_msgs/msg/color_rgba.hpp"
#include "nav_msgs/msg/occupancy_grid.hpp"
#include "map_msgs/msg/occupancy_grid_update.hpp"
#include "claim_coordination.hpp"
#include "auction_rounds.hpp"
#include "burgard_assignment.hpp"
#include "message_loss_ros.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>

using namespace std::chrono_literals;
using namespace std::placeholders;

class FrontierAuctionNode : public rclcpp::Node 
{
public:
    FrontierAuctionNode() : Node("frontier_auction"), 
	current_round_id_(0),
	bid_placed_(false),
	participated_rounds_counter_(0),
	auction_active_(true),
	empty_frontier_count_(0),
	missing_bid_rounds_(0)
    {
		this->declare_parameter("multi_robot_aware", false);
		this->declare_parameter("map_resolution", 0.05);
		this->declare_parameter("missed_rounds_threshold", 2);   // rounds with missing bids before evaluating anyway
		this->declare_parameter("global_blacklist_checking_tolerance", 5.0);
		this->declare_parameter("local_blacklist_checking_tolerance", 30.0);
		this->declare_parameter("same_centroid_checking_tolerance", 30.0);
		this->declare_parameter("auction_blacklist_timeout", 60.0);
		this->declare_parameter("robot_proximity_tolerance", 20.0);
		this->declare_parameter("global_costmap_topic", "global_costmap/costmap");
		this->declare_parameter("los_blocking_threshold", 75.0);
		is_multirobot_aware_ = this->get_parameter("multi_robot_aware").as_bool();
        map_resolution_ = this->get_parameter("map_resolution").as_double();
		missed_rounds_threshold_ = this->get_parameter("missed_rounds_threshold").as_int();
		global_blacklist_checking_tolerance_  = this->get_parameter("global_blacklist_checking_tolerance").as_double();
		local_blacklist_checking_tolerance_ = this->get_parameter("local_blacklist_checking_tolerance").as_double();
		same_centroid_checking_tolerance_ = this->get_parameter("same_centroid_checking_tolerance").as_double();
		auction_blacklist_timeout_ = this->get_parameter("auction_blacklist_timeout").as_double();
		robot_proximity_tolerance_ = this->get_parameter("robot_proximity_tolerance").as_double();
		std::string map_topic = this->get_parameter("global_costmap_topic").as_string();
		los_blocking_threshold_ = this->get_parameter("los_blocking_threshold").as_double();
		
		this->declare_parameter("active_frontier_broadcast_period", 1.0);
		active_frontier_broadcast_period_ = this->get_parameter("active_frontier_broadcast_period").as_double();

		this->declare_parameter("proximity_closer_ratio", 1.2);      // other robot must be 1.2x closer
		this->declare_parameter("proximity_min_gap", 0.10);          // metres; pose-noise floor
		this->declare_parameter("max_consecutive_suppressions", 3);
		proximity_closer_ratio_      = this->get_parameter("proximity_closer_ratio").as_double();
		proximity_min_gap_           = this->get_parameter("proximity_min_gap").as_double();
		max_consecutive_suppressions_ = this->get_parameter("max_consecutive_suppressions").as_int();

		// Same-round claim deferral: if two robots win frontiers in the same
		// area in the same round, only the one with priority goes. The other
		// sits out one round; by the next round the winner's /active_frontier
		// claim exists and frontier_selection's claim penalty steers it away.
		this->declare_parameter("enable_claim_deferral", true);
		this->declare_parameter("claim_conflict_radius", 3.5);     // m, geodesic
		this->declare_parameter("max_consecutive_deferrals", 4);
		this->declare_parameter("deferral_hold_sec", 3.0);         // skip the deferred frontier this long
		this->declare_parameter("claim_timeout", 3.0);
		this->declare_parameter("claim_priority_epsilon", 0.5);
		this->declare_parameter("claim_passable_cost", 85);
		this->declare_parameter("claim_stop_at_doorways", true);
		this->declare_parameter("claim_doorway_max_width", 0.7);
		this->declare_parameter("claim_doorway_min_depth", 0.5);
		this->declare_parameter("claim_linger_sec", 3.0);
		this->declare_parameter("claim_unknown_cost", 0.0);
		enable_claim_deferral_     = this->get_parameter("enable_claim_deferral").as_bool();
		claim_conflict_radius_     = this->get_parameter("claim_conflict_radius").as_double();
		max_consecutive_deferrals_ = this->get_parameter("max_consecutive_deferrals").as_int();
		deferral_hold_sec_         = this->get_parameter("deferral_hold_sec").as_double();
		conflict_region_params_.inner_radius      = claim_conflict_radius_;
		conflict_region_params_.outer_radius      = claim_conflict_radius_;
		conflict_region_params_.passable_cost     = static_cast<int>(this->get_parameter("claim_passable_cost").as_int());
		conflict_region_params_.stop_at_doorways  = this->get_parameter("claim_stop_at_doorways").as_bool();
		conflict_region_params_.doorway_max_width = this->get_parameter("claim_doorway_max_width").as_double();
		conflict_region_params_.doorway_min_depth = this->get_parameter("claim_doorway_min_depth").as_double();
		conflict_region_params_.unknown_cost      = this->get_parameter("claim_unknown_cost").as_double();

		// Decentralised rounds. Every robot
		// derives the round from the shared clock; see auction_rounds.hpp.
		this->declare_parameter("round_period", 2.0);
		this->declare_parameter("bid_window", 0.8);
		this->declare_parameter("round_guard", 0.2);
		this->declare_parameter("join_delay_rounds", 1);
		this->declare_parameter("heartbeat_period", 0.5);
		this->declare_parameter("heartbeat_timeout", 3.0);
		this->declare_parameter("expected_robots", 0);
		this->declare_parameter("startup_grace_sec", 10.0);
		this->declare_parameter("empty_rounds_to_finish", 2);
		this->declare_parameter("round_tick_period", 0.05);
		round_params_.round_period      = this->get_parameter("round_period").as_double();
		round_params_.bid_window        = this->get_parameter("bid_window").as_double();
		round_params_.guard             = this->get_parameter("round_guard").as_double();
		round_params_.join_delay_rounds = static_cast<int>(this->get_parameter("join_delay_rounds").as_int());
		round_params_.heartbeat_timeout = this->get_parameter("heartbeat_timeout").as_double();
		round_params_.expected_robots   = static_cast<int>(this->get_parameter("expected_robots").as_int());
		round_params_.startup_grace     = this->get_parameter("startup_grace_sec").as_double();
		empty_rounds_to_finish_         = static_cast<int>(this->get_parameter("empty_rounds_to_finish").as_int());
		const double heartbeat_period   = this->get_parameter("heartbeat_period").as_double();
		const double round_tick_period  = this->get_parameter("round_tick_period").as_double();
		if (round_params_.round_period <= 0.0 || round_params_.bid_window <= 0.0 || round_params_.guard < 0.0 ||
		    round_params_.bid_window + round_params_.guard >= round_params_.round_period)
		{
			RCLCPP_ERROR(this->get_logger(), "Need 0 < bid_window, 0 <= round_guard and bid_window + round_guard < round_period");
			throw std::runtime_error("Invalid round parameters");
		}

		last_published_frontier_.header.frame_id = "";

		auction_data_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::AuctionData>(
											"auction_data", 10, std::bind(&FrontierAuctionNode::callbackAuctionData, this, _1));
		best_frontier_publisher_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("best_frontier", 10);
		auction_bid_publisher_ = this->create_publisher<diffrobot_interfaces::msg::FrontierBid>("/frontier_bids", 10);
		auction_bid_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::FrontierBid>(
											"/frontier_bids", 10, std::bind(&FrontierAuctionNode::callbackFrontierBids, this, _1));
		frontier_blacklist_subscriber_ = this->create_subscription<geometry_msgs::msg::PolygonStamped>(
											"frontier_blacklist", 10, std::bind(&FrontierAuctionNode::callbackBlacklist, this, _1));
		auction_blacklist_visuals_publisher_ = this->create_publisher<visualization_msgs::msg::Marker>("local_blacklist", 10);
		auction_blacklist_cleanup_timer_ = this->create_wall_timer(5s, std::bind(&FrontierAuctionNode::cleanupAuctionBlacklist, this));
		auto costmap_qos = rclcpp::QoS(1).transient_local().reliable();
		global_costmap_subscriber_ = this->create_subscription<nav_msgs::msg::OccupancyGrid>(
		                            map_topic, costmap_qos,
		                            std::bind(&FrontierAuctionNode::callbackGlobalCostmap, this, _1));
		active_frontier_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::ActiveFrontier>(
											"/active_frontier", 10, std::bind(&FrontierAuctionNode::callbackActiveFrontier, this, _1));
		// Incremental costmap updates for the deferral BFS (the line-of-sight
		// check uses latest_global_costmap_).
		global_costmap_update_subscriber_ = this->create_subscription<map_msgs::msg::OccupancyGridUpdate>(
		                            map_topic + "_updates", rclcpp::QoS(20).reliable(),
		                            [this](const map_msgs::msg::OccupancyGridUpdate::SharedPtr msg) { claim_costmap_.applyUpdate(*msg); });
		bid_republish_timer_ = this->create_wall_timer(200ms, std::bind(&FrontierAuctionNode::republishBidTick, this));
		
		my_id_ = this->get_namespace();
    	if (!my_id_.empty() && my_id_[0] == '/') { my_id_ = my_id_.substr(1); }
		claims_.configure(my_id_,
		                  this->get_parameter("claim_timeout").as_double(),
		                  this->get_parameter("claim_priority_epsilon").as_double());
		claims_.setLinger(this->get_parameter("claim_linger_sec").as_double());

		rounds_.configure(my_id_, round_params_);
		heartbeat_publisher_ = this->create_publisher<diffrobot_interfaces::msg::PeerHeartbeat>("/peer_heartbeat", 10);
		heartbeat_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::PeerHeartbeat>(
											"/peer_heartbeat", 10, std::bind(&FrontierAuctionNode::callbackPeerHeartbeat, this, _1));
		// Both timers run on the node clock (sim time), the same clock the
		// rounds are derived from: they pause and speed up with the simulation.
		round_timer_ = rclcpp::create_timer(this, this->get_clock(),
		                                    rclcpp::Duration::from_seconds(round_tick_period),
		                                    std::bind(&FrontierAuctionNode::tickRounds, this));
		heartbeat_timer_ = rclcpp::create_timer(this, this->get_clock(),
		                                        rclcpp::Duration::from_seconds(heartbeat_period),
		                                        std::bind(&FrontierAuctionNode::publishHeartbeat, this));

		// Burgard baseline (off by default): same rounds, heartbeats and end of
		// exploration; bidding and evaluation replaced by burgard_assignment.hpp.
		this->declare_parameter("coordination_method", std::string("claims"));
		this->declare_parameter("burgard_beta", 1.0);
		this->declare_parameter("burgard_sensor_range", 12.0);
		this->declare_parameter("burgard_reassign_period", 10.0);
		this->declare_parameter("burgard_match_distance", 1.0);
		const std::string method = this->get_parameter("coordination_method").as_string();
		if (method != "claims" && method != "burgard" && method != "burgard_ig") { throw std::runtime_error("coordination_method must be 'claims', 'burgard' or 'burgard_ig'"); }
		burgard_ = (method == "burgard" || method == "burgard_ig");
		burgard_params_.use_scores = (method == "burgard_ig");   // hybrid: Burgard's assignment, our utility
		if (burgard_ && !is_multirobot_aware_) { throw std::runtime_error("coordination_method " + method + " needs multi_robot_aware: true"); }
		burgard_params_.beta           = this->get_parameter("burgard_beta").as_double();
		burgard_params_.max_range      = this->get_parameter("burgard_sensor_range").as_double();
		burgard_params_.match_distance = this->get_parameter("burgard_match_distance").as_double();
		burgard_reassign_period_       = this->get_parameter("burgard_reassign_period").as_double();
		if (burgard_)
		{
			frontier_costs_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::FrontierCosts>(
				"frontier_costs", 10, [this](const diffrobot_interfaces::msg::FrontierCosts::SharedPtr m) { latest_costs_ = *m; have_costs_ = true; });
			burgard_bid_publisher_ = this->create_publisher<diffrobot_interfaces::msg::BurgardBid>("/burgard_bids", 10);
			burgard_bid_subscriber_ = this->create_subscription<diffrobot_interfaces::msg::BurgardBid>(
				"/burgard_bids", 10, std::bind(&FrontierAuctionNode::callbackBurgardBid, this, _1));
			if (burgard_params_.use_scores)
				RCLCPP_WARN(this->get_logger(), "coordination_method: burgard_ig (our score x remaining fraction, floor %.0e; sensor range %.1f m, reassign every %.1f s, match %.2f m)",
				            burgard_params_.score_floor, burgard_params_.max_range, burgard_reassign_period_, burgard_params_.match_distance);
			else
				RCLCPP_WARN(this->get_logger(), "coordination_method: burgard (beta %.3f, sensor range %.1f m, reassign every %.1f s, match %.2f m)",
				            burgard_params_.beta, burgard_params_.max_range, burgard_reassign_period_, burgard_params_.match_distance);
		}

		// Simulated message loss (off by default), see message_loss.hpp.
		msg_loss_ = message_loss::makeFilter(*this, my_id_);
		msg_loss_timer_ = message_loss::makeReportTimer(*this, msg_loss_);

		RCLCPP_INFO(this->get_logger(), "\nFrontier Auction Node has been started.");
    }

private:
	struct FrontierBidCompare
	{
		bool operator()(
			const diffrobot_interfaces::msg::FrontierBid& a,
			const diffrobot_interfaces::msg::FrontierBid& b) const
		{
			if (a.round_id != b.round_id) return a.round_id < b.round_id;
			return a.robot_id < b.robot_id;
		}
	};
	std::set<diffrobot_interfaces::msg::FrontierBid, FrontierBidCompare> bids_buffer_;

	void callbackAuctionData(const diffrobot_interfaces::msg::AuctionData::SharedPtr auction_data)
	{
		sorted_frontier_candidates_ = auction_data->sorted_frontiers;
		sorted_frontier_scores_ = auction_data->sorted_frontier_scores;
		current_robot_position_ = auction_data->robot_position;
		have_auction_data_ = true;
		// Ready = can bid. Peers start expecting this robot's bids only after
		// it has announced itself for a full round (see auction_rounds.hpp).
		// Also when uncoordinated: the heartbeat then reports participating
		// true -> false at the end, so the finish is detected the same way for
		// every method. Uncoordinated robots never bid (tickRounds abstains).
		if (auction_active_ && !rounds_.ready()) { rounds_.setReady(this->now().seconds()); }

		if(!is_multirobot_aware_)
		{
			auto result = selectFirstFrontier(sorted_frontier_candidates_);
			auto best_frontier = result.second;
			if(best_frontier.header.frame_id.empty()) return;

			// Check if frontier has changed
			if(!last_published_frontier_.header.frame_id.empty())
			{
				double x_diff = best_frontier.pose.position.x - last_published_frontier_.pose.position.x;
				double y_diff = best_frontier.pose.position.y - last_published_frontier_.pose.position.y;
				double dist = std::sqrt(x_diff*x_diff + y_diff*y_diff);
				if(dist < 0.1) {
					return; // same frontier, do nothing
				}
			}
			publishSelectedFrontier(best_frontier);
			last_published_frontier_ = best_frontier;
		}
	}
	std::pair<size_t, geometry_msgs::msg::PoseStamped> selectFirstFrontier(const geometry_msgs::msg::PoseArray& sorted_frontiers)
	{
		pruneDeferred();
		size_t index = 0;
		while(index < sorted_frontiers.poses.size() && 
			 (isGloballyBlacklisted(sorted_frontiers.poses[index]) || isLocallyBlacklisted(sorted_frontiers.poses[index]) ||
			  isDeferred(sorted_frontiers.poses[index])))
		{
			index++;
		}
		if(index == sorted_frontiers.poses.size())
		{
			// all frontiers blacklisted or no more frontiers
			return std::make_pair(index, geometry_msgs::msg::PoseStamped());
		}
		auto best_frontier_msg = geometry_msgs::msg::PoseStamped();
		best_frontier_msg.header = sorted_frontiers.header;
		best_frontier_msg.pose = sorted_frontiers.poses[index];
		return std::make_pair(index, best_frontier_msg);
	}

	void publishSelectedFrontier(geometry_msgs::msg::PoseStamped selected_frontier)
	{
		consecutive_suppressions_ = 0;
		consecutive_deferrals_ = 0;
		best_frontier_publisher_->publish(selected_frontier);
	}


	//------------------------
	// DECENTRALISED ROUNDS
	//------------------------
	// Runs every round_tick_period on the node clock.
	void tickRounds()
	{
		const double now_s = this->now().seconds();
		const auto res = rounds_.tick(now_s);

		for (const auto& id : res.peers_lost)
		{
			RCLCPP_WARN(this->get_logger(), "\033[31m Robot '%s' heartbeat timed out — no longer expecting its bids \033[0m", id.c_str());
		}
		if (res.started_participating)
		{
			RCLCPP_INFO(this->get_logger(), "\n\033[34m Joining the auction from round %lu (%zu robot(s) ready) \033[0m",
			            static_cast<unsigned long>(rounds_.fromRound()), rounds_.readyRobots());
			publishHeartbeat();
		}
		if (res.dropped_round)
		{
			RCLCPP_WARN(this->get_logger(),
				"\n\033[31m Round %lu ended before it was evaluated (node stalled?) — skipping it \033[0m",
				static_cast<unsigned long>(res.dropped_round_id));
		}
		if (res.new_round) { onNewRound(res.round); }
		if (res.abstained)
		{
			RCLCPP_WARN(this->get_logger(), "\nMissed the bid window of round %lu — sitting it out",
			            static_cast<unsigned long>(res.round));
			publishHeartbeat();
		}

		if (!is_multirobot_aware_ || !auction_active_)
		{
			// Exploration just ended this tick: close the round cleanly.
			if (res.action == auction_rounds::Action::StartBidding) { rounds_.abstain(); }
			return;
		}

		switch (res.action)
		{
			case auction_rounds::Action::StartBidding:
				if (burgard_) { startBiddingBurgard(res.round); }
				else { startBidding(res.round); }
				break;
			case auction_rounds::Action::Evaluate:
				RCLCPP_INFO(this->get_logger(), "\n\033[35m EVALUATING round %lu (%s) \033[0m",
				            static_cast<unsigned long>(res.round), res.closed_early ? "all bids in" : "deadline");
				if (burgard_) { evaluateBurgard(res.expected, res.missing); }
				else { evaluateBids(res.expected, res.missing); }
				break;
			case auction_rounds::Action::None:
				break;
		}
	}

	// Once per round: drop old bids and detect the end of exploration.
	void onNewRound(uint64_t round)
	{
		bid_placed_ = false;   // also stops republishing last round's bid
		for (auto it = burgard_bids_.begin(); it != burgard_bids_.end(); )
		{
			if (it->second.round_id < round) { it = burgard_bids_.erase(it); }
			else { ++it; }
		}
		for (auto it = bids_buffer_.begin(); it != bids_buffer_.end(); )
		{
			if (it->round_id < round) { it = bids_buffer_.erase(it); }
			else { ++it; }
		}

		if (!auction_active_ || !have_auction_data_) { return; }
		if (sorted_frontier_candidates_.poses.empty())
		{
			if (++empty_frontier_count_ >= empty_rounds_to_finish_)
			{
				RCLCPP_INFO(this->get_logger(), "\nNo frontiers for %d rounds; stopping auctions", empty_frontier_count_);
				geometry_msgs::msg::PoseStamped empty_pose;
				empty_pose.header.frame_id = "";
				empty_pose.header.stamp = rclcpp::Time(0);
				publishSelectedFrontier(empty_pose);
				auction_active_ = false;
				rounds_.setFinished();
				publishHeartbeat();   // peers stop waiting for this robot right away
				RCLCPP_INFO(this->get_logger(), "\n\033[31m Auction inactive: Stopped Participating \033[0m"); // red text
			}
		}
		else
		{
			empty_frontier_count_ = 0;
		}
	}

	void startBidding(uint64_t round)
	{
		if (sorted_frontier_scores_.empty())
		{
			RCLCPP_WARN(this->get_logger(),
				"\nNo frontier scores at start of round %lu — sitting out this round", static_cast<unsigned long>(round));
			rounds_.abstain();
			publishHeartbeat();
			return;
		}
		participated_rounds_counter_++;
		// snapshot at the moment the round starts
		round_sorted_frontiers_ = sorted_frontier_candidates_;
		round_sorted_scores_ = sorted_frontier_scores_;
		round_robot_position_ = current_robot_position_;
		current_round_id_ = static_cast<uint32_t>(round);

		RCLCPP_INFO(this->get_logger(), "\n\033[34m BIDDING: starting auction round %u \033[0m", current_round_id_);
		bidOnFrontier();
		if (bid_placed_) { rounds_.bidPlaced(); }
		else
		{
			rounds_.abstain();   // nothing to bid on: tell peers not to wait
			publishHeartbeat();
		}
	}

	void publishHeartbeat()
	{
		const auto hb = rounds_.heartbeat();
		diffrobot_interfaces::msg::PeerHeartbeat msg;
		msg.header.stamp = this->now();
		msg.robot_id = my_id_;
		msg.ready = hb.ready;
		msg.participating = hb.participating;
		msg.from_round = static_cast<uint32_t>(hb.from_round);
		msg.abstain_round = hb.abstain_round;
		heartbeat_publisher_->publish(msg);
	}

	void callbackPeerHeartbeat(const diffrobot_interfaces::msg::PeerHeartbeat::SharedPtr msg)
	{
		if (msg->robot_id.empty() || msg->robot_id == my_id_) { return; }
		const rclcpp::Time now = this->now();
		if (msg_loss_.drop("peer_heartbeat", msg->robot_id, now.seconds())) { return; }

		// Rounds only line up if clocks agree. Skew here includes message
		// latency, so it is an upper bound.
		const double skew = (now - rclcpp::Time(msg->header.stamp, now.get_clock_type())).seconds();
		if (std::fabs(skew) > round_params_.guard)
		{
			RCLCPP_WARN_THROTTLE(this->get_logger(), *this->get_clock(), 5000,
				"Clock offset to %s is %.3f s (> round_guard %.3f s) — rounds may not line up; sync clocks or raise round_guard",
				msg->robot_id.c_str(), skew, round_params_.guard);
		}

		auction_rounds::Heartbeat hb;
		hb.ready = msg->ready;
		hb.participating = msg->participating;
		hb.from_round = msg->from_round;
		hb.abstain_round = msg->abstain_round;
		rounds_.onHeartbeat(msg->robot_id, hb, now.seconds());
	}

	//---------------
	// BIDDING STATE
	//---------------
	void bidOnFrontier()
	{
		publishBid(current_round_id_);
		// Collect Bids through callbackFrontierBids()
	}
	void publishBid(uint32_t round_id)
	{
		auto auction_bid_msg = diffrobot_interfaces::msg::FrontierBid();
		auction_bid_msg.round_id = round_id;
		auction_bid_msg.robot_id = this->get_namespace();
		if (!auction_bid_msg.robot_id.empty() && auction_bid_msg.robot_id[0] == '/') 
		{ auction_bid_msg.robot_id = auction_bid_msg.robot_id.substr(1); }

		// take the first valid (non-blacklisted) centroid
		size_t centroid_index;
		geometry_msgs::msg::PoseStamped centroid_pose;
		auto result = selectFirstFrontier(round_sorted_frontiers_);
		centroid_index = result.first;
		centroid_pose = result.second;
		if(centroid_pose.header.frame_id.empty())
		{
			RCLCPP_WARN(this->get_logger(), "\nNo non-blacklisted centroid ===> no bid published!");
			bid_placed_ = false;
			return;
		}
		my_bid_pose_ = centroid_pose; // save for evaluating state
		// create auction bid message
		geometry_msgs::msg::Point centroid_point;
		centroid_point.x = centroid_pose.pose.position.x;
		centroid_point.y = centroid_pose.pose.position.y;
		auction_bid_msg.frontier_centroid = centroid_point; 
		auction_bid_msg.score = round_sorted_scores_[centroid_index];
		auction_bid_msg.robot_position = round_robot_position_;

		my_bid_ = auction_bid_msg;
		bid_placed_ = true;
		bids_buffer_.insert(my_bid_); // ensures my bid is in the buffer
		RCLCPP_INFO(this->get_logger(), "\nBidding State: Publishing Bid.");
		auction_bid_publisher_->publish(auction_bid_msg);
	}
	void republishBidTick()
	{
		// Keep republishing for the whole round, even after this robot has
		// evaluated: a peer may still be missing the bid.
		if (burgard_)
		{
			if (bid_placed_ && auction_active_ && my_burgard_bid_.round_id == static_cast<uint32_t>(rounds_.currentRound()))
			{
				burgard_bid_publisher_->publish(my_burgard_bid_);
			}
			return;
		}
		if (bid_placed_ && auction_active_ && my_bid_.round_id == static_cast<uint32_t>(rounds_.currentRound()))
		{
			auction_bid_publisher_->publish(my_bid_);
		}
	}
	void callbackFrontierBids(const diffrobot_interfaces::msg::FrontierBid::SharedPtr frontier_bid)
	{
		if(!auction_active_) { return; }
		// exclude my own bids because it was already added to the buffer in publishBid
    	if (frontier_bid->robot_id == my_id_) { return; }
		if (msg_loss_.drop("frontier_bids", frontier_bid->robot_id, this->now().seconds())) { return; }

		bids_buffer_.insert(*frontier_bid); // bids_buffer is of type std::set, which handles duplicates implicitly
		rounds_.onBid(frontier_bid->robot_id, frontier_bid->round_id);
		RCLCPP_INFO(this->get_logger(), "\nBidding State: Collecting Bids.");
	}

	//------------------
	// EVALUATING STATE
	//------------------
	void evaluateBids(const std::set<std::string>& expected, const std::set<std::string>& missing)
	{
		if (!bid_placed_) {
		    RCLCPP_INFO(this->get_logger(), "\nDid not place a bid this round; automatically losing.");
		    return;
		}
		// filters bids based on round id, and logs all bids
		std::vector<diffrobot_interfaces::msg::FrontierBid> filtered_bids = filterBids(bids_buffer_, current_round_id_);
		
		if(!missing.empty())
		{
			missing_bid_rounds_++;
			std::string who;
			for (const auto& id : missing) { who += (who.empty() ? "" : ", ") + id; }
			RCLCPP_WARN(this->get_logger(), "\nMissing bids from %s (%zu/%zu robots responded)",
			            who.c_str(), expected.size() - missing.size(), expected.size());
			if (missing_bid_rounds_ < missed_rounds_threshold_) { return; }

    		RCLCPP_WARN(this->get_logger(), "\n\033[31m Bid counter timeout exceeded, evaluating with partial bids \033[0m");
		    missing_bid_rounds_ = 0;
		}
		else
		{
		    missing_bid_rounds_ = 0;
		}

		auto grouped_bids = groupBids(filtered_bids);
		handleGroupedBids(grouped_bids, filtered_bids);
	}
	std::vector<diffrobot_interfaces::msg::FrontierBid> filterBids(const std::set<diffrobot_interfaces::msg::FrontierBid, FrontierBidCompare>& bids,
		 														   uint32_t round_id)
	{
		std::vector<diffrobot_interfaces::msg::FrontierBid> filtered_bids;
		RCLCPP_INFO(this->get_logger(), "\nEvaluating State: Filtering Bids.");
		for(const auto& bid: bids)
		{
			if((bid.round_id == round_id))
			{
				filtered_bids.push_back(bid);
			}
		}
		for(const auto& bid : filtered_bids)
		{
		    RCLCPP_INFO(this->get_logger(), "\n\033[96m bid — robot_id: %s, round_id: %d, score: %f, x: %.3f, y: %.3f \033[0m",
    					bid.robot_id.c_str(), bid.round_id, bid.score, bid.frontier_centroid.x, bid.frontier_centroid.y);
		}
		return filtered_bids;
	}
	std::vector<std::vector<diffrobot_interfaces::msg::FrontierBid>> groupBids(const std::vector<diffrobot_interfaces::msg::FrontierBid>& filtered_bids)
	{		
		std::vector<std::vector<diffrobot_interfaces::msg::FrontierBid>> grouped_bids;
		for(size_t i=0; i < filtered_bids.size(); i++)
		{
			if(i == 0)
			{ 
				grouped_bids.push_back({filtered_bids[0]});
				continue;
			}
			bool in_group = false;
			for(size_t j=0; j < grouped_bids.size(); j++)
			{
				if(isSameCentroid(filtered_bids[i], grouped_bids[j][0]))
				{
					in_group = true;
					grouped_bids[j].push_back(filtered_bids[i]);
					break;
				}
			}
			if(!in_group) { grouped_bids.push_back({filtered_bids[i]}); }
		}
		return grouped_bids;
	}
	void handleGroupedBids(const std::vector<std::vector<diffrobot_interfaces::msg::FrontierBid>>& grouped_bids,
						   const std::vector<diffrobot_interfaces::msg::FrontierBid>& filtered_bids)
	{
		// Winners of the groups my bid is not in. Computed up front because my
		// own group may be processed before theirs in the loop below.
		std::vector<diffrobot_interfaces::msg::FrontierBid> other_winners;
		for(const auto& group: grouped_bids)
		{
			if(!isSameCentroid(my_bid_, group[0])) { other_winners.push_back(findAuctionWinner(group)); }
		}

		for(const auto& group: grouped_bids)
		{
			// means my bid is not in this group
			if(!isSameCentroid(my_bid_, group[0]))
			{
				diffrobot_interfaces::msg::FrontierBid other_group_winner_bid;
				other_group_winner_bid = findAuctionWinner(group);

				geometry_msgs::msg::PoseStamped blacklisted_pose;
				blacklisted_pose.header.frame_id = round_sorted_frontiers_.header.frame_id;
				blacklisted_pose.header.stamp = this->now();
				blacklisted_pose.pose.position.x = other_group_winner_bid.frontier_centroid.x;
				blacklisted_pose.pose.position.y = other_group_winner_bid.frontier_centroid.y;
				blacklisted_pose.pose.orientation.w = 1.0;

				if(!isBidNearOtherRobot(filtered_bids, group, other_group_winner_bid))
				{
					RCLCPP_INFO(this->get_logger(), "\n\033[38;5;214m Blacklisting frontier — x: %.2lf y: %.2lf \033[0m",
								blacklisted_pose.pose.position.x, blacklisted_pose.pose.position.y);
					locallyBlacklistCentroid(blacklisted_pose, other_group_winner_bid.robot_id);
				}
				else
				{
					RCLCPP_INFO(this->get_logger(), "\n\033[38;5;214m Other group's winner suppressed by proximity — leaving frontier open \033[0m");
				}
				continue;
			}
			// means my bid is in this group
			// uncontested group, my bid wins automatically
			if(group.size() == 1) 
			{
				if(isBidNearOtherRobot(filtered_bids, group, my_bid_)) 
				{
					consecutive_suppressions_++;
					RCLCPP_INFO(this->get_logger(), "\n\033[38;5;214m Bid is near another robot ==> Not navigating to goal \033[0m"); 
					continue; 
				}
				if(shouldDeferToOtherWinner(other_winners)) { continue; }
				RCLCPP_INFO(this->get_logger(), "\n\033[32m Evaluating State: I AUTOMATICALLY win! \033[0m"); // green text
				publishSelectedFrontier(my_bid_pose_);
			}
			// contested group, so run the winner logic
			else if(group.size() > 1)
			{
				diffrobot_interfaces::msg::FrontierBid winner_bid;
				winner_bid = findAuctionWinner(group);
				handleWinningBid(winner_bid, filtered_bids, group, other_winners);
			}
		}
	}

	bool isBidNearOtherRobot(const std::vector<diffrobot_interfaces::msg::FrontierBid>& filtered_bids,
							const std::vector<diffrobot_interfaces::msg::FrontierBid>& exclude_group,
							const diffrobot_interfaces::msg::FrontierBid& custom_bid)
	{
		// Safety valve: robots can still suppress each other in a cycle despite the
		// directional gate below, so suppression stops after a few rounds.
		if (consecutive_suppressions_ >= max_consecutive_suppressions_)
		{
			RCLCPP_WARN(this->get_logger(),
				"\n\033[38;5;214m Proximity suppression bypassed after %d consecutive rounds \033[0m",
				consecutive_suppressions_);
			return false;
		}

		const double tolerance_m = robot_proximity_tolerance_ * map_resolution_;

		// Distance from the bidder to the frontier it is bidding on.
		const double bidder_dist = std::hypot(
			custom_bid.frontier_centroid.x - custom_bid.robot_position.x,
			custom_bid.frontier_centroid.y - custom_bid.robot_position.y);

		// Another robot must be at least this close to the frontier before we defer to it.
		const double closer_threshold = std::min(bidder_dist / proximity_closer_ratio_, bidder_dist - proximity_min_gap_);

		for (const auto& bid : filtered_bids)
		{
			if (bid.robot_id == custom_bid.robot_id) continue;

			const bool in_exclude_group = std::any_of(exclude_group.begin(), exclude_group.end(),
				[&](const auto& g) { return g.robot_id == bid.robot_id; });
			if (in_exclude_group) continue;

			const double other_dist = std::hypot(
				custom_bid.frontier_centroid.x - bid.robot_position.x,
				custom_bid.frontier_centroid.y - bid.robot_position.y);

			// Radial, not box.
			if (other_dist >= tolerance_m) continue;

			// Directional gate: defer only to a robot meaningfully better placed than
			// the bidder. Without this, clustered robots mutually suppress and nobody moves.
			if (other_dist >= closer_threshold) continue;

			// Raycast last: it is the only expensive test.
			if (!isBidWithinLOS(bid.robot_position, custom_bid.frontier_centroid)) continue;

			RCLCPP_INFO(this->get_logger(),
				"\n\033[38;5;214m Proximity: %s at %.2fm from frontier (%.2f, %.2f); bidder at %.2fm — suppressed \033[0m",
				bid.robot_id.c_str(), other_dist,
				custom_bid.frontier_centroid.x, custom_bid.frontier_centroid.y, bidder_dist);
			return true;
		}
		return false;
	}
	bool isBidWithinLOS(const geometry_msgs::msg::Point& robot_position, const geometry_msgs::msg::Point& centroid)
	{
		if (!latest_global_costmap_) { return false; }
		double origin_x = latest_global_costmap_->info.origin.position.x;
		double origin_y = latest_global_costmap_->info.origin.position.y;
		uint32_t map_height = latest_global_costmap_->info.height;
		uint32_t map_width = latest_global_costmap_->info.width;
		const std::vector<int8_t>& map_data = latest_global_costmap_->data;

		long row0 = static_cast<long>(std::floor((robot_position.y-origin_y) / map_resolution_));
		long col0 = static_cast<long>(std::floor((robot_position.x-origin_x) / map_resolution_));
		long row1 = static_cast<long>(std::floor((centroid.y-origin_y) / map_resolution_));
		long col1 = static_cast<long>(std::floor((centroid.x-origin_x) / map_resolution_));

		if(row0 <0 || row0 >(long)map_height-1) { return false; }
		if(row1 <0 || row1 >(long)map_height-1) { return false; }
		if(col0 <0 || col0 >(long)map_width-1)  { return false; }
		if(col1 <0 || col1 >(long)map_width-1)  { return false; }

		long dx = std::abs(col1 - col0);
		long dy = std::abs(row1 - row0);
		long step_col = (col0 < col1) ? 1 : -1;
		long step_row = (row0 < row1) ? 1 : -1;

		long current_row = row0;
		long current_col = col0;

		auto isOccupied = [&](long row, long col) -> bool
		{
			int index = row * map_width + col;
			return map_data[index] >= (los_blocking_threshold_);
		};

		if (dx > dy)
		{
			long error = dx / 2;
			while (current_col != col1)
			{
				if (isOccupied(current_row, current_col)) { return false; }

				error -= dy;
				if (error < 0)
				{
					current_row += step_row;
					error += dx;
				}
				current_col += step_col;
			}
		}
		else
		{
			long error = dy / 2;
			while (current_row != row1)
			{
				if (isOccupied(current_row, current_col)) { return false; }

				error -= dx;
				if (error < 0)
				{
					current_col += step_col;
					error += dy;
				}
				current_row += step_row;
			}
		}

		// check the final endpoint cell too
		if (isOccupied(row1, col1)) { return false; }

		return true;
	}

	bool isSameCentroid(const diffrobot_interfaces::msg::FrontierBid& bid1,
						const diffrobot_interfaces::msg::FrontierBid& bid2)
	{
        double_t tolerance = same_centroid_checking_tolerance_;

    	bool x_condition = fabs(bid1.frontier_centroid.x - bid2.frontier_centroid.x) <= map_resolution_ * tolerance;
    	bool y_condition = fabs(bid1.frontier_centroid.y - bid2.frontier_centroid.y) <= map_resolution_ * tolerance;
    	return (x_condition && y_condition);
	}

	diffrobot_interfaces::msg::FrontierBid findAuctionWinner(std::vector<diffrobot_interfaces::msg::FrontierBid> filtered_bids)
	{
		RCLCPP_INFO(this->get_logger(), "\nEvaluating State: Checking for winner.");
		diffrobot_interfaces::msg::FrontierBid winning_bid;
		winning_bid.score = 0;
    	if (filtered_bids.empty())
    	{
    	    RCLCPP_WARN(this->get_logger(), "\nNo bids available.");
    	    return winning_bid;
    	}
		for(const auto& bid: filtered_bids)
		{
			if(bid.score > winning_bid.score)
			{
				winning_bid = bid; 
			}
			else if(fabs(bid.score - winning_bid.score) <= 1e-12)
			{
				winning_bid = (bid.robot_id > winning_bid.robot_id) ? bid : winning_bid; 
			}
		}
		return winning_bid;
	}	
	void handleWinningBid(const diffrobot_interfaces::msg::FrontierBid& winner_bid, 
						  const std::vector<diffrobot_interfaces::msg::FrontierBid>& filtered_bids,
						  const std::vector<diffrobot_interfaces::msg::FrontierBid>& exclude_group,
						  const std::vector<diffrobot_interfaces::msg::FrontierBid>& other_winners)
	{
		if(winner_bid.robot_id.empty())
		{
    	    RCLCPP_WARN(this->get_logger(), "\nWinner bid is empty, aborting...");
			return;
		}

		if(my_bid_pose_.header.frame_id.empty())
		{
			RCLCPP_WARN(this->get_logger(), "\nCentroid Header is empty; Auction aborted!");
			return;
		}

		const bool i_am_winner = winner_bid.robot_id == my_bid_.robot_id; 
		if(i_am_winner && isBidNearOtherRobot(filtered_bids, exclude_group, my_bid_))
		{
			consecutive_suppressions_++;
			RCLCPP_INFO(this->get_logger(), "\n\033[38;5;214m Bid is near another robot ==> Not navigating to goal \033[0m"); 
			return;
		}

		if(i_am_winner && shouldDeferToOtherWinner(other_winners)) { return; }

		if(i_am_winner)
		{
			RCLCPP_INFO(this->get_logger(), "\n\033[32m Evaluating State: I am a winner! \033[0m"); // green text
			publishSelectedFrontier(my_bid_pose_);
		} else {
			RCLCPP_INFO(this->get_logger(), "\n\033[31m Evaluating State: I am a loser! \033[0m"); // red text
			RCLCPP_INFO(this->get_logger(), "\n\033[38;5;214m Blacklisting frontier — x: %.2lf y: %.2lf \033[0m",
			winner_bid.frontier_centroid.x, winner_bid.frontier_centroid.y); // orange text
			
			geometry_msgs::msg::PoseStamped winner_bid_centroid_pose;
			winner_bid_centroid_pose.header.frame_id = my_bid_pose_.header.frame_id;
			winner_bid_centroid_pose.pose.orientation.w = 1.0;
			winner_bid_centroid_pose.pose.position.x = winner_bid.frontier_centroid.x;
			winner_bid_centroid_pose.pose.position.y = winner_bid.frontier_centroid.y;
			locallyBlacklistCentroid(winner_bid_centroid_pose, winner_bid.robot_id);
		}
	}
	//------------------------------
	// BURGARD BASELINE
	//------------------------------
	// This robot has no goal: never had one, or its goal sender released it
	// (reached or aborted). Own claims are never dropped by the loss filter.
	bool needsTarget()
	{
		claims_.prune(this->now());
		const claim_coord::Claim* mine = claims_.find(my_id_);
		return mine == nullptr || mine->lingering;
	}

	void startBiddingBurgard(uint64_t round)
	{
		current_round_id_ = static_cast<uint32_t>(round);
		diffrobot_interfaces::msg::BurgardBid bid;
		bid.robot_id = my_id_;
		bid.round_id = current_round_id_;
		if (have_costs_)
		{
			burgard_frame_ = latest_costs_.header.frame_id;
			bid.robot_position = latest_costs_.robot_position;
			const size_t n = std::min(latest_costs_.frontiers.size(), latest_costs_.costs.size());
			const bool scores_ok = latest_costs_.scores.size() == latest_costs_.frontiers.size();
			if (burgard_params_.use_scores && !scores_ok)
			{
				RCLCPP_WARN(this->get_logger(), "\nburgard_ig: frontier_costs has %zu scores for %zu frontiers — is frontier_selection set to burgard_ig?",
				            latest_costs_.scores.size(), latest_costs_.frontiers.size());
			}
			for (size_t k = 0; k < n; ++k)
			{
				geometry_msgs::msg::Pose pose;
				pose.position = latest_costs_.frontiers[k];
				if (isGloballyBlacklisted(pose)) { continue; }   // Nav2 could not reach it
				if (burgard_params_.use_scores && !scores_ok) { continue; }
				bid.frontiers.push_back(latest_costs_.frontiers[k]);
				bid.costs.push_back(latest_costs_.costs[k]);
				if (burgard_params_.use_scores) { bid.scores.push_back(latest_costs_.scores[k]); }
			}
		}
		if (bid.frontiers.empty())
		{
			RCLCPP_WARN(this->get_logger(), "\nBurgard: no frontiers at start of round %lu — sitting out", static_cast<unsigned long>(round));
			bid_placed_ = false;
			rounds_.abstain();
			publishHeartbeat();
			return;
		}
		bid.needs_target = needsTarget();
		participated_rounds_counter_++;
		my_burgard_bid_ = bid;
		burgard_bids_[my_id_] = bid;
		bid_placed_ = true;
		rounds_.bidPlaced();
		burgard_bid_publisher_->publish(bid);
		RCLCPP_INFO(this->get_logger(), "\n\033[34m BURGARD BID round %u: %zu frontiers%s \033[0m",
		            current_round_id_, bid.frontiers.size(), bid.needs_target ? ", needs target" : "");
	}

	void callbackBurgardBid(const diffrobot_interfaces::msg::BurgardBid::SharedPtr msg)
	{
		if (!auction_active_ || msg->robot_id.empty() || msg->robot_id == my_id_) { return; }
		if (msg_loss_.drop("burgard_bids", msg->robot_id, this->now().seconds())) { return; }
		if (msg->round_id < rounds_.currentRound()) { return; }
		burgard_bids_[msg->robot_id] = *msg;
		rounds_.onBid(msg->robot_id, msg->round_id);
	}

	void evaluateBurgard(const std::set<std::string>& expected, const std::set<std::string>& missing)
	{
		if (!bid_placed_) { return; }
		// Same rule as our method: wait missed_rounds_threshold rounds for
		// missing bids, then go on with the robots that can be heard.
		if (!missing.empty())
		{
			missing_bid_rounds_++;
			std::string who;
			for (const auto& id : missing) { who += (who.empty() ? "" : ", ") + id; }
			RCLCPP_WARN(this->get_logger(), "\nBurgard: missing bids from %s (%zu/%zu robots responded)",
			            who.c_str(), expected.size() - missing.size(), expected.size());
			if (missing_bid_rounds_ < missed_rounds_threshold_) { return; }
			missing_bid_rounds_ = 0;
		}
		else { missing_bid_rounds_ = 0; }

		std::vector<burgard::Bid> bids;
		bool any_needs = false;
		std::string needers;
		for (const auto& kv : burgard_bids_)
		{
			const auto& m = kv.second;
			if (m.round_id != current_round_id_) { continue; }
			burgard::Bid b;
			b.robot_id = m.robot_id;
			b.needs_target = m.needs_target;
			for (const auto& f : m.frontiers) { b.frontiers.push_back({f.x, f.y}); }
			b.costs = m.costs;
			b.scores = m.scores;   // hybrid only; empty for burgard
			bids.push_back(b);
			if (m.needs_target) { any_needs = true; needers += (needers.empty() ? "" : ",") + m.robot_id; }
		}

		// Burgard et al.: reassign when a robot reaches its target, or when the time
		// since the last assignment exceeds a threshold.
		const double now_s = this->now().seconds();
		const bool period_due = !assigned_once_ || (now_s - last_assignment_s_) >= burgard_reassign_period_;
		if (!any_needs && !period_due) { return; }

		// Robots not heard this round: their latest known target counts as assigned.
		std::vector<burgard::Pt> fixed;
		std::string fixed_ids;
		for (const auto& kv : last_targets_)
		{
			const bool bid_now = std::any_of(bids.begin(), bids.end(), [&](const burgard::Bid& b) { return b.robot_id == kv.first; });
			if (bid_now) { continue; }
			fixed.push_back({kv.second.x, kv.second.y});
			fixed_ids += (fixed_ids.empty() ? "" : ",") + kv.first;
		}

		// Ray cast on the costmap kept current from the _updates topic.
		const claim_coord::GridView grid = claim_costmap_.view();
		const int block = static_cast<int>(los_blocking_threshold_);
		const burgard::LineOfSight los = [&grid, block](const burgard::Pt& a, const burgard::Pt& b) {
			return grid.valid() && burgard::gridLineOfSight(grid, a, b, block);
		};
		const burgard::Result result = burgard::assign(bids, fixed, burgard_params_, los);
		assigned_once_ = true;
		last_assignment_s_ = now_s;

		std::string summary;
		for (const auto& a : result.assignments)
		{
			char buf[96];
			std::snprintf(buf, sizeof(buf), "%s%s->(%.2f,%.2f)", summary.empty() ? "" : " ", a.robot_id.c_str(), a.own_point.x, a.own_point.y);
			summary += buf;
		}
		const std::string reason = any_needs ? "needs target: " + needers : std::string("period");
		RCLCPP_INFO(this->get_logger(),
			"\n\033[35m BURGARD ASSIGNMENT round %u (%s; %zu bids, %zu targets, fixed: %s): %s \033[0m",
			current_round_id_, reason.c_str(),
			bids.size(), result.targets.size(), fixed_ids.empty() ? "-" : fixed_ids.c_str(), summary.c_str());

		const burgard::Assignment* mine = result.find(my_id_);
		if (!mine) { RCLCPP_INFO(this->get_logger(), "\nBurgard: no target for me this assignment"); return; }
		geometry_msgs::msg::PoseStamped goal;
		goal.header.frame_id = burgard_frame_;
		goal.header.stamp = this->now();
		goal.pose.position.x = mine->own_point.x;
		goal.pose.position.y = mine->own_point.y;
		goal.pose.orientation.w = 1.0;
		publishSelectedFrontier(goal);
	}

	//--------------------------
	// SAME-ROUND CLAIM DEFERRAL
	//--------------------------
	// A bid continues its robot's current claim if it targets the frontier
	// that robot is already heading to.
	bool isContinuation(const diffrobot_interfaces::msg::FrontierBid& bid) const
	{
		const claim_coord::Claim* c = claims_.find(bid.robot_id);
		if (!c) { return false; }
		const double tol = map_resolution_ * same_centroid_checking_tolerance_;
		return fabs(c->point.x - bid.frontier_centroid.x) <= tol &&
		       fabs(c->point.y - bid.frontier_centroid.y) <= tol;
	}

	// a keeps the area over b: a robot continuing its current target beats a
	// new one, then higher score, then higher robot_id (auction tie rule).
	bool bidHasPriority(const diffrobot_interfaces::msg::FrontierBid& a,
	                    const diffrobot_interfaces::msg::FrontierBid& b) const
	{
		const bool a_cont = isContinuation(a), b_cont = isContinuation(b);
		if (a_cont != b_cont) { return a_cont; }
		if (fabs(a.score - b.score) > 1e-12) { return a.score > b.score; }
		return a.robot_id > b.robot_id;
	}

	// True if my winning frontier lies in the area of another group's winner
	// that has priority. Then I sit this round out and skip my frontier for
	// deferral_hold_sec, so next round I bid on something else.
	//
	// Safety valve: deferring to a robot that is actually working (it has a
	// claim, active or lingering) is legitimate and never counts. Only
	// deferrals to a robot with no claim count toward the valve, since that
	// robot may be suppressed or stuck and nobody would explore the area.
	bool shouldDeferToOtherWinner(const std::vector<diffrobot_interfaces::msg::FrontierBid>& other_winners)
	{
		if (!enable_claim_deferral_ || other_winners.empty()) { return false; }

		const claim_coord::GridView grid = claim_costmap_.view();
		claims_.prune(this->now());
		for (const auto& w : other_winners)
		{
			if (w.robot_id.empty() || w.robot_id == my_bid_.robot_id) { continue; }
			if (!bidHasPriority(w, my_bid_)) { continue; }   // cheap test before the BFS

			claim_coord::GeodesicRegion region;
			region.compute(grid, w.frontier_centroid, conflict_region_params_, claim_conflict_radius_);
			const double d = region.distanceTo(grid, my_bid_.frontier_centroid);
			if (d > claim_conflict_radius_) { continue; }

			const bool winner_working = claims_.find(w.robot_id) != nullptr;
			if (winner_working)
			{
				consecutive_deferrals_ = 0;   // not a deadlock: the area is being explored
			}
			else
			{
				if (consecutive_deferrals_ >= max_consecutive_deferrals_)
				{
					RCLCPP_WARN(this->get_logger(),
						"\n\033[38;5;214m Claim deferral bypassed: %s has not claimed anything for %d rounds \033[0m",
						w.robot_id.c_str(), consecutive_deferrals_);
					return false;
				}
				consecutive_deferrals_++;
			}

			deferred_frontiers_.push_back({my_bid_.frontier_centroid, this->now()});
			RCLCPP_INFO(this->get_logger(),
				"\n\033[38;5;214m Deferring to %s%s: my frontier (%.2f, %.2f) is %.2fm %s from its frontier — sitting out this round \033[0m",
				w.robot_id.c_str(), winner_working ? " (working)" : "",
				my_bid_.frontier_centroid.x, my_bid_.frontier_centroid.y, d,
				region.geodesic() ? "(geodesic)" : "(euclidean)");
			return true;
		}
		return false;
	}

	bool isDeferred(const geometry_msgs::msg::Pose& pose) const
	{
		const double tol = map_resolution_ * same_centroid_checking_tolerance_;
		for (const auto& d : deferred_frontiers_)
		{
			if (fabs(pose.position.x - d.point.x) <= tol && fabs(pose.position.y - d.point.y) <= tol) { return true; }
		}
		return false;
	}

	void pruneDeferred()
	{
		const auto now = this->now();
		deferred_frontiers_.erase(
			std::remove_if(deferred_frontiers_.begin(), deferred_frontiers_.end(),
				[&](const DeferredFrontier& d) { return (now - d.added).seconds() > deferral_hold_sec_; }),
			deferred_frontiers_.end());
	}

	void locallyBlacklistCentroid(const geometry_msgs::msg::PoseStamped& pose, const std::string& robot_id)
	{
		geometry_msgs::msg::Point32 point;
		point.x = pose.pose.position.x;
		point.y = pose.pose.position.y;
		auto now = this->now();

		for (auto it = auction_blacklist_.begin(); it != auction_blacklist_.end(); )
		{
			if(it->robot_id == robot_id) { it = auction_blacklist_.erase(it); }
			else { ++it; }
		}

		auction_blacklist_.push_back({point, now, robot_id, now});
		renderLocalBlacklist();
	}

	void callbackBlacklist(const geometry_msgs::msg::PolygonStamped& blacklist)
	{
		frontier_blacklist_ = blacklist;
	}

	bool isGloballyBlacklisted(const geometry_msgs::msg::Pose& frontier_pose)
    {
        double_t tolerance = global_blacklist_checking_tolerance_;

        // check if a goal is on the blacklist for goals that we're pursuing
        for (auto& frontier_goal : frontier_blacklist_.polygon.points) {
            double x_diff = fabs(frontier_pose.position.x - frontier_goal.x);
            double y_diff = fabs(frontier_pose.position.y - frontier_goal.y);

            if (x_diff < tolerance * map_resolution_ &&
                y_diff < tolerance * map_resolution_)
            return true;
        }
        return false;
    }
	bool isLocallyBlacklisted(const geometry_msgs::msg::Pose& frontier_pose)
    {
        double_t tolerance = local_blacklist_checking_tolerance_;

        // check if a goal is on the blacklist for goals that we're pursuing
        for (auto& entry : auction_blacklist_) {
    		auto& frontier_goal = entry.point;
            double x_diff = fabs(frontier_pose.position.x - frontier_goal.x);
            double y_diff = fabs(frontier_pose.position.y - frontier_goal.y);

            if (x_diff < tolerance * map_resolution_ &&
                y_diff < tolerance * map_resolution_)
            return true;
        }
        return false;
    }

	void renderLocalBlacklist()
	{
        const auto cyan = std_msgs::msg::ColorRGBA().set__g(1.0).set__b(1.0).set__a(0.9);

        auto displayed_markers_msg = visualization_msgs::msg::Marker();
		displayed_markers_msg.id = 0;
		displayed_markers_msg.ns = "local_blacklist";
		displayed_markers_msg.header.frame_id = sorted_frontier_candidates_.header.frame_id;
		displayed_markers_msg.header.stamp = this->now();
		displayed_markers_msg.type = visualization_msgs::msg::Marker::SPHERE_LIST;
		displayed_markers_msg.action = visualization_msgs::msg::Marker::ADD;
        displayed_markers_msg.color = cyan;
		displayed_markers_msg.scale.x = map_resolution_*7;
		displayed_markers_msg.scale.y = map_resolution_*7;
		displayed_markers_msg.scale.z = map_resolution_*7;
		displayed_markers_msg.pose.orientation.w = 1.0;
		displayed_markers_msg.pose.orientation.x = 0.0;
		displayed_markers_msg.pose.orientation.y = 0.0;
		displayed_markers_msg.pose.orientation.z = 0.0;
        
		for(const auto& entry: auction_blacklist_)
		{
			geometry_msgs::msg::Point p;
			p.x = entry.point.x;
			p.y = entry.point.y;
			p.z = 0;
            displayed_markers_msg.points.push_back(p);
		}

        
        auction_blacklist_visuals_publisher_->publish(displayed_markers_msg);
	}

	void cleanupAuctionBlacklist()
	{
		auto now = this->now();
		auto it = std::remove_if(auction_blacklist_.begin(), auction_blacklist_.end(),
			[now, this](const AuctionBlacklistEntry& entry) {
				bool lease_expired = (now - entry.last_refresh).seconds() > (3.0 * active_frontier_broadcast_period_);
				bool backstop_expired = (now - entry.added_time).seconds() > auction_blacklist_timeout_;
				return lease_expired || backstop_expired;
			});
		if (it != auction_blacklist_.end())
		{
			RCLCPP_INFO(this->get_logger(), "\nCLEARING EXPIRED LOCAL BLACKLIST ENTRIES");
			auction_blacklist_.erase(it, auction_blacklist_.end());
			renderLocalBlacklist();
		}
	}

	void callbackGlobalCostmap(const nav_msgs::msg::OccupancyGrid::SharedPtr map_msg)
	{
		if(map_msg == nullptr)
		{
			RCLCPP_WARN(this->get_logger(), "Waiting for map");
			return;
		}

		latest_global_costmap_ = map_msg;
		claim_costmap_.setFull(*map_msg);
	}

	void callbackActiveFrontier(const diffrobot_interfaces::msg::ActiveFrontier::SharedPtr active_frontier_msg)
	{
		if(!is_multirobot_aware_) { return; }
		if (msg_loss_.drop("active_frontier", active_frontier_msg->robot_id, this->now().seconds(),
		                   message_loss::stampKey(active_frontier_msg->header.stamp))) { return; }
		// Every robot's claim, own included, feeds the continuation check
		claims_.update(*active_frontier_msg, this->now());
		if (burgard_)
		{
			// Burgard keeps the latest target of every other robot (used for
			// robots it cannot hear in a round); no claim-based blacklist.
			if (active_frontier_msg->robot_id == my_id_) { return; }
			if (active_frontier_msg->header.frame_id.empty()) { last_targets_.erase(active_frontier_msg->robot_id); }
			else { last_targets_[active_frontier_msg->robot_id] = active_frontier_msg->frontier_centroid; }
			return;
		}
		// Ignoring robot's own active frontier
		std::string my_robot_id = this->get_namespace();
		if (!my_robot_id.empty() && my_robot_id[0] == '/') 
		{ my_robot_id = my_robot_id.substr(1); }
		if(active_frontier_msg->robot_id == my_robot_id) { return; }


    	auto now = this->now();
    	bool has_active = !active_frontier_msg->header.frame_id.empty();
    	bool found_existing = false;
		bool changed = false;
		
		for (auto it = auction_blacklist_.begin(); it != auction_blacklist_.end(); )
		{
			if (it->robot_id != active_frontier_msg->robot_id) { ++it; continue; }
			
			bool same_centroid = has_active &&
            					 fabs(it->point.x - active_frontier_msg->frontier_centroid.x) <= map_resolution_ * local_blacklist_checking_tolerance_ &&
            					 fabs(it->point.y - active_frontier_msg->frontier_centroid.y) <= map_resolution_ * local_blacklist_checking_tolerance_;
			if(same_centroid)
			{
				it->last_refresh = now;
				found_existing = true;
				++it;
			} else {
				it = auction_blacklist_.erase(it);
				changed = true;
			}
		}

    	if (has_active && !found_existing)
    	{
    	    geometry_msgs::msg::Point32 p;
    	    p.x = active_frontier_msg->frontier_centroid.x;
    	    p.y = active_frontier_msg->frontier_centroid.y;
    	    auction_blacklist_.push_back({p, now, active_frontier_msg->robot_id, now});
			changed = true;
		}
		if(changed) {renderLocalBlacklist();}
	}

	rclcpp::Subscription<diffrobot_interfaces::msg::AuctionData>::SharedPtr auction_data_subscriber_;
	rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr best_frontier_publisher_;
	rclcpp::Publisher<diffrobot_interfaces::msg::FrontierBid>::SharedPtr auction_bid_publisher_;
	rclcpp::Subscription<diffrobot_interfaces::msg::FrontierBid>::SharedPtr auction_bid_subscriber_;
	rclcpp::Subscription<nav_msgs::msg::OccupancyGrid>::SharedPtr global_costmap_subscriber_;

	geometry_msgs::msg::PoseArray sorted_frontier_candidates_;
	std::vector<double> sorted_frontier_scores_;
	geometry_msgs::msg::Point current_robot_position_;

	bool is_multirobot_aware_;
	diffrobot_interfaces::msg::FrontierBid my_bid_ ;
	uint32_t current_round_id_;
	geometry_msgs::msg::PoseArray round_sorted_frontiers_;
	std::vector<double> round_sorted_scores_;
	geometry_msgs::msg::Point round_robot_position_;

    rclcpp::Subscription<geometry_msgs::msg::PolygonStamped>::SharedPtr frontier_blacklist_subscriber_; 
	geometry_msgs::msg::PolygonStamped frontier_blacklist_; // global blacklist

	
	struct AuctionBlacklistEntry {
		geometry_msgs::msg::Point32 point;
		rclcpp::Time added_time;
		std::string robot_id;
		rclcpp::Time last_refresh;
	};
	std::vector<AuctionBlacklistEntry> auction_blacklist_;
	double auction_blacklist_timeout_;
	rclcpp::TimerBase::SharedPtr auction_blacklist_cleanup_timer_;

	rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr auction_blacklist_visuals_publisher_;
    double map_resolution_;
	bool bid_placed_;
	geometry_msgs::msg::PoseStamped last_published_frontier_;
	geometry_msgs::msg::PoseStamped my_bid_pose_;
	uint32_t participated_rounds_counter_;

	bool auction_active_;
	uint8_t empty_frontier_count_;
	uint8_t missing_bid_rounds_;
	uint8_t missed_rounds_threshold_;

	double global_blacklist_checking_tolerance_;
	double local_blacklist_checking_tolerance_;
	double same_centroid_checking_tolerance_;
	double robot_proximity_tolerance_;

	nav_msgs::msg::OccupancyGrid::SharedPtr latest_global_costmap_;
	double los_blocking_threshold_;

	rclcpp::Subscription<diffrobot_interfaces::msg::ActiveFrontier>::SharedPtr active_frontier_subscriber_;
	double active_frontier_broadcast_period_;

	rclcpp::TimerBase::SharedPtr bid_republish_timer_;
	std::string my_id_;

	double proximity_closer_ratio_;
	double proximity_min_gap_;
	int max_consecutive_suppressions_;
	int consecutive_suppressions_ = 0;

	// same-round claim deferral
	rclcpp::Subscription<map_msgs::msg::OccupancyGridUpdate>::SharedPtr global_costmap_update_subscriber_;
	claim_coord::CostmapBuffer claim_costmap_;
	claim_coord::ClaimTracker claims_;
	claim_coord::RegionParams conflict_region_params_;
	bool enable_claim_deferral_;
	double claim_conflict_radius_;
	int max_consecutive_deferrals_;
	double deferral_hold_sec_;
	int consecutive_deferrals_ = 0;
	struct DeferredFrontier {
		geometry_msgs::msg::Point point;
		rclcpp::Time added;
	};
	std::vector<DeferredFrontier> deferred_frontiers_;

	// decentralised rounds
	auction_rounds::Params round_params_;
	auction_rounds::RoundScheduler rounds_;
	rclcpp::Publisher<diffrobot_interfaces::msg::PeerHeartbeat>::SharedPtr heartbeat_publisher_;
	rclcpp::Subscription<diffrobot_interfaces::msg::PeerHeartbeat>::SharedPtr heartbeat_subscriber_;
	rclcpp::TimerBase::SharedPtr round_timer_;
	rclcpp::TimerBase::SharedPtr heartbeat_timer_;
	bool have_auction_data_ = false;
	int empty_rounds_to_finish_ = 2;

	// Burgard baseline (off by default)
	bool burgard_ = false;
	burgard::Params burgard_params_;
	double burgard_reassign_period_ = 10.0;
	rclcpp::Subscription<diffrobot_interfaces::msg::FrontierCosts>::SharedPtr frontier_costs_subscriber_;
	rclcpp::Publisher<diffrobot_interfaces::msg::BurgardBid>::SharedPtr burgard_bid_publisher_;
	rclcpp::Subscription<diffrobot_interfaces::msg::BurgardBid>::SharedPtr burgard_bid_subscriber_;
	diffrobot_interfaces::msg::FrontierCosts latest_costs_;
	bool have_costs_ = false;
	std::string burgard_frame_;
	diffrobot_interfaces::msg::BurgardBid my_burgard_bid_;
	std::map<std::string, diffrobot_interfaces::msg::BurgardBid> burgard_bids_;   // robot_id -> bid (current round)
	std::map<std::string, geometry_msgs::msg::Point> last_targets_;               // other robots' latest targets
	bool assigned_once_ = false;
	double last_assignment_s_ = 0.0;

	// simulated message loss (off by default)
	message_loss::Filter msg_loss_;
	rclcpp::TimerBase::SharedPtr msg_loss_timer_;
};
 
int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<FrontierAuctionNode>(); 
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}