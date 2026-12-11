# Burgard baseline (coordination_method: burgard). Every frontier_auction node
# publishes one per round on /burgard_bids; every robot runs the same greedy
# assignment on all bids of the round (burgard_assignment.hpp).

string robot_id
uint32 round_id
geometry_msgs/Point robot_position
bool needs_target                  # no current goal: triggers a new assignment for all robots
geometry_msgs/Point[] frontiers    # in this robot's map
float64[] costs                    # path cost in metres to each frontier, same order
float64[] scores                   # burgard_ig only: our selection score per frontier, same order; empty otherwise
