# Burgard baseline: frontier_selection -> frontier_auction (namespaced topic
# frontier_costs). Plain path costs, without utility, claim penalty or hysteresis.

std_msgs/Header header             # frame of the frontiers
geometry_msgs/Point[] frontiers
float64[] costs                    # metres: Nav2 path within compute_path_range, else correction_factor * straight line
float64[] scores                   # burgard_ig only: our selection score per frontier (no claim penalty, no hysteresis); empty otherwise
geometry_msgs/Point robot_position
