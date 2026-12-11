# Decentralised auction membership. Every frontier_auction node publishes this
# on /peer_heartbeat every heartbeat_period, and immediately when its state
# changes. Replaces the central auction_clock node.

std_msgs/Header header   # stamp: sender's clock, used to warn about clock skew
string robot_id          # namespace without the leading '/'
bool ready               # has frontier data
bool participating       # bids in every round >= from_round (false = not bidding / done exploring)
uint32 from_round        # first round this robot bids in; peers start expecting its bids then
int64 abstain_round      # latest round this robot sat out (-1 = none); lets peers close that round early