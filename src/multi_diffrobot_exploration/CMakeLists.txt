cmake_minimum_required(VERSION 3.20)
project(multi_diffrobot_exploration)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(diffrobot_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(map_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)

include_directories(include)

# add_executable(exec_name node_file_path)
# ament_target_dependencies(exec_name rclcpp<dependencies for executable>)

add_executable(frontier_detection src/frontier_detection.cpp)
ament_target_dependencies(frontier_detection rclcpp nav_msgs nav2_msgs visualization_msgs geometry_msgs diffrobot_interfaces tf2_ros tf2_geometry_msgs map_msgs)
add_executable(frontier_selection src/frontier_selection.cpp)
ament_target_dependencies(frontier_selection rclcpp geometry_msgs tf2_ros tf2_geometry_msgs diffrobot_interfaces rclcpp_action nav2_msgs nav_msgs map_msgs)

add_executable(frontier_auction src/frontier_auction.cpp)
ament_target_dependencies(frontier_auction rclcpp geometry_msgs diffrobot_interfaces visualization_msgs nav_msgs map_msgs)

add_executable(frontier_goal_sender src/frontier_goal_sender.cpp)
ament_target_dependencies(frontier_goal_sender rclcpp rclcpp_action nav2_msgs geometry_msgs visualization_msgs std_msgs tf2_ros tf2_geometry_msgs diffrobot_interfaces)

# add_executable(auction_clock src/auction_clock.cpp)
# ament_target_dependencies(auction_clock rclcpp geometry_msgs diffrobot_interfaces)

add_executable(exploration_boundary_publisher src/exploration_boundary_publisher.cpp)
ament_target_dependencies(exploration_boundary_publisher rclcpp geometry_msgs visualization_msgs nav_msgs)

add_executable(max_range_scan_filter src/max_range_scan_filter.cpp)
ament_target_dependencies(max_range_scan_filter rclcpp sensor_msgs)


# install(TARGETS
#   <exec_name>
#   DESTINATION lib/${PROJECT_NAME}
# )

install(TARGETS
  frontier_detection
  frontier_goal_sender
  frontier_selection
  frontier_auction
  exploration_boundary_publisher
  max_range_scan_filter
  DESTINATION lib/${PROJECT_NAME}
)

# Unit tests of the ROS-free headers (colcon test)
if(BUILD_TESTING)
  add_executable(test_burgard_assignment test/test_burgard_assignment.cpp)
  add_test(NAME test_burgard_assignment COMMAND test_burgard_assignment)
  add_executable(test_message_loss test/test_message_loss.cpp)
  add_test(NAME test_message_loss COMMAND test_message_loss)
  add_executable(test_blacklist_strikes test/test_blacklist_strikes.cpp)
  add_test(NAME test_blacklist_strikes COMMAND test_blacklist_strikes)
endif()

install(DIRECTORY
  config launch include
  DESTINATION share/${PROJECT_NAME}/
)

ament_package()
