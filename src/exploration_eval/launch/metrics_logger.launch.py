"""Start the metrics logger (and the Gazebo pose bridge used as a fallback).

  ros2 launch exploration_eval metrics_logger.launch.py world:=world3_multi_room_complex
  ros2 launch exploration_eval metrics_logger.launch.py world:=world3_multi_room_complex out_dir:=~/runs/test1

Start it together with (or before) the exploration; stop it with Ctrl+C after
the robots are done. Results are also written every 30 s while running.
"""

import os

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    arg = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    from exploration_eval.gt_io import resolve_gt_dir
    gt_dir = resolve_gt_dir(arg('gt_dir') or arg('world'))
    with open(os.path.join(gt_dir, 'gt_stats.yaml')) as f:
        world_name = yaml.safe_load(f)['world_name']
    gz_topic = f'/world/{world_name}/dynamic_pose/info'

    # use_sim_time False: the logger reads sim time from Gazebo's pose stamps and
    # does not subscribe to /clock (~1 kHz). All results are still in sim time.
    params = {'use_sim_time': False, 'world': arg('world'), 'gt_dir': gt_dir, 'out_dir': arg('out_dir'),
              'pose_source': arg('pose_source'), 'sensor_range': float(arg('sensor_range'))}
    actions = [Node(package='exploration_eval', executable='metrics_logger', name='metrics_logger',
                    output='screen', parameters=[params], sigterm_timeout='15')]
    if arg('pose_source') != 'gz':
        actions.append(Node(package='ros_gz_bridge', executable='parameter_bridge', name='eval_pose_bridge',
                            arguments=[f'{gz_topic}@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V'],
                            remappings=[(gz_topic, '/eval/gt_poses')], output='screen'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='world3_multi_room_complex',
                              description='world key (folder in exploration_eval/worlds)'),
        DeclareLaunchArgument('gt_dir', default_value='', description='ground-truth folder (overrides world)'),
        DeclareLaunchArgument('out_dir', default_value='',
                              description='run folder (default ~/exploration_runs/<world>_<time>)'),
        DeclareLaunchArgument('pose_source', default_value='auto', description='auto | gz | ros'),
        DeclareLaunchArgument('sensor_range', default_value='0.0',
                              description='coverage range in m (0 = LiDAR range_max)'),
        OpaqueFunction(function=_setup),
    ])
