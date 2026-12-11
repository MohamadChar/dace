import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml
from launch_ros.descriptions import ParameterFile


def generate_launch_description():

    namespace = LaunchConfiguration('namespace')

    pkg_share = get_package_share_directory('multi_diffrobot_exploration')
    config_file = os.path.join(pkg_share, 'config', 'explore_params.yaml')

    params_file = LaunchConfiguration('params_file')
    configured_params = ParameterFile(params_file, allow_substs=True)

    remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')]

    return LaunchDescription([

        DeclareLaunchArgument(
            'namespace',
            default_value='',
            description='Robot namespace'
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=config_file,
            description='Exploration parameter file (default: the package config)'
        ),

        # Frontier Detection
        Node(
            package='multi_diffrobot_exploration',
            executable='frontier_detection',
            name='frontier_detection',
            namespace=namespace,
            output='screen',
            parameters=[configured_params],
            remappings=remappings,
        ),

        # Frontier Selection 
        Node(
            package='multi_diffrobot_exploration',
            executable='frontier_selection',
            name='frontier_selection',
            namespace=namespace,
            output='screen',
            parameters=[configured_params],
            remappings=remappings,
        ),

        # Frontier Auction 
        Node(
            package='multi_diffrobot_exploration',
            executable='frontier_auction',
            name='frontier_auction',
            namespace=namespace,
            output='screen',
            parameters=[configured_params],
            remappings=remappings,
        ),

        # Frontier Goal Sender
        Node(
            package='multi_diffrobot_exploration',
            executable='frontier_goal_sender',
            name='frontier_goal_sender',
            namespace=namespace,
            output='screen',
            parameters=[configured_params],
            remappings=remappings,
        ),
    ])