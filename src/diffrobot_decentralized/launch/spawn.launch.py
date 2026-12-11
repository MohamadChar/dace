import os
from pathlib import Path
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument, ExecuteProcess,
                            ForEach, GroupAction, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.launch_context import LaunchContext
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, TextSubstitution, PythonExpression
from launch_ros.actions import Node
from launch.substitutions.command import Command
from launch.substitutions.find_executable import FindExecutable


def generate_launch_description():
    desc_dir = get_package_share_directory('diffrobot_description')
    decen_dir = get_package_share_directory('diffrobot_decentralized')

    namespace = LaunchConfiguration('namespace')
    robot_name = LaunchConfiguration('robot_name')
    robot_xacro = LaunchConfiguration('robot_xacro')
    pose = {'x': LaunchConfiguration('x_pose', default='-0.5'),
            'y': LaunchConfiguration('y_pose', default='0.0'),
            'z': LaunchConfiguration('z_pose', default='0.0'),
            'R': LaunchConfiguration('roll', default='0.0'),
            'P': LaunchConfiguration('pitch', default='0.0'),
            'Y': LaunchConfiguration('yaw', default='0.0')}

    # Declare the launch arguments
    declare_namespace_cmd = DeclareLaunchArgument(
        'namespace',
        default_value='',
        description='Top-level namespace')

    declare_robot_name_cmd = DeclareLaunchArgument(
        'robot_name',
        default_value='diffrobot',
        description='name of the robot')

    declare_robot_description_cmd = DeclareLaunchArgument(
        'robot_xacro',
        default_value=os.path.join(desc_dir, 'urdf', 'diffrobot.xacro'))

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        namespace=namespace,
        parameters=[
            {
                'config_file': os.path.join(
                    decen_dir, 'config', 'ros_gz_bridge_config.yaml'
                ),
                'expand_gz_topic_names': True,
                'use_sim_time': True,
            }
        ],
        output='screen',
    )

    spawn_model = Node(
        package='ros_gz_sim',
        executable='create',
        output='screen',
        namespace=namespace,
        arguments=[
            '-name', robot_name,
            '-string', Command([
                FindExecutable(name='xacro'), ' ', 'namespace:=',
                LaunchConfiguration('namespace'), ' ', robot_xacro]),
            '-x', pose['x'], '-y', pose['y'], '-z', pose['z'],
            '-R', pose['R'], '-P', pose['P'], '-Y', pose['Y'],],
    )

    ld = LaunchDescription()
    ld.add_action(declare_namespace_cmd)
    ld.add_action(declare_robot_name_cmd)
    ld.add_action(declare_robot_description_cmd)

    ld.add_action(bridge)
    ld.add_action(spawn_model)
    return ld
