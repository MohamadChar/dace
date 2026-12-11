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
import yaml


def count_robots(context: LaunchContext) -> list[LogInfo]:
    """Count the number of robots from the 'robots' launch argument."""
    robots_str = LaunchConfiguration('robots').perform(context).strip()
    log_msg = ''

    if not robots_str:
        log_msg = 'No robots provided in the launch argument.'

    try:
        robots_list = [yaml.safe_load(robot.strip()) for robot in
                       robots_str.split(';') if robot.strip()]
        log_msg = f'number_of_robots={len(robots_list)}'
    except yaml.YAMLError as e:
        log_msg = f'Error parsing the robots launch argument: {e}'

    return [LogInfo(msg=[log_msg])]


def generate_robot_actions(name: str = '', pose: dict[str, float] = {}) -> list[GroupAction]:
    """Generate the actions to launch a robot with the given name and pose."""
    decen_dir = get_package_share_directory('diffrobot_decentralized')
    launch_dir = os.path.join(decen_dir, 'launch')
    use_rviz = LaunchConfiguration('use_rviz')
    rviz_config_file = LaunchConfiguration('rviz_config')
    use_robot_state_pub = LaunchConfiguration('use_robot_state_pub')

    group = GroupAction(
            [
                LogInfo(
                    msg=['Launching namespace=', name, ' init_pose=', str(pose),]
                ),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(
                        os.path.join(launch_dir, 'rviz.launch.py')
                    ),
                    condition=IfCondition(use_rviz),
                    launch_arguments={
                        'namespace': TextSubstitution(text=name),
                        'rviz_config': rviz_config_file,
                        'use_sim_time': 'True',
                    }.items(),
                ),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(
                        os.path.join(decen_dir, 'launch', 'diffrobot_simulation.launch.py')
                    ),
                    launch_arguments={
                        'namespace': name,
                        'use_sim_time': 'True',
                        'use_rviz': 'False',
                        'use_simulator': 'False',
                        'use_clock': 'False',
                        'use_robot_state_pub': use_robot_state_pub,
                        'x_pose': TextSubstitution(text=str(pose.get('x', 0.0))),
                        'y_pose': TextSubstitution(text=str(pose.get('y', 0.0))),
                        'z_pose': TextSubstitution(text=str(pose.get('z', 0.0))),
                        'roll': TextSubstitution(text=str(pose.get('roll', 0.0))),
                        'pitch': TextSubstitution(text=str(pose.get('pitch', 0.0))),
                        'yaw': TextSubstitution(text=str(pose.get('yaw', 0.0))),
                        'robot_name': TextSubstitution(text=name),
                    }.items(),
                ),
                # Start global_odom to robot odom TF publisher
                Node(
                    package='tf2_ros',
                    executable='static_transform_publisher',
                    name='odom_tf_broadcaster',
                    namespace=TextSubstitution(text=name),
                    remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static')],
                    parameters=[{'use_sim_time': True}],
                    arguments=[
                        '--x', str(pose.get('x', 0.0)),
                        '--y', str(pose.get('y', 0.0)),
                        '--z', str(pose.get('z', 0.0)),
                        '--roll', str(pose.get('roll', 0.0)),
                        '--pitch', str(pose.get('pitch', 0.0)),
                        '--yaw', str(pose.get('yaw', 0.0)),
                        '--frame-id', 'global_odom',
                        '--child-frame-id', 'odom'
                    ]
                ),
                Node(
                    package='multi_diffrobot_exploration',
                    executable='max_range_scan_filter',
                    name='max_range_scan_filter',
                    namespace=TextSubstitution(text=name),
                    parameters=[{
                        'input_topic': 'scan',
                        'output_topic': 'scan_filtered',
                        'clear_range_cap': 3.0,
                        'use_sim_time': True,
                    }],
                    output='screen',
                )
            ]
        )
    return [group]


def generate_launch_description() -> LaunchDescription:
    """
    Bring up the multi-robots with given launch arguments.

    Launch arguments consist of robot name(which is namespace) and pose for initialization.
    Keep general yaml format for pose information.

    ex) robots:='{name: 'robot1', pose: {x: 1.0, y: 1.0, yaw: 1.5707}};
                 {name: 'robot2', pose: {x: 1.0, y: 1.0, yaw: 1.5707}}'
    ex) robots:='{name: 'robot3', pose: {x: 1.0, y: 1.0, z: 1.0,
                                    roll: 0.0, pitch: 1.5707, yaw: 1.5707}};
                 {name: 'robot4', pose: {x: 1.0, y: 1.0, z: 1.0,
                                    roll: 0.0, pitch: 1.5707, yaw: 1.5707}}'
    """
    # Get the launch directory
    decen_dir = get_package_share_directory('diffrobot_decentralized')
    desc_dir = get_package_share_directory('diffrobot_description')

    # Simulation settings
    world = LaunchConfiguration('world')
    headless = LaunchConfiguration('headless')

    # On this example all robots are launched with the same settings
    rviz_config_file = LaunchConfiguration('rviz_config')
    use_robot_state_pub = LaunchConfiguration('use_robot_state_pub')
    log_settings = LaunchConfiguration('log_settings', default='true')

    # Declare the launch arguments
    declare_world_cmd = DeclareLaunchArgument(
        'world',
        default_value=os.path.join(decen_dir, 'worlds', 'world3_multi_room_complex.sdf'),
        description='Full path to world file to load',
    )

    declare_robots_cmd = DeclareLaunchArgument(
        'robots',
        default_value=(
            #### WAREHOUSE WORLD ####
            # "{name: 'robot1', pose: {x: 0.5, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot2', pose: {x: -0.5, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"

            #### FIRST FLOOR WORLD ####
            # CONFIG 1
            # "{name: 'robot1', pose: {x: -0.5, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot2', pose: {x: -6.5, y: 3.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # CONFIG 2
            # "{name: 'robot1', pose: {x: -0.5, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot2', pose: {x: -1.0, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot3', pose: {x: -2.0, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # CONFIG 3 - LIDAR TESTING
            # "{name: 'robot1', pose: {x: 2.25, y: -7.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"

            #### WORLD1 OPEN OFFICE ####
            # CONFIG 1
            # "{name: 'robot1', pose: {x: -0.5, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot2', pose: {x: -6.5, y: 3.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"

            #### WORLD2 CLUTTERED MAZE ####
            # CONFIG 1
            # "{name: 'robot1', pose: {x: 0.25, y: -5.5, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot2', pose: {x: -0.25, y: -5.5, z: 0, roll: 0, pitch: 0, yaw: 0}};"

            #### WORLD3 OPEN OFFICE ####
            # CONFIG 1
            # "{name: 'robot1', pose: {x: -2.25, y: 3.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot2', pose: {x: 2.25, y: -3.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # CONFIG 2
            "{name: 'robot1', pose: {x: -2.25, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            "{name: 'robot2', pose: {x: -2.25, y: 1.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot3', pose: {x: -2.25, y: -1.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"
            # "{name: 'robot4', pose: {x: -3.25, y: 0.0, z: 0, roll: 0, pitch: 0, yaw: 0}};"

        ),
        description='Robots and their initialization poses in YAML format',
    )

    declare_simulator_cmd = DeclareLaunchArgument(
        'headless', default_value='False', description='Whether to execute gzclient)'
    )

    declare_rviz_config_file_cmd = DeclareLaunchArgument(
        'rviz_config',
        default_value=os.path.join(
            decen_dir, 'rviz', 'single_diffrobot.rviz'),
        description='Full path to the RVIZ config file to use.',
    )

    declare_use_robot_state_pub_cmd = DeclareLaunchArgument(
        'use_robot_state_pub',
        default_value='True',
        description='Whether to start the robot state publisher',
    )

    declare_use_rviz_cmd = DeclareLaunchArgument(
        'use_rviz', default_value='True', description='Whether to start RVIZ'
    )

    # Start Gazebo with plugin providing the robot spawning service
    headless_rendering = LaunchConfiguration('headless_rendering')
    declare_headless_rendering_cmd = DeclareLaunchArgument(
        'headless_rendering', default_value='True',
        description='Render sensors via EGL without a display (False: render through the display)')

    start_gazebo_cmd = ExecuteProcess(
        cmd=['gz', 'sim', '-r', '-s', '--headless-rendering', world],
        condition=IfCondition(headless_rendering),
        output='screen',
    )
    start_gazebo_display_cmd = ExecuteProcess(
        cmd=['gz', 'sim', '-r', '-s', world],
        condition=IfCondition(PythonExpression([' not ', headless_rendering])),
        output='screen',
    )

    start_gazebo_client = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'),
                         'launch',
                         'gz_sim.launch.py')
        ),
        condition=IfCondition(PythonExpression(
            [' not ', headless])),
        launch_arguments={'gz_args': ['-v4 -g ']}.items(),
    )

    set_env_vars_resources = AppendEnvironmentVariable(
        'GZ_SIM_RESOURCE_PATH', os.path.join(desc_dir, 'urdf'))
    set_env_vars_resources2 = AppendEnvironmentVariable(
            'GZ_SIM_RESOURCE_PATH',
            str(Path(os.path.join(decen_dir)).parent.resolve()))

    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'
        ],
        output='screen'
    )

    # Create the launch description and populate
    ld = LaunchDescription()
    ld.add_action(set_env_vars_resources)
    ld.add_action(set_env_vars_resources2)

    # Declare the launch options
    ld.add_action(declare_world_cmd)
    ld.add_action(declare_robots_cmd)
    ld.add_action(declare_use_rviz_cmd)
    ld.add_action(declare_rviz_config_file_cmd)
    ld.add_action(declare_use_robot_state_pub_cmd)
    ld.add_action(declare_simulator_cmd)
    ld.add_action(declare_headless_rendering_cmd)

    # Add the actions to start gazebo, robots and simulations
    ld.add_action(start_gazebo_cmd)
    ld.add_action(start_gazebo_display_cmd)
    ld.add_action(start_gazebo_client)
    ld.add_action(clock_bridge)

    ld.add_action(
        LogInfo(
            condition=IfCondition(log_settings),
            msg=['rviz config file: ', rviz_config_file],
        )
    )
    ld.add_action(
        LogInfo(
            condition=IfCondition(log_settings),
            msg=['using robot state pub: ', use_robot_state_pub],
        )
    )

    ld.add_action(OpaqueFunction(function=count_robots))
    ld.add_action(ForEach(LaunchConfiguration('robots'), function=generate_robot_actions))

    return ld