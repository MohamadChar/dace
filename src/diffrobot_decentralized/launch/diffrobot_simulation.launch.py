import os
import tempfile

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, RegisterEventHandler, GroupAction
                            )
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command, FindExecutable
from launch_ros.actions import PushROSNamespace

def generate_launch_description() -> LaunchDescription:
    decen_dir = get_package_share_directory('diffrobot_decentralized')
    desc_dir = get_package_share_directory('diffrobot_description')
    slam_toolbox_dir = get_package_share_directory('slam_toolbox')
    exploration_dir = get_package_share_directory('multi_diffrobot_exploration')
    exploration_launch = os.path.join(exploration_dir, 'launch')

    launch_dir = os.path.join(decen_dir, 'launch')
    config_dir = os.path.join(decen_dir, 'config')

    namespace = LaunchConfiguration('namespace')
    use_sim_time = LaunchConfiguration('use_sim_time')

    rviz_config_file = LaunchConfiguration('rviz_config_file')
    use_simulator = LaunchConfiguration('use_simulator')
    use_clock = LaunchConfiguration('use_clock')
    use_robot_state_pub = LaunchConfiguration('use_robot_state_pub')
    use_rviz = LaunchConfiguration('use_rviz')
    world = LaunchConfiguration('world')
    pose = {
        'x': LaunchConfiguration('x_pose', default='-0.5'),
        'y': LaunchConfiguration('y_pose', default='0.0'),
        'z': LaunchConfiguration('z_pose', default='0.0'),
        'R': LaunchConfiguration('roll', default='0.0'),
        'P': LaunchConfiguration('pitch', default='0.0'),
        'Y': LaunchConfiguration('yaw', default='0.0'),
    }
    robot_name = LaunchConfiguration('robot_name')
    robot_xacro = LaunchConfiguration('robot_xacro')

    remappings = [('/tf', 'tf'), ('/tf_static', 'tf_static')]

    declare_namespace_cmd = DeclareLaunchArgument(
        'namespace', default_value='', description='Top-level namespace'
    )

    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time',
        default_value='True',
        description='Use simulation (Gazebo) clock if true',
    )

    declare_rviz_config_file_cmd = DeclareLaunchArgument(
        'rviz_config_file',
        default_value=os.path.join(decen_dir, 'rviz', 'single_diffrobot.rviz'),
        description='Full path to the RVIZ config file to use',
    )

    declare_use_simulator_cmd = DeclareLaunchArgument(
        'use_simulator',
        default_value='True',
        description='Whether to start the simulator',
    )

    declare_use_clock_cmd = DeclareLaunchArgument(
        'use_clock',
        default_value='True',
        description='Whether to start the clock'
    )

    declare_use_robot_state_pub_cmd = DeclareLaunchArgument(
        'use_robot_state_pub',
        default_value='True',
        description='Whether to start the robot state publisher',
    )

    declare_use_rviz_cmd = DeclareLaunchArgument(
        'use_rviz', default_value='True', description='Whether to start RVIZ'
    )

    declare_world_cmd = DeclareLaunchArgument(
        'world',
        default_value=os.path.join(decen_dir, 'worlds', 'world3_multi_room_complex.sdf'),
        description='Full path to world model file to load',
    )

    declare_robot_name_cmd = DeclareLaunchArgument(
        'robot_name', default_value='diffrobot', description='name of the robot'
    )

    declare_robot_xacro_cmd = DeclareLaunchArgument(
        'robot_xacro',
        default_value=os.path.join(desc_dir, 'urdf', 'diffrobot.xacro'),
    )


    robot_description = ParameterValue(
        Command([
            FindExecutable(name='xacro'), ' ',
            robot_xacro, ' ',
            'namespace:=', namespace  
        ]),
        value_type=str
    )

    start_robot_state_publisher_cmd = Node(
        condition=IfCondition(use_robot_state_pub),
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        namespace=namespace,
        output='screen',
        parameters=[
            {'use_sim_time': use_sim_time, 'robot_description': robot_description}
        ],
        remappings=remappings,
    )


    start_slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(slam_toolbox_dir, 'launch', 'online_async_decentralized_multirobot_launch.py')),
        launch_arguments={
            'namespace': namespace,
            'use_sim_time': use_sim_time,
        }.items(),
    )


    start_nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(decen_dir, 'launch', 'nav2.launch.py')),
        launch_arguments={
            'namespace': namespace  
        }.items()
    )

    rviz_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(launch_dir, 'rviz.launch.py')),
        condition=IfCondition(use_rviz),
        launch_arguments={
            'namespace': namespace,
            'rviz_config': rviz_config_file,
            'use_sim_time': use_sim_time,
        }.items(),
    )

    gazebo = ExecuteProcess(
        condition=IfCondition(use_simulator),
        cmd=['gz', 'sim', world],
        output='screen',
    )

    gz_robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(decen_dir, 'launch', 'spawn.launch.py')),
        launch_arguments={'namespace': namespace,
                          'use_sim_time': use_sim_time,
                          'robot_name': robot_name,
                          'robot_xacro': robot_xacro,
                          'x_pose': pose['x'],
                          'y_pose': pose['y'],
                          'z_pose': pose['z'],
                          'roll': pose['R'],
                          'pitch': pose['P'],
                          'yaw': pose['Y']}.items())


    clock_bridge = Node(
        condition=IfCondition(use_clock),
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'
        ],
        output='screen'
    )

    exploration = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(exploration_launch, 'explore.launch.py')
        ),
        launch_arguments={
            'namespace': namespace
        }.items()
    )

    ld = LaunchDescription()

    ld.add_action(declare_namespace_cmd)
    ld.add_action(declare_use_sim_time_cmd)

    ld.add_action(declare_rviz_config_file_cmd)
    ld.add_action(declare_use_simulator_cmd)
    ld.add_action(declare_use_clock_cmd)
    ld.add_action(declare_use_robot_state_pub_cmd)
    ld.add_action(declare_use_rviz_cmd)
    ld.add_action(declare_world_cmd)
    ld.add_action(declare_robot_name_cmd)
    ld.add_action(declare_robot_xacro_cmd)

    ld.add_action(gazebo)
    ld.add_action(gz_robot)

    ld.add_action(clock_bridge)

    ld.add_action(start_robot_state_publisher_cmd)
    ld.add_action(start_slam)
    ld.add_action(start_nav2)
    ld.add_action(rviz_cmd)

    return ld