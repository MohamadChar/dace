import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import PushROSNamespace
from launch.actions import GroupAction

def generate_launch_description():

    decen_dir = get_package_share_directory('diffrobot_decentralized')
    namespace = LaunchConfiguration('namespace')
    use_sim_time = LaunchConfiguration('use_sim_time')

    declare_namespace_cmd = DeclareLaunchArgument(
        'namespace',
        default_value='',
        description='Robot namespace'
    )
    declare_use_sim_time_cmd = DeclareLaunchArgument(
        'use_sim_time',
        default_value='True',
        description='Whether to use simulation time'
    )

    nav2_params_file = os.path.join(
        get_package_share_directory('diffrobot_decentralized'),
        'config',
        'nav2_params.yaml'
    )

    nav2 = GroupAction([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(decen_dir, 'launch', 'nav2_bringup.launch.py')
            ),
            launch_arguments={
                'use_sim_time': use_sim_time,
                'params_file': nav2_params_file,
                'use_composition': 'True',
                'use_docking': 'False',
                'use_localization': 'False',
                'namespace': namespace
            }.items()
        )
    ])

    return LaunchDescription([
        declare_namespace_cmd, 
        declare_use_sim_time_cmd,
        nav2
    ])