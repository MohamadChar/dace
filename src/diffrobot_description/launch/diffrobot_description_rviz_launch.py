import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument, GroupAction, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetRemap
import xacro
 
 
def diffrobot_rviz_launch_setup(context, *args, **kwargs):
    
    robot_namespace = LaunchConfiguration('robot_namespace',default='')
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
 
    robot_namespace_arg = DeclareLaunchArgument('robot_namespace', default_value=robot_namespace)
    
    rviz2 = GroupAction(
      actions=[
        Node(
          package='rviz2',
          executable='rviz2',
          namespace=robot_namespace,
          output='screen',
          arguments=['-d', os.path.join(get_package_share_directory('diffrobot_description'), 'rviz', 'diffrobot_description_example.rviz')],
          parameters=[
              {'use_sim_time': use_sim_time}        
          ],
          remappings=[
                ('/tf', 'tf'),
                ('/tf_static', 'tf_static'),
          ],           
        )  
      ]
    )

    return [
        robot_namespace_arg,
        rviz2
    ]

def generate_launch_description():
    return LaunchDescription([
        OpaqueFunction(function=diffrobot_rviz_launch_setup)
    ])