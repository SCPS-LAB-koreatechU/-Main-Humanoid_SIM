import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_cfg = os.path.join(get_package_share_directory('bno08x_uno_bridge'),
                               'config', 'bno08x_uno.yaml')
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=default_cfg),
        Node(package='bno08x_uno_bridge', executable='bno08x_uno_bridge',
             name='bno08x_uno_bridge', output='screen',
             parameters=[LaunchConfiguration('config')]),
    ])
