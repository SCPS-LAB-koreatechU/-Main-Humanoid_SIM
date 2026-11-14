"""센서 + RViz 자세 확인: ros2 launch bno08x_uno_bridge view_imu.launch.py
imu_world(ENU: x=동, y=북, z=위) 기준으로 GY-BNO08X 보드 모델이 센서를 따라 회전한다."""
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('bno08x_uno_bridge')
    with open(os.path.join(share, 'urdf', 'gy_bno08x.urdf')) as f:
        urdf = f.read()
    return LaunchDescription([
        DeclareLaunchArgument('config', default_value=os.path.join(share, 'config', 'bno08x_uno.yaml')),
        DeclareLaunchArgument('rviz', default_value='true'),
        Node(package='bno08x_uno_bridge', executable='bno08x_uno_bridge',
             name='bno08x_uno_bridge', output='screen',
             parameters=[LaunchConfiguration('config'), {'publish_tf': True}]),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': urdf}]),
        Node(package='rviz2', executable='rviz2', output='log',
             arguments=['-d', os.path.join(share, 'rviz', 'imu_view.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz'))),
    ])
