from glob import glob
from setuptools import setup

package_name = 'bno08x_uno_bridge'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/urdf', glob('urdf/*.urdf')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + package_name + '/firmware/bno08x_uno_serial',
         glob('firmware/bno08x_uno_serial/*.ino')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='정찬우',
    maintainer_email='jeong510@koreatech.ac.kr',
    description='BNO08x IMU via Arduino Uno serial bridge',
    license='Apache-2.0',
    entry_points={'console_scripts': [
        'bno08x_uno_bridge = bno08x_uno_bridge.node:main',
    ]},
)
