#!/bin/bash
# Isaac Sim 5.1 파이썬 스크립트 실행기.
# ~/.bashrc 가 시스템 ROS 2 Humble(py3.10)을 source 하면 Isaac Sim 내장 rclpy(py3.11)와 충돌하므로
# ROS 관련 환경 변수를 지우고 Isaac Sim 내장 Humble 라이브러리를 쓴다. DDS(FastDDS)로 시스템 ROS 노드와 통신된다.
#   사용: isaac_sim/run_isaac.sh isaac_sim/imu_twin/imu_twin.py --scene board
ISAAC_DIR="${ISAAC_DIR:-$HOME/isaacsim-5.1}"
for v in ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH \
         PYTHONPATH LD_LIBRARY_PATH; do unset "$v"; done
source "$ISAAC_DIR/setup_ros_env.sh"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
exec "$ISAAC_DIR/python.sh" "$@"
