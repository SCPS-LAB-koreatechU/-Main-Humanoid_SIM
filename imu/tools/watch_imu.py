#!/usr/bin/env python3
"""ROS 토픽으로 방향 정확도·yaw·지자기 세기를 1초마다 출력 (브리지 노드 실행 중에 사용).

    python3 imu/tools/watch_imu.py [--seconds 10]
"""
import argparse
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, MagneticField


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=10.0)
    a = ap.parse_args()
    rclpy.init()
    n = Node('watch_imu')
    st = {'t': 0.0, 'mag': None}

    def on_mag(m):
        st['mag'] = (m.magnetic_field.x, m.magnetic_field.y, m.magnetic_field.z)

    def on_imu(m):
        now = time.time()
        if now - st['t'] < 1.0:
            return
        st['t'] = now
        q = m.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        b = st['mag']
        # 브리지 기본은 Tesla. 1e-3 보다 크면 uT 로 발행 중인 것으로 간주
        bn = math.sqrt(sum(v * v for v in b)) if b else 0.0
        bn_ut = bn if bn > 1e-3 else bn * 1e6
        print(f"{time.strftime('%T')} est {math.sqrt(m.orientation_covariance[0]):.3f} rad  "
              f"yaw {yaw:7.2f} deg  |B| {bn_ut:5.1f} uT", flush=True)

    n.create_subscription(Imu, 'imu', on_imu, 10)
    n.create_subscription(MagneticField, 'magnetic_field', on_mag, 10)
    end = time.time() + a.seconds
    while time.time() < end and rclpy.ok():
        rclpy.spin_once(n, timeout_sec=0.1)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
