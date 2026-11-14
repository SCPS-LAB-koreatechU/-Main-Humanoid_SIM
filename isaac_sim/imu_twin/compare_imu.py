#!/usr/bin/env python3
"""실물 /imu 와 Isaac Sim /sim/imu 비교 (시스템 ROS 2 Humble 에서 실행).

    python3 isaac_sim/imu_twin/compare_imu.py [--seconds 10]

출력: 두 자세 사이 각도 차이(deg), 중력 방향(가속도) 차이, 각속도 차이, 각 토픽 수신 주기.
"""
import argparse
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def q_of(m):
    o = m.orientation
    return np.array([o.w, o.x, o.y, o.z])


def ang_deg(q1, q2):
    d = abs(float(np.dot(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def vec(v):
    return np.array([v.x, v.y, v.z])


def unit_angle_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return float('nan')
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b) / (na * nb))))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=10.0)
    ap.add_argument('--real', default='/imu')
    ap.add_argument('--sim', default='/sim/imu')
    a = ap.parse_args()
    rclpy.init()
    n = Node('compare_imu')
    st = {'real': None, 'sim': None, 'nr': 0, 'ns': 0}
    rows = []

    def on_real(m):
        st['real'] = m
        st['nr'] += 1

    def on_sim(m):
        st['sim'] = m
        st['ns'] += 1
        r = st['real']
        if r is not None:
            rows.append((ang_deg(q_of(r), q_of(m)),
                         unit_angle_deg(vec(r.linear_acceleration), vec(m.linear_acceleration)),
                         np.linalg.norm(vec(m.linear_acceleration)),
                         np.linalg.norm(vec(r.angular_velocity) - vec(m.angular_velocity))))

    n.create_subscription(Imu, a.real, on_real, qos_profile_sensor_data)
    n.create_subscription(Imu, a.sim, on_sim, qos_profile_sensor_data)
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        rclpy.spin_once(n, timeout_sec=0.05)
    el = time.time() - t0
    print(f'rate: real {st["nr"] / el:.1f} Hz, sim {st["ns"] / el:.1f} Hz, pairs {len(rows)}')
    if rows:
        r = np.array(rows, dtype=float)
        lab = ['orientation diff [deg]', 'gravity dir diff [deg]', 'sim |acc| [m/s2]', 'gyro diff [rad/s]']
        for i, name in enumerate(lab):
            col = r[:, i][~np.isnan(r[:, i])]
            if col.size:
                print(f'{name:24s} mean {col.mean():8.3f}  p95 {np.percentile(col, 95):8.3f}  max {col.max():8.3f}')
        if st['real'] and st['sim']:
            print('last real wxyz', np.round(q_of(st['real']), 4))
            print('last sim  wxyz', np.round(q_of(st['sim']), 4))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
