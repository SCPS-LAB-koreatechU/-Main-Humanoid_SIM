#!/usr/bin/env python3
"""Uno 펌웨어 출력을 ROS 없이 직접 확인 (주기, 체크섬, 보정 정확도, 최신 값).

    python3 imu/tools/serial_check.py [--port /dev/ttyACM0] [--seconds 8]

주의: 포트를 열면 Uno 가 리셋된다(센서는 리셋 안 됨). 브리지 노드가 켜져 있으면 포트가 잠겨 있으니 먼저 끈다.
"""
import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bno08x_uno_bridge'))
import serial  # noqa: E402
from bno08x_uno_bridge.protocol import FrameParser, ImuFrame, MagFrame, StatusFrame  # noqa: E402

ACC = ('unreliable', 'low', 'medium', 'high')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default='/dev/ttyACM0')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--seconds', type=float, default=8.0)
    a = ap.parse_args()

    ser = serial.Serial(a.port, a.baud, timeout=0.05)
    p = FrameParser()
    n_imu = n_mag = 0
    t_ready = None
    imu = mag = None
    next_print = 0.0
    t0 = time.time()
    while time.time() - t0 < a.seconds:
        for f in p.feed(ser.read(256)):
            t = time.time() - t0
            if isinstance(f, StatusFrame):
                extra = ''
                if f.code == 1:
                    t_ready = t
                    extra = ' (센서 리셋 없이 재접속)' if f.b == 1 else ' (센서 리셋됨)'
                print(f'{t:5.1f}s STATUS {f.name}{extra}')
            elif isinstance(f, ImuFrame):
                imu = f
                if t_ready is not None:
                    n_imu += 1
                if t >= next_print:
                    ms = ACC[mag.status] if mag else '-'
                    print(f'{t:5.1f}s orientation {ACC[f.quat_status]:10s} est {f.quat_acc_rad:5.3f} rad | '
                          f'mag {ms:10s} gyro {ACC[f.gyro_status]:10s} accel {ACC[f.accel_status]}')
                    next_print = t + 2.0
            elif isinstance(f, MagFrame):
                mag = f
                if t_ready is not None:
                    n_mag += 1
    el = (time.time() - t0) - (t_ready or 0.0)
    print(f'\nrate (ready 이후): imu {n_imu / el:.1f} Hz, mag {n_mag / el:.1f} Hz | '
          f'bad checksum {p.bad_checksum}, unknown {p.unknown_type}')
    if imu:
        q = imu.quat_xyzw
        print('quat xyzw', [round(x, 4) for x in q], 'norm', round(math.sqrt(sum(x * x for x in q)), 4))
        print('gyro rad/s', [round(x, 4) for x in imu.gyro],
              '| accel m/s2', [round(x, 3) for x in imu.accel],
              '|a|', round(math.sqrt(sum(x * x for x in imu.accel)), 3))
    if mag:
        print('mag uT', [round(x, 2) for x in mag.field_ut],
              '|B|', round(math.sqrt(sum(x * x for x in mag.field_ut)), 1))


if __name__ == '__main__':
    main()
