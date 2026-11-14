# IMU 연동 (BNO08x)

GY-BNO08X(BNO085) IMU 를 **Arduino Uno** 로 읽어 ROS 2 `sensor_msgs/Imu` 로 내보내는 하위 작업.
진행 기록·문제 해결 이력은 [`docs/BNO08X_BRINGUP.md`](docs/BNO08X_BRINGUP.md) 에 누적한다.

## 구성

| 경로 | 내용 |
|---|---|
| `bno08x_uno_bridge/` | ROS 2 패키지 (ament_python) |
| `bno08x_uno_bridge/firmware/bno08x_uno_serial/` | Uno 펌웨어 (SparkFun BNO080 라이브러리) |
| `bno08x_uno_bridge/urdf/gy_bno08x.urdf` | 보드 시각화 모델 (원점 = 칩 중심, 축 = 센서 축) |
| `bno08x_ros2_driver/` | 업스트림 드라이버 submodule. **Linux I2C 버스가 있는 보드용** (Uno 구성에선 사용 안 함) |
| `arduino/bno08x_i2c_scan/` | I2C 주소 스캔 스케치 |
| `tools/serial_check.py` | ROS 없이 펌웨어 출력(주기·체크섬·보정 정확도) 확인 |
| `tools/watch_imu.py` | 노드 실행 중 정확도·yaw·지자기 세기 1초 간격 출력 |
| `docs/BNO08X_BRINGUP.md` | 활성화 기록 (현재 상태 표 + 이슈 로그) |

## 하드웨어

```
GY-BNO08X           Arduino Uno R3
  VIN  ───────────  (5V 또는 3.3V — 모듈 레귤레이터 확인)
  GND  ───────────  GND
  SDA  ───────────  A4 (SDA)
  SCL  ───────────  A5 (SCL)
```
- I2C 주소 **0x4B** (이 모듈 기본값). 펌웨어 `BNO_ADDR` 에서 변경.
- 펌웨어가 Uno 내부 5 V 풀업을 끄고 모듈의 3.3 V 풀업만 사용한다.

## 실행

```bash
# 1) 펌웨어 업로드 (최초 1회, 노드는 꺼 둔 상태)
cd imu/bno08x_uno_bridge/firmware
arduino-cli lib install "SparkFun BNO080 Cortex Based IMU"
arduino-cli compile --fqbn arduino:avr:uno bno08x_uno_serial
arduino-cli upload  -p /dev/ttyACM0 --fqbn arduino:avr:uno bno08x_uno_serial

# 2) 노드
ros2 launch bno08x_uno_bridge bno08x_uno.launch.py     # /imu, /magnetic_field
ros2 launch bno08x_uno_bridge view_imu.launch.py       # + TF + 보드 모델 + RViz
```

| 토픽 | 타입 | 비고 |
|---|---|---|
| `/imu` | `sensor_msgs/Imu` | 100 Hz, frame `bno085`, orientation = Rotation Vector(ENU) |
| `/magnetic_field` | `sensor_msgs/MagneticField` | 50 Hz, **Tesla** (`magnetic_field_in_tesla: false` 면 µT) |
| TF `imu_world → bno085` | | `publish_tf: true` 일 때 (view_imu 가 켬) |

서비스 `/bno08x_uno_bridge/save_calibration` (std_srvs/Trigger) — 현재 보정값을 센서 플래시에 저장.
방향 정확도가 `high` 로 5 초 유지되면 자동 저장한다.

## 보정

전원 투입 후 센서를 들고 천천히 8자를 그리며 세 축을 10~20 초 돌린다. 노드 로그가
`low → medium → high` 로 바뀌고 `calibration (DCD) saved` 가 나오면 끝. 노드를 다시 켜도 센서는 리셋되지 않아 보정이 유지된다.

## 시험

```bash
cd imu/bno08x_uno_bridge && python3 -m pytest -q -p no:anyio test
```
