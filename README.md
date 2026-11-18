# Humanoid_SIM

SCPS Lab 휴머노이드(Berkeley Humanoid Lite 기반) **시뮬레이션 작업 메인 저장소**.
실물 센서·로봇과 시뮬레이터(Isaac Sim)를 같은 ROS 2 토픽·좌표계로 잇는 것이 목표다.

## 구성

| 경로 | 하위 작업 | 상태 |
|---|---|---|
| [`imu/`](imu/README.md) | IMU(BNO08x) 실물 연동: Arduino Uno 경유 ROS 2 `/imu`, RViz 자세 확인, Isaac Sim 연동 준비 | 실물 동작 확인 |
| [`isaac_sim/`](isaac_sim/README.md) | Isaac Sim 5.1 장면·센서·ROS 2 — `imu_twin`(실물 IMU ↔ 시뮬 IMU 트윈, 보드·BHL) | 실물 비교 검증 |
| [`motion_tracking/`](motion_tracking/README.md) | 볼류메트릭 캡처 → BeyondMimic(mjlab) 모션 트래킹 학습 → sim2sim·실물 배포 (BHL 먼저, PANDORA 다음) | BHL 학습 중 |
| `docs/` | 저장소 공통 문서 | |

저장소 루트가 colcon 워크스페이스다. ROS 패키지가 아닌 폴더에는 `COLCON_IGNORE` 를 둔다.

## 빠른 시작

```bash
git clone --recurse-submodules https://github.com/SCPS-LAB-koreatechU/-Main-Humanoid_SIM.git ~/humanoid_sim
cd ~/humanoid_sim
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash

# IMU 자세를 RViz 로 보기 (Uno + GY-BNO08X 연결 상태에서)
ros2 launch bno08x_uno_bridge view_imu.launch.py
```

## 환경 (2026-11-15 기준)

| 항목 | 값 |
|---|---|
| OS / ROS 2 | Ubuntu 22.04, ROS 2 Humble |
| Isaac Sim | 로컬 5.1.0 (최신 릴리스 6.2.0, 2026-10) |
| GPU / 드라이버 | RTX 3060 Ti / 580.173.02 (Isaac Sim 6.x 시험 드라이버는 595.58.03) |

## 관련 저장소

- [`bno08x_ros2_driver`](https://github.com/SCPS-LAB-koreatechU/bno08x_ros2_driver) — 업스트림 BNO08x 드라이버 포크 (`imu/bno08x_ros2_driver` submodule)
- [`Berkeley-humanoid-lite`](https://github.com/SCPS-LAB-koreatechU/Berkeley-humanoid-lite) — `feature/zed2i-head-sensor` 에 머리 ZED 2i IMU 의 ROS 2 연동 선례
- `-Jeong-humanoid_FB_module_ws` — 모듈 명세 YAML → URDF 생성 (`head_zed2i.yaml` 센서 모듈 선례)
