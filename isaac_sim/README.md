# Isaac Sim

Isaac Sim 5.1 장면·센서·ROS 2 연동. 실행은 항상 `run_isaac.sh` 로 한다
(`~/.bashrc` 의 시스템 ROS 2(py3.10) 환경을 지우고 Isaac Sim 내장 Humble rclpy(py3.11)를 쓰기 위해).

## imu_twin — 실물 IMU 디지털 트윈

실물 `/imu`(imu/bno08x_uno_bridge)의 자세·각속도를 시뮬레이터 속 물체에 적용하고, 그 물체에 붙인
Isaac Sim IMU 센서(`isaacsim.sensors.physics`) 값을 OmniGraph `ROS2PublishImu` 로 `/sim/imu` 에 발행한다.

```bash
# 터미널 1: 실물 IMU
ros2 launch bno08x_uno_bridge bno08x_uno.launch.py

# 터미널 2: Isaac Sim (GUI). --headless 로 창 없이도 가능
isaac_sim/run_isaac.sh isaac_sim/imu_twin/imu_twin.py --scene board   # 보드(센서) 하나
isaac_sim/run_isaac.sh isaac_sim/imu_twin/imu_twin.py --scene bhl     # BHL 로봇 몸통에 장착

# 터미널 3: 비교 (시스템 ROS)
python3 isaac_sim/imu_twin/compare_imu.py --seconds 10
```

| 옵션 | 내용 |
|---|---|
| `--scene board/bhl/pandora` | 보드 단독 / BHL 로봇 / 전신(PANDORA 하체 + v1arm 상체, `robots/pandora_v1arm`) |
| `--imu-mount pelvis/torso` | pandora: 골반 `imu_link`(학습 정책 기준 위치) / 상체 `upper_imu`(BHL 과 같은 위치) |
| `--no-real` | 실물 없이 정해진 동작(z 0.5 rad/s 회전 + 0.6 rad 기울임) — 센서 자체 검증용 |
| `--imu-on-link` | bhl: URDF `imu` 링크에 직접 장착 (기본은 base + 오프셋, 아래 참고) |
| `--duration N` | N 초 후 종료 (첫 렌더 스텝의 셰이더 컴파일 시간은 제외) |

좌표계: 시뮬레이터 world = 실물 기준계 ENU(x 동, y 북, z 위). BHL 은 센서 축 = 몸통 축(x 전방, z 위)으로 장착했다고 가정하고
base 자세 = 실물 쿼터니언. IMU 위치는 URDF `base → imu_2 → imu` = (0.0617, 0, 0.685) m.

### 검증 결과 (2026-11-15, RTX 3060 Ti, 헤드리스)

| 시험 | 자세 차이 평균/최대 | 각속도 | 가속도 크기 |
|---|---|---|---|
| board, 실물 정지 | 0.22° / 1.0° | 차이 0 | 9.810 |
| board, `--no-real` | — | 0.500 (명령 0.5) | 9.810 |
| bhl, `--no-real` | — | 0.499~0.504, x·y ±0.03 | 9.28~10.44 |
| bhl, 실물 정지 | 0.26° / 1.1° | 차이 0.02 rad/s | 9.84 (중력 방향 차 4°) |

`/sim/imu` 약 97 Hz, 헤드리스 렌더 약 35 steps/s. 첫 실행은 셰이더 컴파일로 약 3 분.

### 전신(pandora) 장면 — 2026-12-02 추가

```bash
isaac_sim/run_isaac.sh robots/pandora_v1arm/tools/urdf_to_usd.py      # 처음 한 번 (USD 는 git 에 없음, 약 20 s)
isaac_sim/run_isaac.sh isaac_sim/imu_twin/imu_twin.py --scene pandora [--imu-mount torso]
```

- `base_link` 전방이 −y 라서 센서(x 전방) = base_link 를 z 로 −90° 돌린 축. base 자세 = 실물 쿼터니언 ⊗ 장착 회전⁻¹ 로 넣는다.
- 허리 관절을 영점에 고정하므로 상체 IMU 축도 같은 방향(x 전방).

| 시험 (`--no-real`, 헤드리스) | 명령 대비 자세 차 | 각속도 | 가속도 크기 | `/sim/imu` (시스템 ROS) |
|---|---|---|---|---|
| pelvis | 0.2° 이하 | 0.500 (명령 0.5), x 0.002 | 9.809~9.812 | — |
| torso | 0.2° 이하 | 0.500, x 0.002 | 9.811 | 93.8 Hz |

실물 IMU(Uno)를 연결한 비교는 아직 안 함 (이날 /dev/ttyACM0 없음). 실물 IMU 를 로봇 어디에 어떤 방향으로 달지 정해지면 `--imu-mount` 값과 오프셋을 맞춘다.

### 겪은 문제
- `~/.bashrc` 가 시스템 ROS 를 source → Isaac Sim 내장 rclpy 와 충돌 → `run_isaac.sh` 에서 ROS 환경 변수 제거.
- `OnPhysicsStep` 노드는 on-demand 그래프에서만 동작 (`pipeline_stage=ONDEMAND`).
- 이름 검색에서 고정 관절 `/World/BHL/joints/imu` 를 링크로 착각 → 관절 제외·강체만 검색.
- URDF 의 `imu` 링크는 **질량 1e-9 kg** 강체로 들어와 관절 해석이 불안정 → 10 g 로 보정, 센서는 base 에 오프셋으로 장착.
- base 원점이 발바닥 높이라 지면에서 회전시키면 다리가 바닥과 충돌 → 1.2 m 공중에 띄움, 팔다리 관절은 매 스텝 영점 고정.
- 매 스텝 자세를 순간이동시키는 방식이라 센서가 빨리 움직일 때는 지연만큼 차이가 커진다(정지·저속 비교용).
