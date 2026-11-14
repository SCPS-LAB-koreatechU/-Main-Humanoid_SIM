# BNO08x ROS 2 드라이버 활성화 기록

BNO085/BNO086 IMU를 ROS 2(Humble)에서 쓰기까지 겪은 일을 정리하는 문서.
새 이슈는 **이슈 로그**에 추가하고, 해결되면 상태를 바꾸고 **현재 상태**를 갱신한다.

---

## 1. 현재 상태 (마지막 갱신: 2026-11-14)

| 항목 | 상태 | 비고 |
|---|---|---|
| 소스 클론 | ✅ | `imu/bno08x_ros2_driver` (연구실 포크 submodule, 커밋 `1206976`) |
| 빌드 | ✅ | `colcon build --packages-select bno08x_driver`, 경고 없이 5.8 s |
| 센서 하드웨어 연결 | ✅ | 인식된 Uno R3(`/dev/ttyACM0`)로 센서 이전. 미인식 Uno 1대는 불량 의심 → [004] |
| I2C 장치 인식 | ✅ | **`0x4B`** 에서 응답, SHTP 광고 패킷 정상 → [006] |
| Uno 펌웨어 | ✅ | `bno08x_uno_bridge/firmware/bno08x_uno_serial` 업로드, 플래시 43%·RAM 38% → [007] |
| 노드 실행 (`bno08x_uno_bridge`) | ✅ | 업스트림 `bno08x_driver` 대신 사용 (Uno 구성) → [005][007] |
| `/imu`, `/magnetic_field` 토픽 수신 | ✅ | 정상상태 imu **98.9 Hz**, mag **47.5 Hz**, 체크섬 오류 0 (부팅 직후 0~2) |
| 센서 캘리브레이션 (방향 정확도) | ✅ | `high` 0.09~0.15 rad, 센서 플래시 자동 저장, 재시작해도 유지 → [008] |
| 리셋 없는 재접속 | 🟡 | 가끔 실패 → [013] |
| 결선 안정성 | 🟡 | 손에 들고 움직일 때 I2C 끊김 1회 의심 → [009] |
| RViz 자세 시각화 | ✅ | `view_imu.launch.py` — imu_world(ENU)→bno085 TF + GY-BNO08X 보드 URDF, 31 fps → [010] |
| 5 V 내부 풀업 차단 | ✅ | 펌웨어에서 끔, 모듈 3.3 V 풀업으로 정상 동작 → [010] |
| 프레임 정렬 (로봇 장착 방향·TF) | ⬜ | |
| 쿼터니언 발행 확인 | ✅ | `/imu` orientation (ROS 순서 x,y,z,w), |q|=1.0000, 100 Hz → [014] |
| Isaac Sim IMU (5.1) | ✅ | 트윈: 실물↔시뮬 자세 차 0.22°(보드)·0.26°(BHL) → [015], `isaac_sim/README.md` |

---

## 2. 환경

| 항목 | 값 |
|---|---|
| 호스트 | `jm-ubuntu` (사용자 scps-ubuntu1, Ubuntu 22.04, kernel 6.8.0-138) |
| ROS 2 | Humble (`/opt/ros/humble`) |
| 저장소 / 워크스페이스 | `SCPS-LAB-koreatechU/-Main-Humanoid_SIM` → 로컬 `~/humanoid_sim` (저장소 루트 = colcon 워크스페이스, 이 문서는 `imu/docs/`) |
| 패키지 이름 | `bno08x_driver` (레포 이름과 다름) |
| 업스트림 | https://github.com/bnbhat/bno08x_ros2_driver |
| 센서 | BNO08x, **이 보드는 `0x4B`** (기본 `0x4A`, ADR High 면 `0x4B`) |
| 센서 모듈 | **GY-BNO08X** (3.3 V 칩, 모듈에 I2C 풀업 내장 확인) |
| 중계 보드 | Arduino Uno R3 정품, serial `5573631323835181C121`, `/dev/ttyACM0` |
| 인터페이스 | I2C만 구현됨 (UART·SPI는 코드에 자리만 있음) |

---

## 3. 빠른 실행 절차

### 3-A. 현재 구성 (Uno 경유) ← 지금은 이것을 사용
```bash
cd ~/humanoid_sim
source /opt/ros/humble/setup.bash
colcon build --packages-select bno08x_uno_bridge
source install/setup.bash
ros2 launch bno08x_uno_bridge bno08x_uno.launch.py
# 설정: imu/bno08x_uno_bridge/config/bno08x_uno.yaml (port 는 by-id 경로)

# ROS 없이 펌웨어 출력 확인 / 노드 실행 중 정확도·yaw 보기
python3 imu/tools/serial_check.py
python3 imu/tools/watch_imu.py

# RViz 로 자세 보기 (브리지 + TF + 보드 모델 + RViz 한 번에)
ros2 launch bno08x_uno_bridge view_imu.launch.py

# 펌웨어 재업로드 (센서 주소·프레임 바꿀 때)
cd ~/humanoid_sim/imu/bno08x_uno_bridge/firmware
arduino-cli compile --fqbn arduino:avr:uno bno08x_uno_serial
arduino-cli upload  -p /dev/ttyACM0 --fqbn arduino:avr:uno bno08x_uno_serial
```
> 노드가 실행 중이면 포트를 쥐고 있으므로 업로드 전에 노드를 끈다.

### 3-B. 업스트림 드라이버 (Linux I2C 버스가 있는 보드에서)

```bash
# 빌드 (submodule 받기: git submodule update --init)
cd ~/humanoid_sim
source /opt/ros/humble/setup.bash
colcon build --packages-select bno08x_driver
source install/setup.bash

# 실행 (설정: imu/bno08x_ros2_driver/config/bno085_i2c.yaml)
ros2 launch bno08x_driver bno085_i2c.launch.py

# 다른 버스로 바로 실행
ros2 run bno08x_driver bno08x_driver --ros-args \
  -p i2c.bus:=/dev/i2c-N -p i2c.address:=0x4A

# 확인
ros2 topic list
ros2 topic hz /imu
ros2 topic echo /imu --once
```

> yaml 을 고친 경우 다시 빌드해야 install 쪽에 반영된다(`--symlink-install` 로 빌드하면 불필요).

---

## 4. 업스트림 `bno08x_driver` 파라미터 (코드 기준)

> Uno 브리지 파라미터는 `src/bno08x_uno_bridge/config/bno08x_uno.yaml` 주석 참고 (port, baud, frame_id, publish.*, magnetic_field_in_tesla, 공분산).

| 파라미터 | 기본값 | 비고 |
|---|---|---|
| `frame_id` | `bno085` | |
| `i2c.enabled` | `true` | |
| `i2c.bus` | `/dev/i2c-7` | ⚠ README 에는 `i2c.device` 로 적혀 있으나 **코드는 `i2c.bus`** 를 읽음 |
| `i2c.address` | `"0x4A"` | 문자열 |
| `publish.imu.enabled` / `.rate` | `true` / `100` | 최대 400 Hz (100 Hz 초과는 호스트 성능에 좌우) |
| `publish.magnetic_field.enabled` / `.rate` | `true` / `100` | 최대 100 Hz |

---

## 5. 이슈 로그

형식: `### [번호] 제목 — 상태(열림/해결/보류) — 날짜`
→ **증상 / 원인 / 조치 / 확인 방법** 순서로 적는다.

### [001] README 와 코드의 I2C 장치 파라미터 이름 불일치 — 해결(인지) — 2026-11-14
- **증상**: README 예시는 `i2c.device: "/dev/i2c-18"`, 동봉 yaml 과 코드는 `i2c.bus`.
- **원인**: README 가 갱신되지 않음 (`src/bno08x_ros.cpp:78,131`).
- **조치**: 설정에는 반드시 `i2c.bus` 를 쓴다. `i2c.device` 로 쓰면 무시되고 기본값 `/dev/i2c-7` 이 쓰인다.

### [002] 이 PC에는 센서를 붙일 I2C 버스가 없음 — 우회(Uno 경유, [007]) — 2026-11-14
- **증상**: `/dev/i2c-0`~`6` 만 존재. 기본값 `/dev/i2c-7` 없음.
- **원인**: 기존 버스는 메인보드 SMBus(`i2c-0`, I801) 와 NVIDIA GPU 의 DDC 버스(`i2c-1`~`6`)뿐. 외부 센서용이 아님 — **여기에 i2cdetect/쓰기 금지** (모니터·SMBus 장치 오동작 위험).
- **조치 후보**:
  1. 로봇 컴퓨터(TX2/Jetson 등)의 헤더 I2C 핀에 연결 → 해당 보드에서 빌드·실행
  2. USB-I2C 어댑터(CP2112, MCP2221, CH341 등) 사용 → 새로 생기는 `/dev/i2c-N` 을 `i2c.bus` 에 지정
- **확인 방법**: 연결 후 `for d in /sys/bus/i2c/devices/i2c-*; do echo "$d $(cat $d/name)"; done` 로 새 버스 찾기 → `sudo i2cdetect -y N` 에서 `4a` 확인.

### [003] I2C 장치 권한 / 도구 미설치 — 보류(Uno 구성에선 불필요) — 2026-11-14
- **증상**: `/dev/i2c-*` 가 `crw------- root root`, 사용자에 `i2c` 그룹 없음, `i2cdetect` 미설치.
- **조치(필요 시)**:
  ```bash
  sudo apt install i2c-tools
  sudo groupadd -f i2c && sudo usermod -aG i2c $USER
  echo 'KERNEL=="i2c-[0-9]*", GROUP="i2c", MODE="0660"' | sudo tee /etc/udev/rules.d/99-i2c.rules
  sudo udevadm control --reload && sudo udevadm trigger   # 그룹 반영은 재로그인 후
  ```

### [004] Arduino Uno 를 꽂았는데 PC가 USB 장치로 인식 못 함 — 해결(보드 교체) — 2026-11-14
- **증상**: `lsusb` 에 Arduino(2341:xxxx) / CH340(1a86:7523) 없음, `/dev/ttyACM*`·`/dev/ttyUSB*` 없음, `arduino-cli board list` 에 `/dev/ttyS0` 만 보임.
- **원인 후보**: ① 충전 전용 USB 케이블 ② 다른 PC/허브에 연결됨 ③ 허브 전원 부족 ④ Uno 쪽 USB 칩 문제
- **조치**: 데이터 케이블로 바꿔 PC 본체 포트에 직접 연결 → `lsusb`, `ls /dev/ttyACM* /dev/ttyUSB*` 재확인.
- **2026-11-14 23:22 재시도(케이블 교체)**: 여전히 미인식. 커널 로그 6시간 분에 Arduino 관련 이벤트가 **하나도 없음** — 열거 실패 메시지(`device descriptor read error`)조차 없어 전기적으로 USB 연결이 안 된 상태. 23:17 의 이벤트는 키보드·마우스 허브 재연결뿐. 이 세션의 호스트명은 `jm-ubuntu`.
  - 다음 확인: Uno 를 꽂은 PC 가 이 PC(`jm-ubuntu`)가 맞는지 / Uno 전원 LED(ON) 켜짐 여부 / 다른 USB 포트 / 센서 결선을 뺀 Uno 단독 연결(결선 단락 시 Uno 가 USB 를 못 올릴 수 있음)
- **23:24 재시도(포트 변경)**: 또 미인식. 다시 꽂을 때마다 재연결된 것은 **키보드·마우스가 달린 VIA USB2.0 허브(2109:2822)뿐**(1-1 → 1-2 로 이동). Arduino 쪽 이벤트는 여전히 0건 → 옮겨 꽂은 케이블이 Uno 가 아니라 이 허브일 가능성, 또는 Uno 가 그 허브 아래에 있으나 전혀 응답하지 않을 가능성.
- **23:26 재시도(본체 포트에 Uno 단독 직결)**: 미인식, 커널 이벤트 0건(마지막 USB 이벤트 23:24 허브). 세션은 로컬(SSH 아님, 호스트 `jm-ubuntu`). → PC 쪽 문제 아님. 남은 원인: 케이블(교체한 것도 충전 전용일 가능성) 또는 Uno USB 칩/퓨즈 불량. ON LED 상태로 구분 필요.
- **23:27 ON LED 켜짐 확인**: 전원(VBUS/GND)은 들어오지만 데이터선(D+/D−) 신호가 전혀 없음 → 데이터 안 되는 케이블일 가능성이 가장 큼. 다음: 데이터 전송이 확인된 USB-B 케이블로 교체. 그래도 안 되면 Uno USB 칩(16U2/CH340) 불량 → 다른 Uno.
- **23:36 세 번째 케이블 + 실시간 감시 중 재연결**: 커널 USB 이벤트 0건(열거 시도 흔적조차 없음). 케이블 3종·포트 3곳·허브 없이 직결·ON LED 켜짐 → **Uno 의 USB-시리얼 칩(16U2/CH340) 불량 또는 USB 커넥터 데이터 핀 불량이 유력**. 같은 포트에 휴대폰/USB 메모리 대조 시험으로 포트 정상 여부 확인 필요.
- **23:44 Uno 2대 동시 연결**: **1대 인식 성공** — 정품 Uno R3 (2341:0043), USB 1-7, `/dev/ttyACM0`, serial `5573631323835181C121`, by-id `/dev/serial/by-id/usb-Arduino__www.arduino.cc__0043_5573631323835181C121-if00`, arduino-cli FQBN `arduino:avr:uno`. 나머지 1대는 여전히 이벤트 0건 → 이전 보드의 USB 불량 가능성 더 높아짐(어느 보드가 인식됐는지 확인 필요).
- **참고**: 사용자 계정은 이미 `dialout` 그룹이라 포트가 생기면 권한 문제는 없음. arduino-cli 1.5.1 + arduino:avr 1.8.8 설치되어 있음.

### [005] Uno 구성에서는 업스트림 드라이버를 그대로 쓸 수 없음 — 해결(브리지로 대체, [007]) — 2026-11-14
- **내용**: `bno08x_driver` 는 Linux `/dev/i2c-N` 이 있어야 동작하는데, Uno 는 USB-I2C 어댑터가 아니라 `/dev/ttyACM0` 시리얼 장치로만 보임. 드라이버의 UART 모드는 구현되어 있지 않음.
- **방향**: Uno 가 센서를 직접 읽음(SparkFun BNO080 라이브러리처럼 가벼운 것 — 2 KB RAM 제약) → 시리얼로 쿼터니언·각속도·가속도 전송 → PC 의 작은 ROS 2 브리지 노드가 `sensor_msgs/Imu` 로 발행. 토픽·프레임 이름은 업스트림 드라이버와 맞춤.
- **전압 주의**: BNO08x 는 3.3 V 칩. Uno 는 5 V 로직이므로 브레이크아웃에 레벨 시프터가 없다면 SDA/SCL 을 5 V 로 끌어올리면 안 됨(VIN·풀업 확인).

### [006] Uno 에서 BNO08x I2C 인식 확인 — 해결 — 2026-11-14
- **방법**: `imu/arduino/bno08x_i2c_scan` 스케치(전체 주소 스캔 + 0x4A/0x4B 에서 SHTP 헤더 4바이트 읽기), 100 kHz, 115200 bps.
- **결과**: 장치는 **`0x4B` 하나**. SHTP 헤더 `len=276 ch=0 seq=3,4,5…` → 채널 0(SHTP 명령) 광고 패킷, 센서 펌웨어 정상 동작.
- **주의**: 주소가 기본값 `0x4A` 가 아니라 **`0x4B`**(ADR/SA0 = High). 이후 펌웨어·설정 모두 0x4B 로.
- **재현**:
  ```bash
  cd ~/humanoid_sim/imu/arduino
  arduino-cli compile --fqbn arduino:avr:uno bno08x_i2c_scan
  arduino-cli upload -p /dev/ttyACM0 --fqbn arduino:avr:uno bno08x_i2c_scan
  python3 -c "import serial;s=serial.Serial('/dev/ttyACM0',115200,timeout=1);[print(s.readline().decode().rstrip()) for _ in range(10)]"
  ```

### [007] Uno 시리얼 브리지 구현 및 실물 검증 — 해결 — 2026-11-14
- **구성**: `imu/bno08x_uno_bridge` (ament_python)
  - `firmware/bno08x_uno_serial/` — SparkFun BNO080 라이브러리 1.1.12, I2C 400 kHz, 115200 bps 바이너리 프레임(0xAA55 + type + len + payload + Fletcher-16). 리포트는 업스트림과 동일(Rotation Vector·가속도·보정 자이로 10 ms, 보정 지자기 20 ms). 500 ms 무데이터면 센서 재초기화. `R <imu_ms> <mag_ms>` 명령으로 주기 변경.
  - `bno08x_uno_bridge/protocol.py` — 프레임 파서(ROS 무관), `test/test_protocol.py` 2/2 통과
  - `bno08x_uno_bridge/node.py` — `/imu`(sensor_msgs/Imu), `/magnetic_field`, frame_id `bno085`. 열면 Uno 리셋 → ready 수신 후 파라미터의 rate 전송. 포트 끊기면 1 s 마다 재접속.
- **실측**: imu 98.9 Hz / mag 47.5 Hz, 체크섬 오류 0 (포트 열 때 부트로더 잔여 바이트로 0~2건은 정상). 자이로 매 프레임 갱신 100 %, 가속도 90 %(SparkFun 라이브러리가 한 패킷에 묶인 리포트 중 첫 번째만 처리 → 나머지 10 %는 직전 값 재사용). 정지 상태 |a| = 9.79 m/s².
- **업스트림과 다른 점**:
  - `magnetic_field` 를 **Tesla** 로 발행(메시지 정의 준수). 업스트림처럼 µT 로 받으려면 `magnetic_field_in_tesla: false`.
  - 공분산 채움: orientation = (센서 추정 정확도 rad)², 자이로·가속도·지자기는 파라미터 고정값.
  - 타임스탬프는 PC 수신 시각(업스트림과 동일 방식), USB 지연 수 ms 포함.
- **겪은 문제**:
  - 자이로가 `0.0` 으로 찍힘 → 고장 아님. 정지 시 값이 분해능(1/512 ≈ 0.002 rad/s) 미만이라 0. 실측 42 % 프레임은 0 이 아님.
  - Ctrl-C 종료 시 `RCLError: publisher's context is invalid` 스택트레이스 → 시리얼 스레드가 rclpy 종료 후에도 publish 하던 것. `rclpy.ok()` 검사·예외 처리로 수정, 깨끗하게 종료 확인.
  - `pytest` 가 `~/.local` 의 anyio 플러그인 때문에 실패 → `python3 -m pytest -p no:anyio` 로 실행.
  - `ros2 topic hz` 를 `timeout` 으로 감싸면 출력이 버퍼에 남아 안 보임 → 노드의 10 초 통계 로그(`rx imu … Hz`)로 확인.

### [008] 방향 정확도 `unreliable` (3.14 rad) — 해결(보정·플래시 저장)  — 2026-11-14
- **증상**: 시작 후 계속 `orientation accuracy: unreliable`, orientation 공분산 π² ≈ 9.87, 지자기 accuracy 0.
- **원인**: 전원 투입 직후 지자기 미보정. Rotation Vector 는 지자기로 방위(yaw)를 잡으므로 지자기가 보정돼야 정확도가 올라감.
- **조치**: 센서를 들고 천천히 8자를 그리며 세 축 모두 돌리기(10~20 초). 노드 로그에서 `low → medium → high` 로 바뀌는지 확인. 모터·금속 근처면 잘 안 올라감.
- **2026-11-15 00:0x 1차 8자 보정 → 사라짐**: 사용자가 8자로 돌린 직후 첫 프레임은 **`high` (0.234 rad)** → 보정 자체는 성공. 그러나 확인하려고 포트를 열자 Uno 가 리셋(DTR)되고 펌웨어 `setup()` 의 `imu.begin()` 이 **센서를 소프트 리셋** → 실행 중 보정이 날아가 다시 `unreliable`. 지자기만 플래시에 있던 값으로 4 초 뒤 `medium`.
- **원인**: SparkFun `BNO080::begin()` 이 항상 `softReset()` 호출. 노드를 켤 때마다 센서 보정 초기화.
- **조치(펌웨어·노드 수정)**:
  1. `attachSensor()` — 부팅 시 먼저 제품 ID 요청을 보내 센서가 응답하면 **리셋 없이** 리포트만 다시 켬. 실패할 때만 `begin()`(리셋). (라이브러리 private 멤버 접근을 위해 include 앞뒤 `#define private public`)
  2. `S` 명령 → `saveCalibration()`(SH-2 Save DCD, 센서 플래시 저장). 노드 서비스 `/bno08x_uno_bridge/save_calibration` (std_srvs/Trigger).
  3. 자동 저장: 방향 정확도 `high` 가 `auto_save_calibration_after`(기본 5 s) 유지되면 세션당 1회 저장.
- **검증**: 노드 2회 연속 재시작 → 둘 다 `attached without sensor reset (runtime calibration kept)`, 정확도 `low 1.13 rad` 그대로 유지. 서비스 호출 → `calibration (DCD) saved` 확인.
  - ⚠ 서비스 시험 중 정확도 `low` 상태의 보정이 한 번 플래시에 저장됨 → 이후 `high` 자동 저장으로 덮어써야 함.
- **2026-11-14 23:57~23:59 2차 8자 보정(노드 켜 둔 상태)**: `unreliable → low → medium`(23:57:47), 이후 통신 끊김([009]) 복구 뒤 **`high` (0.09~0.15 rad ≈ 5~9°)** → 5 s 유지 후 `auto-saving calibration` → `calibration (DCD) saved` 확인 ([007]의 low 저장분 덮어씀).
- **재시작 검증**: 노드 재시작 → `attached without sensor reset`, 첫 값 `high 0.144 rad` 유지.
- **관찰**: 지자기 크기 |B| ≈ 29~34 µT. 한국 지구자기장 전체 세기(약 50 µT)보다 작음 → 실내 금속·전자기기 영향 또는 지자기 보정 미완 가능성. 방위(yaw) 절대값이 중요하면 로봇 장착 위치에서 다시 보정할 것. 움직이는 중에는 정확도가 medium 으로 내려갔다 돌아오는 것이 정상.

### [009] 센서 통신 20 초 끊김 + 노드의 포트 재접속 반복 — 일부 해결 — 2026-11-14
- **증상**: 23:58:15 `watchdog re-init` 2회(센서 리포트 0.5 s 이상 끊김) → 23:58:20~33 `sensor begin failed` 반복, 노드는 `no data, reopening serial port` 를 4 초마다 반복 → 23:58:35 센서 리셋 후 복구(플래시 보정값으로 곧바로 medium).
- **원인 추정**: 센서를 손에 들고 돌리는 동안 점퍼선/브레드보드 접촉 불량으로 I2C 가 끊긴 것(그 전 장시간 정지 측정에선 0건). 확정은 못 함.
- **노드 쪽 문제**: Uno 가 상태 프레임(`begin failed`)을 보내며 살아 있는데도 IMU 데이터가 없다는 이유로 포트를 다시 열어 **Uno 를 계속 리셋**시키고 있었음 → 복구를 방해.
- **조치**: 재접속 기준을 "IMU 데이터 없음" → "Uno 로부터 아무 프레임도 없음" 으로 변경. IMU 만 끊기면 경고만 남기고 Uno 펌웨어의 재초기화를 기다림. 부팅 직후 경고가 뜨지 않도록 ready 이후에만 경고.
- **남은 일**: 결선 고정(납땜·커넥터, 선 짧게). 끊김이 반복되면 I2C 400 kHz → 100 kHz 로 낮추기 검토.

### [010] RViz 자세 확인 + 5 V 풀업 차단 — 해결 — 2026-11-15
- **RViz**: `rviz_imu_plugin`(imu_tools) 미설치 → 설치 없이 하는 방식으로 구현.
  - 브리지 파라미터 `publish_tf`(기본 false) → `imu_world → bno085` 회전 TF 발행. `imu_world` 는 BNO08x Rotation Vector 기준계 = ENU(x 동, y 북, z 위).
  - `urdf/gy_bno08x.urdf` — 보드 모양 단순 모델(3배 확대, 빨강 = +X, 초록 = +Y, 금색 = 핀 헤더), `robot_state_publisher` 로 표시.
  - `rviz/imu_view.rviz`, `launch/view_imu.launch.py`(`rviz:=false` 로 RViz 없이도 가능).
  - 확인: RViz 31 fps, 보드 모델이 센서 기울기를 따라감, `tf2_echo imu_world bno085` 정상.
- **5 V 풀업**: AVR `Wire.begin()` 이 SDA/SCL 내부 풀업(5 V)을 켬 → 3.3 V 칩에 과전압 쪽 바이어스. 펌웨어에서 `digitalWrite(SDA/SCL, LOW)` 로 끔. 모듈 자체 풀업(3.3 V)만으로 정상 통신 확인.
  - 남은 위험: Uno 출력 HIGH 는 쓰지 않으므로(I2C 는 오픈드레인) 이 조치로 충분. 다만 VIN 결선(5V/3.3V) 은 아직 미확인.

### [011] Isaac Sim 연동 검토 — 열림 — 2026-11-15
- **설치 상태**: `~/isaacsim-5.1` (5.1.0-rc.19), 확장 `isaacsim.sensors.physics`(IMU 센서), `isaacsim.ros2.bridge`, `isaacsim.ros2.urdf` 있음. Isaac Lab 3.0(Newton) 별도.
- **BHL 참고**: 공식 문서상 BNO085 는 "원래 쓰던" IMU, 현재는 IM10A(USB) 로 교체. 문서 수치: BNO085 가 노이즈는 더 적고(자이로 0.014 °/s RMS vs 0.028~0.07) 가속도 영점 드리프트는 큼(±150 mg vs ±20~40). 로컬 `Berkeley-Humanoid-Lite-Lowlevel/robot/imu.py` 는 IM10A 시리얼(460800) 을 읽고 정책에는 **쿼터니언 + 각속도**를 넣음.
- **2026-11-15 버전 확인**: 최신은 **Isaac Sim 6.2.0 (2026-10)**. 로컬 `~/isaacsim-5.1` 은 **5.1.0-rc.19** → 두 단계(6.0·6.1·6.2) 뒤처짐. `~/IsaacLab-3.0` 은 pyproject 에 `isaacsim[all,extscache]==6.2.0.0` 가 명시돼 있으나 `.venv` 에 isaacsim 은 설치돼 있지 않음(Newton 전용으로만 씀).
  - 6.x 요구사항: Ubuntu 22.04 지원은 유지되나 deprecated, 시험된 드라이버 **595.58.03** — 현재 **580.173.02**(5.1 때문에 다운그레이드한 것). 업그레이드 시 드라이버가 공용 위험 요소.
  - 6.2 변경 중 관련: `get_sensor_reading()` 이 live 버퍼 대신 스냅샷 반환, Newton 1.6.1, ROS 2 Humble/Jazzy 지원.
- **연구실 저장소 참고(SCPS-LAB-koreatechU)**:
  - `bno08x_ros2_driver` — bnbhat 원본 포크, 차이 0 (ahead 0 / behind 0).
  - `Berkeley-humanoid-lite` 의 `feature/zed2i-head-sensor` — 머리 ZED 2i 의 IMU 를 ROS 2 로 내보내는 선례(`humanoid_head/zed2i_x5/`). IMU 패키지를 같은 방식으로 둘 수 있음.
  - `-Jeong-humanoid_FB_module_ws/bhl_module_manager` — 모듈 명세 YAML → URDF 생성. `head_zed2i.yaml`(kind: sensor) 선례 → BNO08x 도 센서 모듈로 명세하면 URDF 반영 자동화 가능. 몸통 `torso_bhl.yaml` 은 base 좌표계(x 전방, z 위), 포트 S_R·S_L·N.
- **가능한 작업 후보**: ① 실물 센서 자세로 Isaac Sim 속 물체/로봇 몸통 회전(디지털 트윈) ② Isaac Sim IMU 센서를 BHL URDF 몸통에 달아 `/imu` 발행 → 실물과 같은 토픽·좌표로 비교 ③ BHL 정책 입력(쿼터니언·각속도)을 BNO085 로 공급하는 어댑터.

### [012] 저장소 이전: `-Main-Humanoid_SIM` 의 하위 작업으로 — 해결 — 2026-11-15
- 휴머노이드 시뮬레이션 메인 저장소 `SCPS-LAB-koreatechU/-Main-Humanoid_SIM`(private) 생성, IMU 연동은 `imu/` 하위 작업.
- 이동: `~/ros2_ws/src/bno08x_uno_bridge` → `imu/bno08x_uno_bridge`, `~/Arduino/bno08x_i2c_scan` → `imu/arduino/`, 이 문서 `~/ros2_ws/BNO08X_BRINGUP.md` → `imu/docs/`. 임시 확인 스크립트는 `imu/tools/serial_check.py`, `watch_imu.py` 로 정리.
- 업스트림 드라이버는 복사 대신 연구실 포크(`SCPS-LAB-koreatechU/bno08x_ros2_driver`)를 submodule 로 연결. `~/ros2_ws` 의 이전 사본·빌드 산출물은 삭제(사본이 두 곳에 남지 않도록).
- `imu/arduino`, `imu/tools`, `docs`, `isaac_sim` 에 `COLCON_IGNORE`.

### [013] 리셋 없이 재접속(attach)이 가끔 실패해 센서가 리셋됨 — 열림 — 2026-11-15
- **증상**: `serial_check.py` 실행 직후 노드를 켜자 `sensor was reset (calibration reloaded from sensor flash)` → 정확도 `low 1.4 rad` 로 떨어짐. 앞선 시험에선 연속 재시작 2회 모두 attach 성공.
- **추정**: Uno 를 짧은 간격으로 두 번 리셋 → I2C 전송 도중 끊겨 버스/센서 SHTP 상태가 꼬였거나, 흐르는 리포트 사이에서 제품 ID 응답을 40 패킷 안에 못 찾음.
- **영향**: 플래시에 저장된 보정이 다시 올라오므로 치명적이진 않지만, 방향 정확도는 다시 움직여야 올라감.
- **후보 조치**: attach 전에 I2C 버스 복구(SCL 9 클럭), 응답 탐색 횟수·시간 늘리기, 실패 원인을 STATUS 로 보고.

### [014] 쿼터니언(w,x,y,z) 발행 확인 — 해결 — 2026-11-15
- `/imu` 349 msg / 3.5 s(≈100 Hz), 발행자 1, frame `bno085`. 예: w 0.4741, x −0.2921, y −0.6491, z −0.5183, |q| = 1.0000. 정지 시 4번째 자리만 변동.
- **순서 주의**: ROS `geometry_msgs/Quaternion` 필드·`ros2 topic echo` 는 **x, y, z, w**. Isaac Sim Python API 는 **w, x, y, z**, OmniGraph `ROS2PublishImu` 입력은 IJKR(x,y,z,w). q 와 −q 는 같은 회전(Isaac 쪽은 w<0 로 나오기도 함).

### [015] Isaac Sim 5.1 IMU 센서 작동 확인 (디지털 트윈) — 해결 — 2026-11-15
- `isaac_sim/imu_twin/imu_twin.py`: 실물 `/imu` → 시뮬 물체 자세 → Isaac IMU 센서 → `/sim/imu`. `compare_imu.py` 로 비교.
- 결과·겪은 문제는 `isaac_sim/README.md` 에 정리 (보드 0.22°, BHL 0.26°, `--no-real` 각속도 오차 ≤0.03 rad/s).
- **URDF 반영 관련 발견**: BHL URDF 에 이미 `imu_2`(부품)·`imu`(프레임) 링크가 base 에서 (0.0617, 0, 0.68~0.685) m, 회전 없이 붙어 있음. 단 `imu` 링크 질량 1e-9 kg 은 Isaac Sim 관절 해석을 불안정하게 함 → 실제 BNO085/GY 모듈 질량(수 g)으로 바꾸거나 고정 관절 병합 필요. 실물 센서 장착 방향을 이 프레임(x 전방, z 위)에 맞추면 쿼터니언을 그대로 base 자세로 쓸 수 있음.

<!-- 새 이슈 템플릿
### [00N] 제목 — 열림 — YYYY-MM-DD
- **증상**:
- **원인**:
- **조치**:
- **확인 방법**:
-->

---

## 6. 참고
- 데이터시트: `src/bno08x_ros2_driver/docs/BNO080_085-Datasheet.pdf`
- SH-2 레퍼런스: `src/bno08x_ros2_driver/docs/SH-2-Reference-Manual.pdf`
- UART 를 쓸 경우 반드시 **UART-SHTP** 모드 (UART-RVC 미지원) — 단 이 드라이버는 UART 미구현
- 업스트림 SH-2 라이브러리: https://github.com/ceva-dsp/sh2
