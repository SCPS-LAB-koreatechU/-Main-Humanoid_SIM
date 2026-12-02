# PANDORA S1 하체 + BHL v1arm 상체 전신 URDF (2026-12-02)

![preview](preview.png)
(왼쪽부터 정면·사선·측면, 무릎 0.6 rad·고관절 −0.3 rad)

```
pandora_v1arm.urdf     전신 URDF (메시 경로는 이 폴더 기준 상대경로, ROS 없이 바로 열림)
meshes/pandora/        하체·허리 CAD 메시 STL 23개 (149 MB, 310만 면)
meshes/v1arm/          상체 메시 (v1arm 묶음 그대로, 몸통만 엉덩이 모터 뺀 것)
                       meshes/ 는 Git LFS 로 저장 (clone 전에 git lfs install)
tools/build_full_urdf.py   재생성 스크립트 (약 1.5분, --skip-cad 면 몇 초). 원본 위치:
                       PANDORA CAD ~/Downloads/URDF_1/URDF, 상체 ~/Desktop/BHL_upper_body_urdf_20261130
tools/urdf_to_usd.py   Isaac Sim USD 변환, tools/isaac_check.py 불러오기·서 있기 시험
```

## 구성

| | 내용 |
|---|---|
| 하체·허리 | `robots/pandora_s1/train/pandora_s1_train.urdf` 직렬 근사: 무릎 4절 링크·발목 로드 폐루프 대신 무릎·발목 pitch/roll 을 직접 구동 관절로 둠. 크랭크·링크·구동 A/B·로드 질량은 J3/knee 에 합쳐 있음 |
| 상체 | `~/Desktop/BHL_upper_body_urdf_20261130/berkeley_humanoid_lite_v1arm.urdf` (= ~/teleop 작업 사본, 팔꿈치 roll 미커밋 수정 포함). 몸통 `base` → `upper_torso` |
| 장착 | `upper_torso_mount`: W_YAW 에서 (0, 0, −0.583) m, z 축 −90° (BHL 전방 +x → PANDORA 전방 −y). mjlab `pandora_v1arm` 모델과 같은 위치 (어깨·손·발 위치 0.1 mm 이내로 일치 확인) |
| 질량 | 전체 **102.0 kg** (프레임 링크 1 g 보정 포함 102.008) = 하체·허리 92.0 + 상체 **10.0** (팔 5.62 그대로, 몸통 4.44 → 4.38 kg 로 맞춤, 관성도 같은 비율). 실측 상체는 9.8 kg |
| 관절 | revolute 63개 = 구동 47개 (다리 12, 허리 3, 팔 10, 손목 6, 손가락 16) + mimic 16개 (Flexor·DIP) |
| 루트 | `base_link` (floating base 로 쓰면 됨). `imu_link` 는 base_link 고정 (0, −0.09, 0.10) |

**좌표계 주의**: PANDORA 원본이 Blender 좌표계라서 `base_link` 기준 **전방 = −y, 좌 = +x, 위 = +z** 입니다. 영점 자세에서 발바닥이 base_link 아래 약 0.91 m 에 옵니다.

## 열어 보기

```bash
python3 -m mujoco.viewer --mjcf pandora_v1arm.urdf      # MuJoCo: <mujoco> 태그가 들어 있어 바로 열림 (base 는 world 에 고정)
source /opt/ros/humble/setup.bash && check_urdf pandora_v1arm.urdf
# Isaac Sim: URDF importer 로 바로 불러오기 (floating base 로 설정)
```

## Isaac Sim 5.1

```bash
isaac_sim/run_isaac.sh robots/pandora_v1arm/tools/urdf_to_usd.py [--fix-base]   # -> usd/ (약 20 s, 292 MB, git 제외)
isaac_sim/run_isaac.sh robots/pandora_v1arm/tools/isaac_check.py                # 불러오기·서 있기·IMU 시험
isaac_sim/run_isaac.sh isaac_sim/imu_twin/imu_twin.py --scene pandora           # 실물 IMU 디지털 트윈 (isaac_sim/README)
```

- 드라이브: 다리·허리 = mjlab PANDORA 값(10 Hz·감쇠비 2, 추정 로터 관성), 발목 kp 800, 팔 20 / 손목 3 / 손가락 0.5 N·m/rad (상체 묶음 시뮬 추정값, 실물 게인 아님). 최대 힘 = URDF effort. 관절 위치 반복 32회.
- 시험 결과 (2026-12-02, RTX 3060 Ti, 헤드리스): DOF 63, 바디 99, 총질량 102.008 kg. 영점 자세로 **10 s 서 있음** (루트 0.915 m, 기울기 0.56°). 팔은 kp 20 이라 어깨 roll 이 0.08 rad 처짐. 골반 IMU 정지 |a| = 9.81, z 축 위
- 변환 경고 `Unresolved reference ... /visuals` 는 시각 메시가 없는 프레임 링크(손끝·IMU) 것이라 무시해도 됨

## 원본 대비 보정한 것

1. PANDORA 시각 메시: 원본 CAD(2457개 OBJ, 1130만 면)를 부품마다 10 µm 용접 + quadric 단순화(일반 12 %, 골반·J1·허리 30 %, 300면 미만 부품은 그대로)한 뒤 링크별로 합침. 파일당 20만 면 이하로 쪼갬(MuJoCo STL 한도). 모터 파일은 나사 구멍 때문에 목표와 상관없이 원래 면 수의 약 24 % 에서 더 줄지 않음
2. 하체 충돌은 학습용 URDF 그대로 링크당 상자 1개 (발 0.13 × 0.28 m). 상체 충돌은 v1arm 원본 그대로
3. `<inertial>` 없는 손끝 프레임 8개, 1e-9 kg 상체 IMU 프레임 → 1 g (없으면 PhysX 가 링크당 1 kg 씩 넣고, 1e-9 kg 은 관절 해석이 떨림)
4. 반올림으로 0 이 된 관성 대각값 11개 링크 → 1e-8, 엄지 끝 2개는 주관성 모멘트 삼각부등식을 맞춤 (MuJoCo 가 로드를 거부함)
5. `hand-cover*.stl` → `hand_cover*.stl` (Isaac importer 가 하이픈을 받지 않음)
6. 상체 몸통 시각 메시는 옛 BHL 다리 엉덩이 모터 2개를 뺀 `torso_visual_nohip.stl`
7. fixed 관절에 붙어 있던 쓸데없는 axis/limit 제거

## 한계

- **크랭크·링크·발목 구동 A/B·로드는 영점 자세 위치에 고정해서 그림.** 무릎·발목을 움직이면 이 부품들은 따라 움직이지 않음 (질량은 이미 합쳐져 있어서 동역학은 학습용 모델과 같음)
- 무릎·발목은 가상 구동 관절이라 실물 모터 각도(크랭크, 구동 A/B)로 바꾸려면 `motion_tracking/deploy/pandora_kinematics.py` 의 변환이 필요함
- mjlab 결합 모델(상체 20 kg, 폐루프 유지)로 학습한 정책과는 관절 이름(crank/ankle_drive ↔ knee/ankle_pitch/roll)과 상체 질량이 다름
- 마찰·로터 관성·게인 값은 원본에도 없음 (URDF 의 damping/friction 은 0)
