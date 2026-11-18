# PANDORA S1 하체 (+ 허리 3축, 상체 20 kg 박스)

원본: `URDF.zip` (Blender 에서 내보낸 `pandora_s1_full_mechanism_20kg.urdf`, 폐루프 6개, 메시 2457개).
학습용으로 직렬 근사 + IMU 를 붙인 모델을 만들어 Isaac Lab 3.0 / Isaac Sim 6.2 에서 서 있기까지 확인했다.

```
source/   원본 URDF·JSON (meshes/ 471 MB 는 git 제외 → zip 에서 풀기)
train/    학습용 URDF, 합친 메시, usd/ (Isaac Sim 6.2 변환 결과)
tools/    build_train_urdf.py (원본 → 학습용), stand_test.py (불러오기·서 있기·IMU 시험)
```

## 만들기 / 시험

```bash
# 1. 원본 → 학습용 URDF (약 1분)
uv run --no-project --with numpy python robots/pandora_s1/tools/build_train_urdf.py

# 2. URDF → USD (Isaac Sim 6.2, Isaac Lab 3.0 venv)
cd ~/IsaacLab-3.0
export OMNI_KIT_ACCEPT_EULA=YES
uv run python scripts/tools/convert_urdf.py ~/humanoid_sim/robots/pandora_s1/train/pandora_s1_train.urdf \
    ~/humanoid_sim/robots/pandora_s1/train/usd --joint_stiffness 0 --joint_damping 0

# 3. 서 있기 시험 (헤드리스, --viz kit 로 창 띄우기, --debug 로 관절각·토크 출력)
uv run python ~/humanoid_sim/robots/pandora_s1/tools/stand_test.py --seconds 10
```

## 학습용 모델에서 바뀐 것

| 항목 | 원본 | 학습용 |
|---|---|---|
| 무릎 | 크랭크(구동) → 링크 → 무릎(수동) 4절 링크 | 무릎 직접 구동. 평행사변형이라 무릎각 = 크랭크각 1:1, DM-J10422P 100/400 Nm |
| 발목 | 구동 A/B(크랭크 55 mm) + 로드 + 볼 조인트 | 발목 pitch/roll 가상 구동. 중립 자세 기준 등가 토크 pitch 94.5 Nm, roll 104.7 Nm (연속) |
| 제거 링크 | crank, link, drive A/B, rod A/B, 1e-8 kg 더미 8개 | 질량·관성을 J3 / knee 에 평행축 정리로 합침 (총질량 112.00 kg 유지) |
| 시각 메시 | 2457개, 1130만 면 | 링크당 1개, 3만 면 이하 (격자 꼭짓점 병합) |
| 충돌 | 비볼록 메시 180개 (577만 꼭짓점) | 링크당 상자 1개 (AABB). 발 = 0.13 × 0.28 m |
| IMU | 없음 | `imu_link` base_link 고정, (0, −0.09, 0.10) m, 축은 ROS 관례(x 전방·y 좌·z 위) |

구동 관절 15개: 다리 J1(hip pitch)·J2(hip roll)·J3(hip yaw)·knee·ankle_pitch·ankle_roll × 2, 허리 W_ROLL·W_PITCH·W_YAW.

**좌표계 주의**: 원본은 Blender 좌표라 base_link 의 전방 = **−y**, 좌 = +x, 위 = +z. IMU 링크는 rpy (0, 0, −π/2) 로 돌려 x 전방이 되게 했다.
속도 명령·보상을 base 프레임으로 정의할 때 전방이 −y 인 점을 반영하거나 imu_link 프레임을 쓸 것.

## 시험 결과 (2026-11-17, Isaac Sim 6.2.0 / Isaac Lab 3.0.0, RTX 3060 Ti, 헤드리스)

- 불러오기: 관절 15, 바디 19(`imu_link` 유지), 질량 112.00 kg, 무게중심 높이 0.968 m (발목보다 1.3 cm 앞)
- 영점 자세 PD 유지: **10 s 서 있음** (루트 높이 0.914 m, 기울기 < 1°), IMU 정지 시 |a| = 9.81 m/s², 축 방향 정상
- 쓰러졌을 때 IMU 가속도 x = −g (앞으로 넘어짐) → 센서 축 매핑 확인

### 겪은 문제
- **PhysX 위치 반복 8~16회면 서 있지 못함**: Isaac Lab 이 보고하는 PD 토크(발목 58 Nm)와 PhysX 실제 관절 토크(18 Nm)가 달랐음.
  몸 112 kg 대 발 2 kg 질량비 때문에 PD drive 가 덜 수렴. **32회**(또는 dt 1 ms)에서 해결 → 학습 설정에도 반영 필요.
- 발목 강성은 역진자 중력 강성 m·g·h ≈ 970 Nm/rad 보다 커야 함 (두 발목 합). 시험값 kp 800 × 2.
- 꼭짓점 병합 뒤 면이 참조하지 않는 꼭짓점이 남으면 USD 변환기가 메시를 거부함 → 사용 안 하는 꼭짓점 제거.
- quadric 감소(fast-simplification)는 부품이 수백 개로 떨어진 메시를 목표 면 수까지 줄이지 못함 → 격자 병합으로 변경.

## 남은 일
- [ ] 무릎이 영점 = 하한(완전히 편 상태)이라 기대 섬. 학습 기본 자세는 무릎을 약간 굽힌 자세로
- [ ] 실물 IMU 장착 위치·방향 확정 후 `--imu-xyz` 반영
- [ ] 실물용 기구학 변환: 정책 출력(무릎, 발목 pitch/roll) → 크랭크·구동 A/B 각도 (발목은 비선형, 중립 근처만 선형)
- [ ] 모터 armature(로터 관성 × 감속비²)·마찰 추정값 넣기, 도메인 랜덤화
- [ ] Isaac Lab 3.0 서 있기 → 걷기 학습 환경(태스크) 작성
