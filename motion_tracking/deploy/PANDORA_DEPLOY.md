# PANDORA S1 + v1arm 전신 정책 실물 배포 (작성 2026-12-01, 진행 중)

정책 → 실물 경로와 관문(gate). **sim2sim 관문을 통과하지 못한 정책은 실물에 올리지 않는다.**

## 경로

```
mjlab BeyondMimic 학습 (Mjlab-Imitation-Full-PandoraArm-BeyondMimic)
  └ 저장 시 ONNX 자동 내보내기 (<run>/<run>.onnx, 레퍼런스 궤적 포함)
deploy/tracking_policy.py   ONNX 러너 (실물·sim2sim 공용, numpy + onnxruntime)
  관측: command(레퍼런스 q, dq) · motion_anchor_ori_b · base_ang_vel · gravity · joint_pos · joint_vel · actions
  출력: 구동 관절 25개(PANDORA 모터 15 + 팔 10) 위치 목표, kp/kd 는 ONNX 메타데이터
deploy/pandora_kinematics.py  모터 엔코더 → 수동 관절 20개(무릎·4절 링크·발목 pitch/roll·로드 볼) 폐루프 추정
  검증: 레퍼런스 5480 프레임, 루프 잔차 0.001 mm, 무릎/발목 각 오차 p99 0.54°, 3.9 ms/프레임(이 PC)
deploy/sim2sim_pandora.py   관문: 일반 MuJoCo, 1 kHz PD + 모터 피크 토크 제한, 수동 관절은 LoopSolver 추정값,
                            초기 yaw 무작위. 넘어지면 exit 1.
```

## 관문 (순서대로, 앞 단계 실패 시 중단)

1. **sim2sim**: `cd ~/mjlab && uv run python ~/humanoid_sim/motion_tracking/deploy/sim2sim_pandora.py <policy.onnx> --video out.mp4`
   시드 5개 이상, 전체 클립에서 넘어짐 0, 토크 포화 < 5 %.
2. **하드웨어 확인 (모터 출력 OFF)**: 각 모터 엔코더 부호·영점이 모델 관절과 일치(손으로 움직여 비교),
   IMU 자세가 base_link 프레임(전방 −y, 좌 +x, 위 +z)으로 변환되는지, LoopSolver 잔차가 작은지.
3. **매단 상태(갠트리·크레인), 저게인 50 %**: 레퍼런스 첫 자세 유지 → 짧은 구간 재생. 비상정지 상시.
4. **매단 상태, 정상 게인**: 발이 닿을 정도로 내린 뒤 서 있기 → 정책 실행(하네스 유지).
5. 하네스 느슨하게, 짧은 구간부터.

## 실물 정보가 필요한 항목 (사용자/하드웨어 담당 확인 필요)

| 항목 | 필요한 이유 |
|---|---|
| 모터 드라이버·통신 (DM 모터 MIT 모드? CAN 버스 수·비트레이트, 각 모터 CAN ID) | 하드웨어 브리지 작성 |
| 모터별 방향(부호)·영점 오프셋, 감속비 적용 여부(출력축 기준인지) | 정책 관절각 ↔ 모터 각 변환 |
| **PD 게인 실현 가능 범위** — 학습 게인은 큰 모터 kp 790 / kd 50, 작은 모터 kp 296 / kd 19 (Nm/rad, 출력축). DM MIT 모드 kp/kd 범위(제조사 문서 확인 필요)를 넘으면 호스트 쪽 토크 제어(1 kHz) 또는 게인 맞춘 재학습 필요 | sim2real 핵심 |
| 로터 관성·마찰 실측 (지금은 추정값) | 학습 모델 armature·도메인 랜덤화 |
| IMU 종류·장착 위치/방향 | gravity·motion_anchor_ori_b·base_ang_vel |
| 제어 컴퓨터(CPU, OS, Python/onnxruntime 가능 여부), 팔(v1arm bhl_arm_sdk)과 다리를 한 루프에서 돌릴지 | 50 Hz 정책 + 고속 PD 구조 |
| 비상정지·전원 차단 방식, 갠트리 유무 | 안전 |

## 현재 상태 / 알려진 문제

- 시뮬레이션 평가에서 전신 정책은 아직 넘어짐 99 % 이상 (그룹 9~11). 실물 배포 대상 아님.
- 원인 후보 정리(2026-12-01):
  1. OmniRetarget 레퍼런스의 디딤발이 5~13° 기울어 있었음 → 발 모서리로 서서 강체여도 넘어짐.
     `retarget_omni.py` 에 디딤발 평평 하드 제약 추가(기본 켜짐).
  2. BM 보상: 관절 한계·자기충돌 페널티가 추종 보상보다 커서 정책이 ~5 스텝 만에 에피소드를 끝냄
     → PANDORA 전신 BM 은 soft limit 1.0, self_collisions −1.
  3. 발목 피치 ±25° 설계 한계로 깊은 쪼그려앉기 불가 → `--pelvis-min` 으로 자세 제한.
- PD 만으로 서 있기: 무릎 0°·발 평평이면 기본 게인으로 서 있음(10 s). 무릎만 굽히고 발목 0° 이면 발이 기울어 넘어짐.
