# motion_tracking — 볼류메트릭 캡처 → BeyondMimic(mjlab) 모션 트래킹 → 배포

볼류메트릭 스튜디오 캡처(4ds / 32캠 mp4)를 로봇 관절 궤적으로 바꾸고,
[mjlab](https://github.com/mujocolab/mjlab)의 BeyondMimic 재구현으로 모션 트래킹 정책을 학습한 뒤
MuJoCo sim2sim → 실물 순서로 배포한다. 대상: **BHL(22축, 손 제외) 먼저**, 다음 PANDORA S1.

> 공식 BeyondMimic(`HybridRobotics/whole_body_tracking`, Isaac Lab 2.1)은 유지보수가 끝나서 후속인 mjlab을 쓴다.
> mjlab은 MuJoCo Warp 기반이라 기존 MJCF·PD 실험과 물리엔진이 같다.

```
볼류메트릭 캡처 ──(~/volumetric_retarget)──▶ qpos npz (BHL+DexHand, 77)
   │  scripts/retarget_to_csv.py   손가락 제거, 관절한계 클램프, 접지, 속도 조절, 기본자세 블렌드
   ▼
motion CSV (x y z qx qy qz qw + 22 관절, 30 fps)
   │  scripts/csv_to_npz.py         MuJoCo Warp FK → 바디 위치·자세·속도 (50 fps)
   ▼
motion NPZ ──▶ mjlab train (Mjlab-Tracking-Flat-BHL) ──▶ policy .onnx (레퍼런스 모션 내장)
                                                          │
                     deploy/tracking_policy.py ◀──────────┘  (numpy + onnxruntime, 실물·sim2sim 공용)
                        ├─ deploy/sim2sim.py   순수 MuJoCo, 1 kHz PD + 실제 토크 제한
                        └─ (실물) bhl_onboard /lowcmd 브리지  ← 미작성
```

## 설치 (2026-11-18 확인)

```bash
git clone https://github.com/mujocolab/mjlab.git ~/mjlab   # 확인 커밋 5e3b2e6
cd ~/mjlab && uv sync                                        # torch 2.14+cu130, Python 3.13
uv pip install --no-deps -e ~/humanoid_sim/motion_tracking   # mjlab.tasks entry point 로 태스크 등록
uv run list-envs | grep BHL                                  # Mjlab-Tracking-Flat-BHL(-State-Estimation)

# BHL MJCF + 메시 생성 (메시는 git 제외, ~/berkeley_humanoid_lite_dexhand/meshes_slim 에서 복사)
python3 ~/humanoid_sim/motion_tracking/tools/build_bhl_mjcf.py
```

드라이버 580 이상 필요(이 PC 580.173.02). 이후 명령은 모두 `~/mjlab` 에서 `uv run` 으로 실행한다.

## 사용

```bash
cd ~/humanoid_sim/motion_tracking
# 1) 리타겟 결과 → CSV (구간·속도 선택). 기본: 프레임마다 가장 낮은 발을 z=0 에 (점프 없는 모션 가정)
python3 scripts/retarget_to_csv.py ~/volumetric_retarget/out/take2_tri_robot.npz \
    data/take2_tri_16_46.csv --start 16 --end 46 --speed 0.8

cd ~/mjlab
# 2) CSV → NPZ (+ 확인 영상 data/*.mp4). WandB 불필요
MUJOCO_GL=egl uv run python ~/humanoid_sim/motion_tracking/scripts/csv_to_npz.py \
    --input-file ~/humanoid_sim/motion_tracking/data/take2_tri_16_46.csv \
    --output-file ~/humanoid_sim/motion_tracking/data/take2_tri_16_46.npz --render

# 3) 학습 (RTX 3060 Ti: 4096 env, 1.34 s/iter, 1만 iter ≈ 3.7 h). 결과: ~/mjlab/logs/rsl_rl/bhl_tracking/
uv run train Mjlab-Tracking-Flat-BHL \
    --env.commands.motion.motion-file ~/humanoid_sim/motion_tracking/data/take2_tri_16_46.npz \
    --env.scene.num-envs 4096 --agent.max-iterations 10000 --agent.logger tensorboard \
    --agent.run-name take2_tri_16_46_v1
uv run tensorboard --logdir logs/rsl_rl/bhl_tracking

# 4) 학습 환경에서 재생
uv run play Mjlab-Tracking-Flat-BHL --checkpoint-file <model_N.pt> \
    --motion-file ~/humanoid_sim/motion_tracking/data/take2_tri_16_46.npz

# 5) 배포 코드 검증: 관찰 벡터가 mjlab 과 같은지 → sim2sim
uv run python ~/humanoid_sim/motion_tracking/tests/check_obs_parity.py --onnx <policy.onnx> \
    --motion-file ~/humanoid_sim/motion_tracking/data/take2_tri_16_46.npz
MUJOCO_GL=egl uv run python ~/humanoid_sim/motion_tracking/deploy/sim2sim.py <policy.onnx> --video out.mp4
```

## 상체 우선 (실물, 2026-11-18~)

실물 BHL은 지금 **팔 10축만** 구동한다(다리 미구현, RDK X5 `~/bhl_onboard_ws`). 고정 베이스라 IMU(BNO08x)는 아직 쓰지 않는다.
그래서 상체는 RL보다 먼저 **리타겟 팔 궤적 재생**으로 간다. 보드가 이미 제공하는 `bhl_commander`
(FollowJointTrajectory, 100 Hz 샘플링)에 맞게 궤적을 가공한다.

보드 제약 (`bhl_x5.yaml`) → 궤적 생성기가 반영하는 것:

| 보드 | 궤적 생성기 (`scripts/arm_trajectory.py`) |
|---|---|
| 목표 슬루 1 rad/s | 전체 시간을 늘려 최대 속도 ≤ `--vmax` (기본 0.8) |
| 관절 한계 − 0.05 rad 클램프, 범위 밖 포인트면 goal 거부 | 같은 한계로 클램프 |
| CAN 8(오른 팔꿈치 pitch) `enabled: false` | 궤적에서 제외 (commander도 무시) |
| 첫 포인트가 t>0이면 현재 자세에서 선형 램프 | 최악의 시작 자세 기준 0.5·vmax 로 리드인 |

```bash
cd ~/humanoid_sim/motion_tracking
# 1) 궤적 생성 (2 Hz 저역통과, 진폭 축소로 첫 시험을 작게)
python3 scripts/arm_trajectory.py ~/volumetric_retarget/out/take2_tri_robot.npz \
    data/take2_arms_16_46_a03.json --start 16 --end 46 --amplitude 0.3
# 2) 미리보기 + 자기충돌 검사 (정면|측면 mp4)
cd ~/mjlab && MUJOCO_GL=egl uv run python ~/humanoid_sim/motion_tracking/scripts/preview_arm_trajectory.py \
    ~/humanoid_sim/motion_tracking/data/take2_arms_16_46_a03.json
# 3) 보드로 전송 (먼저 PC에서 가짜 CAN 보드로: ~/bhl_onboard_ws/run_onboard.sh sim:=true)
source ~/bhl_onboard_ws/env.sh
ros2 service call /bhl_lowlevel/enable std_srvs/srv/SetBool '{data: true}'
python3 ~/humanoid_sim/motion_tracking/deploy/send_arm_trajectory.py \
    ~/humanoid_sim/motion_tracking/data/take2_arms_16_46_a03.json --log logs/run.npz
```

| 궤적 | 관절 | 길이 | 시간 늘림 | 가짜 CAN 보드 결과 |
|---|---|---|---|---|
| `take2_arms_16_46_a03.json` (진폭 0.3) | 9 | 3.7 s 리드인 + 38.3 s | ×1.28 | 완료 41.98 s, 최종 오차 0.009 rad, 추종 오차 평균 ≤ 0.5° |
| `take2_arms_16_46.json` (진폭 1.0) | 9 | 5.6 s + 127.7 s | ×4.26 | 미실행 |

두 궤적 모두 모델 기준 자기충돌은 없다. **단, 모델에 DexHand 전완·손목이 없어서 손 쪽 충돌은 검사되지 않는다.**
가짜 CAN 모터는 이상적이라 위 오차는 지연만 반영한다. 실물 오차는 실물 게인·중력에 달려 있다.

실물 첫 시험 순서 (매 단계 확인 후 진행):
1. 보드 bring-up 순서(`bhl_onboard_ws/README.md`)대로 방향·영점 확인
2. 한쪽 팔만: `--joints left --amplitude 0.2`
3. 양팔 진폭 0.3 → 0.5 → 1.0, 매번 `--log` 로 추종 오차 기록
4. 오차가 크면(중력 처짐) 펌웨어 게인(`gains`, `caps`) 조정을 검토한다. 이건 보드 설정이라 따로 확인받는다.

RL(BeyondMimic식 고정 베이스 팔 트래킹)은 보드의 1 rad/s 슬루 제한과 펌웨어 단위 게인 때문에 지금은 이득이 작다.
실물 게인과 응답을 측정한 다음에 판단한다.

## BHL 설정

| 항목 | 값 | 근거 |
|---|---|---|
| 모델 | 공식 `berkeley_humanoid_lite.xml` (22축) + 충돌 지오메트리 이름 + IMU 센서 | DexHand 모델과 몸체 기구학 일치 확인 (최대 2.7 µm) |
| 액추에이터 | 팔 kp 10 / kd 2 / 4 Nm, 다리 kp 20 / kd 2 / 6 Nm | `Berkeley-Humanoid-Lite/configs/policy_humanoid.yaml` (실물과 같아야 함) |
| 정책 주기 | 50 Hz (sim dt 5 ms × 4) | mjlab 트래킹 기본값 |
| 액션 | q = q_default + scale·a, scale = 0.25·토크한계/kp (팔 0.1, 다리 0.075 rad) | mjlab G1 규칙 |
| 기본 태스크 | `Mjlab-Tracking-Flat-BHL` = 상태추정 없는 버전 | 실물에 전역 위치 추정이 없음 |
| 관찰 (119) | ref q·dq(44), 앵커 자세 6D(6), 자이로(3), q−q0(22), dq(22), 이전 액션(22) | ONNX 메타데이터 `observation_names` |
| 추적 바디 | base, 고관절·무릎·발목, 어깨·팔꿈치·손 링크 (13) | 앵커 = base (IMU 와 같은 방향) |

배포 시 IMU yaw 는 첫 프레임 레퍼런스 yaw 에 맞춘다(`TrackingPolicy.reset(base_quat)`).

## 상태 (2026-11-18)

- [x] mjlab 설치, BHL 로봇·트래킹 태스크 등록, 학습 동작 확인
- [x] take2 삼각측량 결과 16–46 s 구간(0.8배속, 42.5 s) 학습 시작 — `logs/train_take2_v1.log`
- [x] 배포 러너 + 관찰 벡터 일치 검사 (mjlab 대비 최대 2e-7), sim2sim 스크립트
- [x] v1 수렴 실패 원인 분석: 레퍼런스(쪼그려 앉기)가 BHL 토크·발 접지로 불가능 → 아래 "수렴 분석"
- [ ] 실행 가능성 검사를 통과하는 레퍼런스로 재학습
- [ ] 학습 완료 후 sim2sim 통과 (넘어지지 않고 끝까지 추종)
- [ ] 4DViews 에서 메시 시퀀스 export → SMPL-X 피팅 → 레퍼런스 교체 (현재는 mp4 삼각측량 결과)
- [x] 상체: 팔 궤적 생성기 + 미리보기·자기충돌 검사 + commander 전송 노드, 가짜 CAN 보드에서 끝까지 실행
- [ ] 상체 실물 시험 (한 팔, 진폭 0.2부터)
- [ ] 전신 실물 브리지: `/lowcmd`·`/lowstate` + BNO08x → TrackingPolicy (다리 구동이 생긴 뒤)
- [ ] PANDORA S1 MJCF 변환 + 태스크 (상체 박스 → 다리·허리만 추종)

## 수렴 분석: take2_tri_16_46_v1 (2026-11-18)

학습은 18:12 PC 재부팅으로 iter 5020에서 멈췄다(체크포인트 `model_5000.pt`). 그 전에도 수렴하지 않고 있었다.

| 지표 (iter 1255 → 5021) | 값 | 의미 |
|---|---|---|
| 평균 에피소드 길이 | 43 → 96 스텝 (≈ 1.9 s, 모션은 2122 스텝) | 2 s 안에 넘어지거나 이탈 |
| 종료 원인 | `ee_body_pos` 33.5, `anchor_pos` 8.0, `time_out` 3.6 | 손·발 높이 오차가 주원인 |
| `error_anchor_rot` | 0.68 → 0.63 rad (36°) | 몸통 자세를 계속 못 맞춤 |
| 적응 샘플링 | entropy 0.93 → 0.73, top1 bin 0.93 | 특정 구간에 몰림 |
| `Policy/mean_std` | 0.54 → 0.60 (증가) | 정책이 더 정밀해지지 않음 |

원인은 **레퍼런스가 BHL로는 물리적으로 따라 할 수 없는 동작**이기 때문이다.
`tools/check_motion_feasibility.py` 결과: 바구니 앞에 쪼그려 앉아 물건을 집는 동작이 거의 전 구간을 차지한다.

| 검사 | take2_tri_16_46 | 기준 |
|---|---|---|
| 몸통 기울기 p90 | 42° (최대 53°) | ≤ 25° |
| 발바닥 기울기 중앙값 | 51° (까치발·발 옆날로 섬) | ≤ 15° |
| 정지 자세 유지에 필요한 무릎 토크 p90 | 20 Nm | 6 Nm (실물 한계) |
| 두 발이 모두 바닥에 닿은 프레임 | 25 % | ≥ 50 % |
| ankle_roll 이 관절 한계에 붙은 프레임 | 양쪽 89 % | |

정적 토크 추정만으로도 70 % 프레임이 무릎 한계를 넘는다. PPO 설정이나 종료 임계값을 바꿔서 해결될 문제가 아니다.

다음 순서로 진행한다.
1. **학습 전에 반드시 검사한다**: `uv run python tools/check_motion_feasibility.py <npz>`가 FAIL 이면 학습하지 않는다.
2. **레퍼런스 교체 또는 보정**: 서서 하는 동작(팔 위주) 구간을 고르거나, 리타겟에 다음 제약을 넣는다.
   발바닥 수평(ankle pitch/roll 을 지면에 맞춤), 베이스 최저 높이·몸통 기울기 상한, 지지발 유지.
3. 검사를 통과한 짧은 클립(5–10 s)으로 수렴을 먼저 확인한 다음 길이를 늘린다.

## 이 PC에서 학습 돌리기 (공용 자원, 2026-11-18)

jm-ubuntu: 8코어 · RAM 15 GB · RTX 3060 Ti 8 GB · 디스크 여유 103 GB. GPU 가 하나라 학습은 한 번에 하나만 돌린다.
4096 env 학습이 GPU 를 거의 다 쓰기 때문에, Isaac Sim 같은 다른 GPU 작업과 동시에 돌리면 둘 다 느려지거나 OOM 이 난다.

```bash
cd ~/humanoid_sim/motion_tracking
tools/train_bg.sh take2_stand_v1 data/<motion>.npz            # 새 학습 (systemd --user 유닛)
tools/train_bg.sh --resume 2026-11-18_16-08-25_take2_tri_16_46_v1 data/take2_tri_16_46.npz   # 이어 하기
journalctl --user -fu mjlab-take2_stand_v1                      # 진행 확인
systemctl --user stop mjlab-take2_stand_v1                      # 중지
```

- 터미널이나 Claude 세션을 닫아도 학습은 계속된다. 재부팅하면 멈추니 `--resume` 으로 이어서 한다.
- `/tmp/gpu0.lock` 으로 이 스크립트끼리는 줄을 서서 순서대로 돈다. 다른 프로그램이 GPU 메모리를 6 GB 넘게 남겨 두지 않으면 시작하지 않는다(`MIN_FREE_MB` 로 조정).
- 학습 결과는 `~/mjlab/logs/rsl_rl/bhl_tracking/` 에 남는다. 이 저장소는 코드·작은 데이터(csv/json/npz)만 관리하고, mp4·로그·메시는 `.gitignore` 로 제외한다.

## 연구실 A100 서버(lab64)에서 학습 (2026-11-18)

접속 정보는 연구실 서버 가이드 PDF 를 본다(비밀번호를 저장소에 적지 않는다). 공용 계정 `miruware` 를 여러 사람이 함께 쓴다.

- 위치: `/mnt/disks/ssd3/chanwoo/` (`src/mjlab` 5e3b2e6, `src/humanoid_sim`, `runs/` 로그, `cache/`)
- `source /mnt/disks/ssd3/chanwoo/env.sh` 는 uv·Python·torch·warp 캐시를 모두 이 폴더 안으로 돌린다. 공용 홈과 시스템은 건드리지 않는다.
- GitHub 인증을 공용 계정에 남기지 않도록, 코드는 이 PC 에서 rsync 로 보낸다.
  ```bash
  rsync -az --exclude='robots/pandora_s1/source/meshes/' --exclude='motion_tracking/logs/' --exclude='*.mp4' \
      --exclude='__pycache__/' ~/humanoid_sim lab64:/mnt/disks/ssd3/chanwoo/src/
  ```
- 학습 (서버에서):
  ```bash
  cd /mnt/disks/ssd3/chanwoo/src/humanoid_sim/motion_tracking
  DRY_RUN=1 tools/train_server.sh 4 <run> data/<motion>.npz   # GPU 비었는지만 확인
  tools/train_server.sh 4 <run> data/<motion>.npz              # tmux "chanwoo-<run>" 으로 시작
  ```
  다른 사람 프로세스가 있는 GPU 에서는 시작하지 않는다. 2026-11-18 기준 GPU 0(LLM 서버 상주)과 1–3(다른 사람 학습)은 사용 중이고, 4·5 가 비어 있었다.
- 하지 않는 것: 다른 사람의 tmux 세션이나 프로세스 건드리기, BMC 재부팅·전원 조작, ssd1(lab62, 97% 참)에 쓰기.

## 알려진 한계

- 레퍼런스 품질: take2 처음 15 s 는 베이스가 25–38 cm 떠 있음(삼각측량 초반 오류) → 16 s 부터 사용.
  왼팔 elbow_roll 이 거의 내내 관절 한계에 붙어 있음.
- BHL 토크(4–6 Nm, 16.3 kg)로는 깊은 스쿼트·상체 숙임이 힘에 부칠 수 있음. 안 되면 `--speed` 를 낮추거나 구간을 바꾼다.
