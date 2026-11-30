# OmniRetarget 방식 리타겟팅 실험 (take2 → PANDORA S1 + BHL v1arm 결합 전신)

참고 논문: Yang et al., *OmniRetarget: Interaction-Preserving Data Generation for Humanoid
Whole-Body Loco-Manipulation and Scene Interaction*, ICRA 2026.

## 목적
기존 리타겟팅(`~/volumetric_retarget/retarget_pandora.py` + `combine_pandora_v1arm.py`, mink 키포인트 IK +
휴리스틱 `--flat-feet --balance`)으로 만든 결합 전신 레퍼런스(`full_pandoraarm_take2`)는 그룹 9 학습에서
DM/AMP/BM 모두 90 % 이상 넘어졌다. 논문의 interaction mesh + 하드 제약 리타겟팅으로 레퍼런스 품질과
RL 결과가 좋아지는지 확인한다.

## 방법 (`retarget_omni.py`)
- 소스 메시: 사람 SMPL-X 키 관절 24개(삼각측량 take2, 키 비율 스케일 1.48) + 골반 주변 바닥 격자 25점,
  프레임마다 Delaunay 사면체 → 균일 가중 라플라시안
- 목표: 라플라시안 변형 에너지 + 시간 평활(`--w-smooth`), 프레임마다 SQP(daqp), 직전 해로 warm start
- 하드 제약: 관절·속도 한계, PANDORA 폐루프 6개(무릎 4절·발목 로드), 디딤발 고정(발바닥 중심 xy + yaw),
  발바닥 모서리 z ≥ 0
- 충돌(자기충돌 89쌍 + 바닥): 선형화 부등식에 slack(패널티 1e4). 하드로 두면 프레임 간 불가능 → 고정까지 풀림
- 논문과 다른 점: 디딤 판정은 2 Hz 저역 후 0.10 m/s(삼각측량 떨림 ~5 cm/s), 디딤발 높이는 비용(`--w-floor`),
  물체(바구니) 미복원이라 로봇-지형 상호작용만, 증강 미실시
- 확장 `--com-support`: COM xy 를 디딤발 지지다각형 안(slack) — 논문에 없음, 비교용

## 실행
```bash
cd ~/mjlab && uv run python ~/humanoid_sim/omniretarget/export_model.py         # 결합 모델 MJCF
cd ~/humanoid_sim/omniretarget
W=~/volumetric_retarget/out/take2_tri_world.npz
python3 retarget_omni.py $W out/take2_omni.npz     --w-smooth 2 --min-dist 0.01
python3 retarget_omni.py $W out/take2_omni_com.npz --w-smooth 2 --min-dist 0.01 --com-support
python3 evaluate.py --human $W base=~/volumetric_retarget/out/take2_pandora_v1arm.npz \
    omni=out/take2_omni.npz omni_com=out/take2_omni_com.npz --json out/metrics_kin.json
MUJOCO_GL=egl python3 render_compare.py --human $W base=... omni=out/take2_omni.npz -o out/compare.mp4
# mjlab 레퍼런스
cd ~/mjlab && uv run python ~/humanoid_sim/motion_tracking/scripts/build_motion.py \
    --input-file ~/humanoid_sim/omniretarget/out/take2_omni.npz \
    --output-file ~/humanoid_sim/motion_tracking/data/full_pandoraarm_omni_take2.npz --robot pandora_arm --legs retarget
```
3289 프레임 ≈ 20 s (6 ms/frame).

## 결과 1 — 운동학 품질 (take2 전체 3289 프레임, 2026-11-30)
| 지표 | base (기존) | omni | omni+com |
|---|---|---|---|
| 관통 프레임 비율 (>5 mm) | 0.002 | 0.001 | 0.001 |
| 최대 관통 [cm] | 1.4 | 1.4 | 2.1 |
| 발 미끄러짐 비율 (디딤 중 >5 cm/s) | **0.694** | 0.070 | 0.073 |
| 미끄러짐 속도 p95 [cm/s] | 23.5 | 9.3 | 9.9 |
| 접촉 보존 | 0.986 | 0.990 | 0.986 |
| COM 이 지지다각형 안 | 0.975 | 0.836 | 0.965 |
| 관절 가속도 평균 | 5.8 | 2.6 | 3.7 |
| 골반 높이 중앙값 [m] (선 자세 0.91) | 0.79 | 0.49 | – |

- omni 는 사람처럼 깊이 쪼그려 손을 바닥 가까이 가져감(상호작용 보존). 대신 관절 한계 접촉이 많음
  (허리 pitch 83 %, 발목 pitch 56–75 %, 고관절 J1 66–77 %). base 는 휴리스틱으로 거의 선 자세.
- PD 재생(정책 없음) 넘어짐: base 98.6 %, omni 100 %, omni+com 99.7 % → 112 kg 부유 베이스는 PD 재생으로는
  구분 불가, RL 결과로 판단.

## 결과 2 — RL (mjlab, 그룹 9 와 같은 설정)
실행 이름 `full_pandoraarm_{method}_omniret|omnicom`, 3000 it, 2048 env. 평가는 `motion_tracking/tools/eval_imitation.py`
(처음부터 재생, 리셋 노이즈·종료 조건 없음). AMP omnicom 과 평가는 lab64 A100 에서 실행
(`MJLAB_LOGS` 로 로그 경로 지정).

넘어짐 [%] (기본 조건, 높이 15 cm·기울기 45° 초과)

| 레퍼런스 | PD 재생 | DeepMimic | AMP | BeyondMimic |
|---|---|---|---|---|
| 그룹 9 (기존 결합 리타겟) | 98.6 | 90.7 | 94.3 | 96.7 |
| OmniRetarget | 100.0 | 99.9 | 99.8 | 99.3 |
| OmniRetarget + COM | 99.7 | 99.4 | 99.6 | 99.5 |

추종 상실(손 > 25 cm)은 모두 99.6–99.9 %, DM·AMP 토크 포화 100 % 프레임.
학습 중 평균 에피소드 길이: BM 5.7 스텝(그룹 9 116), DM 43–48(92), AMP 104 (omnicom).

해석: 운동학 품질(미끄러짐 0.69→0.07)은 좋아졌지만 OmniRetarget 은 사람의 깊은 쪼그려앉기
(골반 중앙값 0.49 m, 기존 0.79 m)를 그대로 보존해 PANDORA 의 토크·관절 범위로는 더 실현하기 어려운
레퍼런스가 됨. COM 제약은 손·몸통 오차만 일부 줄이고 넘어짐은 못 줄임.
BM 이 학습 중 리셋 직후 종료되는 원인(깊은 자세에서 RSI 관절 노이즈가 무릎 4절 토글점을 넘김)은 미검증.
다음 후보: 골반 높이 하한을 둔 재리타겟, 선 자세 구간만으로 비교, 리셋 노이즈 끈 BM 재학습.
