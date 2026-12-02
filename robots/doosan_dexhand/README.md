# Doosan A0509 / H2017 + DexHand (2026-12-02)

![preview](preview_adapter.png)

휴머노이드 오른팔의 전완·손목·DexHand 를 두산 협동로봇 툴 플랜지에 다는 **인쇄용 어댑터**와, 그걸 단 A0509·H2017 URDF/USD.

```
cad/make_doosan_adapter.py     어댑터 CadQuery 원본 (치수 파라미터는 맨 위)
cad/doosan_dexhand_adapter.step / .stl   출력·수정용 (mm)
a0509_dexhand.urdf, h2017_dexhand.urdf   두산 공식 URDF + 어댑터 + v1arm 오른손 (메시 상대경로)
meshes/doosan/                 dsr_description2 메시 (DoosanRobotics/doosan-robot2, 20261117 릴리스)
meshes/hand/, meshes/adapter/  v1arm 묶음 손 메시, 어댑터
tools/build_urdf.py            URDF 재생성 (몇 초)
tools/isaac_check.py           Isaac Sim 5.1 URDF→USD 변환 + 구동 시험 (usd/ 는 git 제외)
```

## 어댑터

| 쪽 | 형상 | 근거 |
|---|---|---|
| 로봇 (아래) | Ø63 판, Ø31.3 × 4 mm 센터링 보스, M6 × 4 (PCD 50, 45°+90°k, Ø11 카운터보어), Ø6 다웰 구멍 (0°) | 두산 툴 플랜지 = ISO 9409-1-50-4-M6 (두산 교육자료), 공식 link_6 메시 외경 Ø63·중앙 오목부 Ø32 와 일치 |
| 손 (위) | Ø84 바닥 + Ø69.2/59.2 칼라 (전완 커프 내경 70.0), M3 셀프탭 파일럿 4개 (0°+90°k, 바닥 위 6 mm) | 휴머노이드에 이미 쓰는 `~/Berkeley-Humanoid-Lite/cad/make_adapter_step.py` 손 쪽과 같은 치수 |

- 높이 28 mm (보스 4 + 판 8 + 바닥 4 + 칼라 12), 커프 안착면 = 플랜지 + 12 mm
- 볼트 머리가 칼라 안쪽에서 들어가도록 칼라 벽에 0.9 mm 홈 (그 부분 벽 4.1 mm). 순서: 어댑터를 M6 × 16 SHCS 4개로 플랜지에 체결(9 N·m 이하, PLA 면 손힘) → 커프를 칼라에 끼우고 M3 셀프탭 4개
- 부피 56 cm³: 솔리드 PETG 71 g (인필 40 % 출력이면 약 40 g). 중앙 Ø14 구멍은 손 케이블용
- 재료: PETG 또는 PLA. 보스 쪽을 베드에 두고 출력하면 Ø63 판 아랫면(보스 둘레 4 mm 높이 오버행)에만 서포트가 필요함. 알루미늄으로 가공하면 152 g

**출력 전에 실물에서 잴 것** (공식 자료로 확인 못 한 값): 플랜지 중앙 오목부 지름·깊이(보스 Ø31.3 × 4 mm 가 들어가는지), 다웰 핀 위치 각도, M6 탭 깊이. 다르면 `make_doosan_adapter.py` 위쪽 파라미터를 고치고 다시 실행:

```bash
uv run --no-project --python 3.11 --with cadquery python cad/make_doosan_adapter.py
python3 tools/build_urdf.py
```

## 모델

| | A0509 | H2017 |
|---|---|---|
| 공개 사양 | 가반하중 5 kg, 반경 900 mm | 가반하중 20 kg, 반경 1700 mm |
| URDF 질량 | 21.0 + 손 쪽 1.28 = 22.3 kg | 76.3 + 1.28 = 77.6 kg |
| 관절 | 팔 6 + 손목 2 + 손가락 8 + mimic 8 (DOF 25) | 같음 |
| 손 쪽 하중 (어댑터+전완+손) | 1.28 kg → 가반하중의 26 % | 6 % |

## Isaac Sim 5.1 시험 (2026-12-02, 헤드리스)

```bash
isaac_sim/run_isaac.sh robots/doosan_dexhand/tools/isaac_check.py [--robot a0509|h2017] [--gui]
```

고정 베이스, 팔 = 강한 위치 드라이브(두산 제어기처럼), 2.5 s 코사인 궤적 → 1.5 s 유지, 손은 닫기/펴기 교대.

| 자세 | A0509 추종 오차 / 유지 토크 최대(한계 대비) | H2017 |
|---|---|---|
| forward (팔 뻗고 손 닫기) | 0.14° / 25 % (J2 49 N·m) | 0.63° / 59 % (J2 220 N·m) |
| side (옆, 손목 돌림) | 0.07° / 15 % | 0.23° / 22 % |
| up | 0.05° / 9 % | 0.27° / 25 % |

- 플랜지→전완 거리 12.00 mm (설계값과 같음), 두 로봇 PASS
- 유지 토크 대부분은 팔 자체 무게. 손 쪽 1.28 kg 은 A0509 J5·J6 기준 2~3 N·m (한계 50)
- 손가락 추종 오차 11~34° 는 휴머노이드 모델 그대로의 kp 0.5 손가락 드라이브 때문 (손끝 위치 제어 검증용 아님)

## 한계

- 플랜지 치수는 ISO 공칭 + 메시 측정. 두산 설치 매뉴얼 도면으로 확인 안 됨
- 손 전기 배선(DexHand 서보 버스·전원)은 두산 툴 커넥터(DI/DO 2/2, RS-485)와 따로. 케이블은 팔 바깥으로 묶어야 함
- 실물 두산 제어(ROS 2 `dsr_bringup2` 등)는 이 PC 에 설치 안 되어 있음 (메시·URDF 만 있음)
