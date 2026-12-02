"""Isaac Sim 5.1 IMU 디지털 트윈.

실물 /imu(bno08x_uno_bridge) 의 자세·각속도를 시뮬레이터 속 물체에 적용하고, 그 물체에 붙인
Isaac Sim IMU 센서(isaacsim.sensors.physics)의 값을 OmniGraph ROS2PublishImu 로 /sim/imu 에 발행한다.
두 토픽이 일치하면 시뮬레이터 IMU 센서·좌표계가 실물과 맞는 것.

실행 (ROS 를 source 하지 않은 셸에서 — Isaac Sim 내장 Humble rclpy(py3.11) 사용):
    ~/isaacsim-5.1/python.sh isaac_sim/imu_twin/imu_twin.py --scene board
    ~/isaacsim-5.1/python.sh isaac_sim/imu_twin/imu_twin.py --scene bhl --headless --duration 30

좌표계: 시뮬레이터 world 를 실물 기준계 ENU(x 동, y 북, z 위)와 같다고 둔다.
  board : 보드 = 센서. 보드 자세 = 실물 쿼터니언.
  bhl   : BHL URDF 의 imu 링크(base 에서 x 0.0617, z 0.685, 회전 없음)에 센서가 있다고 보고
          base 자세 = 실물 쿼터니언 (센서 축 = 몸통 축: x 전방, z 위 로 장착했다고 가정).
  pandora: 전신 robots/pandora_v1arm (PANDORA 하체 + v1arm 상체). base_link 는 전방 −y 라서
          센서(x 전방) = base_link 를 z 로 −90° 돌린 축. base 자세 = 실물 쿼터니언 ⊗ 장착 회전⁻¹.
          --imu-mount pelvis : imu_link (base_link 에서 (0, −0.09, 0.10)) — 학습 정책이 쓰는 위치
          --imu-mount torso  : 상체 upper_imu (upper_torso 에서 (0.0617, 0, 0.685), BHL 과 같은 위치)
"""
import argparse
import os
import sys
import threading
import time

ap = argparse.ArgumentParser()
ap.add_argument('--scene', choices=['board', 'bhl', 'pandora'], default='board')
ap.add_argument('--imu-mount', choices=['pelvis', 'torso'], default='pelvis', help='pandora: 센서 위치')
ap.add_argument('--headless', action='store_true')
ap.add_argument('--duration', type=float, default=0.0, help='초, 0 이면 창을 닫을 때까지')
ap.add_argument('--real-topic', default='/imu')
ap.add_argument('--sim-topic', default='/sim/imu')
ap.add_argument('--imu-on-link', action='store_true', help='bhl: URDF imu 링크에 직접 장착 (진동 비교용)')
ap.add_argument('--no-real', action='store_true', help='실물 입력 없이 천천히 도는 시험 모션')
ap.add_argument('--marker', default='', help='종료 시 상태를 적을 파일 (Kit 이 stdout 을 삼킬 때 확인용)')
args = ap.parse_args()

# 시스템 ROS(py3.10) 가 source 돼 있으면 내장 rclpy(py3.11) 와 충돌
if os.environ.get('ROS_DISTRO') and '/opt/ros' in os.environ.get('PYTHONPATH', ''):
    print('[imu_twin] 경고: /opt/ros 가 source 된 셸입니다. 새 셸에서 실행하세요.', file=sys.stderr)

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': args.headless, 'width': 1280, 'height': 720})

from isaacsim.core.utils.extensions import enable_extension  # noqa: E402

enable_extension('isaacsim.ros2.bridge')
app.update()

import numpy as np  # noqa: E402
import omni.graph.core as og  # noqa: E402
import usdrt.Sdf  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.objects import DynamicCuboid  # noqa: E402
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage  # noqa: E402
from isaacsim.sensors.physics import IMUSensor  # noqa: E402
from pxr import PhysxSchema, UsdPhysics  # noqa: E402

import rclpy  # noqa: E402  (isaacsim.ros2.bridge 내장 Humble)
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402

BHL_USD = os.path.expanduser(
    '~/Berkeley-Humanoid-Lite/source/berkeley_humanoid_lite_assets/data/robots/'
    'berkeley_humanoid/berkeley_humanoid_lite/usd/berkeley_humanoid_lite.usd')
IMU_OFFSET_IN_BASE = np.array([0.061722, 0.0, 0.685])   # URDF: base->imu_2 (0.0617,0,0.68) + imu_2->imu (0,0,0.005)
PANDORA_USD = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..',
                           'robots', 'pandora_v1arm', 'usd', 'pandora_v1arm.usd')
PELVIS_IMU_IN_BASE = np.array([0.0, -0.09, 0.10])         # pandora_v1arm.urdf imu_joint
Q_MOUNT_PANDORA = np.array([np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)])   # wxyz, z −90°: 센서 x = base_link −y


def quat_mul(a, b):  # wxyz
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_rotate(q, v):  # wxyz, v in body -> world
    qv = np.concatenate([[0.0], v])
    qc = q * np.array([1, -1, -1, -1])
    return quat_mul(quat_mul(q, qv), qc)[1:]


def disable_gravity(root_path):
    stage = get_current_stage()
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith(root_path) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)


def find_prim(root_path, name, link_only=False):
    """이름으로 prim 찾기. link_only 면 관절(UsdPhysics.Joint)은 건너뛰고 강체 링크만."""
    for prim in get_current_stage().Traverse():
        p = str(prim.GetPath())
        if not p.startswith(root_path) or prim.GetName() != name:
            continue
        if link_only and (prim.IsA(UsdPhysics.Joint) or not prim.HasAPI(UsdPhysics.RigidBodyAPI)):
            continue
        return p
    return None


# ---------------- scene ----------------
world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 200.0, rendering_dt=1.0 / 60.0)
world.scene.add_default_ground_plane()

if args.scene == 'board':
    # GY-BNO08X 를 3배 확대한 보드 (RViz 모델과 같은 배율). 원점 = 칩 중심 = 센서
    body_path = '/World/Board'
    center = np.array([0.0, 0.0, 0.5])
    world.scene.add(DynamicCuboid(prim_path=body_path, name='board', position=center,
                                  scale=np.array([0.078, 0.060, 0.0048]), mass=0.01,
                                  color=np.array([0.05, 0.25, 0.6])))
    imu_path = body_path + '/Imu'
    imu = IMUSensor(prim_path=imu_path, name='board_imu', frequency=100)
    disable_gravity(body_path)
    driver = SingleRigidPrim(body_path)
    offset = np.zeros(3)
elif args.scene == 'pandora':
    root = '/World/Pandora'
    if not os.path.exists(PANDORA_USD):
        sys.exit(f'[imu_twin] {PANDORA_USD} 없음 → isaac_sim/run_isaac.sh robots/pandora_v1arm/tools/urdf_to_usd.py 먼저 실행')
    add_reference_to_stage(PANDORA_USD, root)
    app.update()
    center = np.array([0.0, 0.0, 1.3])      # 발이 바닥에 닿지 않게 공중에 (bhl 과 같은 이유)
    base = find_prim(root, 'base_link', link_only=True)
    if args.imu_mount == 'pelvis':
        imu_path = base + '/Imu'
        imu = IMUSensor(prim_path=imu_path, name='pandora_imu', frequency=100,
                        translation=PELVIS_IMU_IN_BASE, orientation=Q_MOUNT_PANDORA)
    else:
        imu_path = find_prim(root, 'upper_torso', link_only=True) + '/Imu'
        imu = IMUSensor(prim_path=imu_path, name='pandora_imu', frequency=100, translation=IMU_OFFSET_IN_BASE)
    print(f'[imu_twin] PANDORA base={base} imu={imu_path} (mount {args.imu_mount})', flush=True)
    disable_gravity(root)
    art_root = next(str(p.GetPath()) for p in get_current_stage().Traverse()
                    if str(p.GetPath()).startswith(root) and p.HasAPI(UsdPhysics.ArticulationRootAPI))
    driver = SingleArticulation(art_root, name='pandora')
    world.scene.add(driver)
    offset = np.zeros(3)
else:
    root = '/World/BHL'
    add_reference_to_stage(BHL_USD, root)
    app.update()
    # base 원점은 발바닥 높이. 지면에 두고 회전시키면 다리가 바닥과 충돌해 IMU 값이 튄다 → 공중에 띄움
    center = np.array([0.0, 0.0, 1.2])
    base = find_prim(root, 'base', link_only=True)
    imu_link = find_prim(root, 'imu', link_only=True) or find_prim(root, 'imu_2', link_only=True)
    links = [str(p.GetPath()) for p in get_current_stage().Traverse()
             if str(p.GetPath()).startswith(root) and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    print(f'[imu_twin] BHL rigid links ({len(links)}):', ' '.join(l.rsplit('/', 1)[-1] for l in links), flush=True)
    # URDF 의 imu 링크는 질량 1e-9 kg 강체로 들어와 고정 관절이 크게 진동한다(가속도 수백 m/s2).
    # 회전 없는 고정 관절이므로 같은 위치를 base 에 오프셋으로 달아 base 의 운동을 그대로 읽는다.
    # --imu-on-link 로 링크 장착도 비교할 수 있다.
    if imu_link and args.imu_on_link:
        imu_path = imu_link + '/Imu'
        imu = IMUSensor(prim_path=imu_path, name='bhl_imu', frequency=100)
    else:
        imu_path = base + '/Imu'
        imu = IMUSensor(prim_path=imu_path, name='bhl_imu', frequency=100,
                        translation=IMU_OFFSET_IN_BASE)
    print(f'[imu_twin] BHL base={base} imu={imu_path} (imu link {"found" if imu_link else "merged"}, sensor on {"link" if imu_path.startswith(str(imu_link)) else "base+offset"})')
    disable_gravity(root)
    # imu(1e-9 kg)·imu_2(2 g) 링크는 질량이 너무 작아 관절 해석이 불안정 → 10 g 로 보정 (시각화·센서 시험용)
    for name in ('imu', 'imu_2'):
        lp = find_prim(root, name, link_only=True)
        if lp:
            UsdPhysics.MassAPI.Apply(get_current_stage().GetPrimAtPath(lp)).CreateMassAttr(0.01)
    art_root = None
    for prim in get_current_stage().Traverse():
        if str(prim.GetPath()).startswith(root) and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            art_root = str(prim.GetPath())
            break
    driver = SingleArticulation(art_root or root, name='bhl')
    world.scene.add(driver)
    offset = np.zeros(3)

# ---------------- OmniGraph: Isaac IMU -> ROS 2 ----------------
ns, topic = os.path.split(args.sim_topic.strip('/'))
keys = og.Controller.Keys
og.Controller.edit(
    # OnPhysicsStep 은 on-demand 그래프에서만 동작 (물리 스텝마다 = 200 Hz 로 평가)
    {'graph_path': '/ImuGraph', 'evaluator_name': 'execution',
     'pipeline_stage': og.GraphPipelineStage.GRAPH_PIPELINE_STAGE_ONDEMAND},
    {
        keys.CREATE_NODES: [
            ('Tick', 'isaacsim.core.nodes.OnPhysicsStep'),
            ('ReadIMU', 'isaacsim.sensors.physics.IsaacReadIMU'),
            ('SimTime', 'isaacsim.core.nodes.IsaacReadSimulationTime'),
            ('PubImu', 'isaacsim.ros2.bridge.ROS2PublishImu'),
        ],
        keys.CONNECT: [
            ('Tick.outputs:step', 'ReadIMU.inputs:execIn'),
            ('ReadIMU.outputs:execOut', 'PubImu.inputs:execIn'),
            ('ReadIMU.outputs:angVel', 'PubImu.inputs:angularVelocity'),
            ('ReadIMU.outputs:linAcc', 'PubImu.inputs:linearAcceleration'),
            ('ReadIMU.outputs:orientation', 'PubImu.inputs:orientation'),
            ('SimTime.outputs:simulationTime', 'PubImu.inputs:timeStamp'),
        ],
        keys.SET_VALUES: [
            ('ReadIMU.inputs:imuPrim', [usdrt.Sdf.Path(imu_path)]),
            ('ReadIMU.inputs:readGravity', True),
            ('PubImu.inputs:topicName', topic),
            ('PubImu.inputs:nodeNamespace', ns),
            ('PubImu.inputs:frameId', 'sim_imu'),
        ],
    },
)

# ---------------- real IMU subscriber ----------------
rclpy.init()
node = rclpy.create_node('isaac_imu_twin')
latest = {'q': None, 'w': None, 'n': 0}


def on_real(m: Imu):
    o = m.orientation
    latest['q'] = np.array([o.w, o.x, o.y, o.z])      # ROS(xyzw) -> Isaac(wxyz)
    latest['w'] = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])
    latest['n'] += 1


node.create_subscription(Imu, args.real_topic, on_real, qos_profile_sensor_data)
# 시뮬레이션 루프와 무관하게 실물 메시지를 계속 받도록 별도 스레드에서 spin (콜백은 최신 값만 저장)
threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

world.reset()
imu.initialize()
print(f'[imu_twin] scene={args.scene}, real={args.real_topic} -> sim {args.sim_topic}', flush=True)
t_warm = time.time()
world.step(render=True)          # 첫 렌더 스텝은 셰이더 컴파일로 수 분 걸릴 수 있음
print(f'[imu_twin] warm-up {time.time() - t_warm:.1f}s', flush=True)

t0 = time.time()
last_log = 0.0
steps = 0
while app.is_running():
    if args.no_real:
        t = world.current_time
        yaw = 0.5 * t
        q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        q = quat_mul(q, np.array([np.cos(0.3), np.sin(0.3), 0.0, 0.0]))   # 0.6 rad 기울임
        w_body = np.array([0.0, 0.0, 0.5])
    else:
        q, w_body = latest['q'], latest['w']
    if q is not None:
        # 원점(=센서 or base)을 고정점으로 두고 자세 적용, 각속도는 world 좌표로 넣는다
        q_sensor = q
        w_world = quat_rotate(q, w_body)          # 센서 축 각속도 -> world
        if args.scene == 'pandora':                # 센서 자세 -> base_link 자세
            q = quat_mul(q, Q_MOUNT_PANDORA * np.array([1, -1, -1, -1]))
        driver.set_world_pose(position=center + offset, orientation=q)
        if args.scene == 'board':
            driver.set_linear_velocity(np.zeros(3))
            driver.set_angular_velocity(w_world)
        else:
            driver.set_linear_velocity(np.zeros(3))
            driver.set_angular_velocity(w_world)
            # 팔다리를 영점 자세로 고정 (로봇 전체를 하나의 강체처럼 움직임)
            driver.set_joint_positions(np.zeros(driver.num_dof))
            driver.set_joint_velocities(np.zeros(driver.num_dof))
    world.step(render=True)
    steps += 1
    now = time.time() - t0
    if now - last_log > (1.0 if args.no_real else 5.0):
        fr = imu.get_current_frame()
        o = fr.get('orientation')
        la, av = fr.get('lin_acc'), fr.get('ang_vel')
        if la is not None and av is not None:
            print(f'[imu_twin]   sim |acc|={np.linalg.norm(np.asarray(la)):7.3f} m/s2  '
                  f'ang_vel={np.round(np.asarray(av), 3)} rad/s'
                  + (f'  (명령 body ang_vel={np.round(w_body, 3)}, 명령 센서 wxyz={np.round(q_sensor, 4)})'
                     if q is not None else ''), flush=True)
        print(f'[imu_twin] t={now:5.1f}s steps/s={steps / max(now, 1e-3):5.1f} real msgs={latest["n"]} sim imu wxyz='
              f'{np.round(np.asarray(o), 4) if o is not None else None}', flush=True)
        last_log = now
    if args.duration and now > args.duration:
        break

if args.marker:
    with open(args.marker, 'w') as f:
        f.write(f'steps={steps} real_msgs={latest["n"]} scene={args.scene}\n')
rclpy.shutdown()
app.close()
