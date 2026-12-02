"""Isaac Sim 5.1 load / stand / IMU check of usd/pandora_v1arm.usd (floating base).

  isaac_sim/run_isaac.sh robots/pandora_v1arm/tools/isaac_check.py [--seconds 10] [--gui]

- 관절 수·이름·총질량 출력
- 영점 자세 위치 PD 유지로 바닥에 세워 N 초: 루트 높이·기울기·관절 오차 기록
- IMU: imu_link 위치(base_link 에서 (0, −0.09, 0.10), rpy (0,0,−90°) = x 전방)에 IMUSensor 를
  base_link + 오프셋으로 붙여 정지 시 |a| ≈ 9.81, 축 방향 확인
결과는 --out (기본 /tmp/pandora_v1arm_isaac_check.txt) 에도 적음 (Kit 이 stdout 을 삼킬 때 대비)
"""
import argparse
import math
import os
import time

ap = argparse.ArgumentParser()
ap.add_argument('--seconds', type=float, default=10.0)
ap.add_argument('--gui', action='store_true')
ap.add_argument('--height', type=float, default=0.93, help='base_link 초기 높이 m')
ap.add_argument('--out', default='/tmp/pandora_v1arm_isaac_check.txt')
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USD = os.path.join(ROOT, 'usd', 'pandora_v1arm.usd')

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': not a.gui})
import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage, get_current_stage  # noqa: E402
from isaacsim.sensors.physics import IMUSensor  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

lines = []


def log(s):
    print('[check] ' + s, flush=True); lines.append(s)


world = World(stage_units_in_meters=1.0, physics_dt=1 / 200, rendering_dt=1 / 50)
world.scene.add_default_ground_plane()
root = '/World/Robot'
add_reference_to_stage(USD, root)
app.update()
stage = get_current_stage()
art = next(str(p.GetPath()) for p in stage.Traverse()
           if str(p.GetPath()).startswith(root) and p.HasAPI(UsdPhysics.ArticulationRootAPI))
base = next(str(p.GetPath()) for p in stage.Traverse()
            if str(p.GetPath()).startswith(root) and p.GetName() == 'base_link' and p.HasAPI(UsdPhysics.RigidBodyAPI))
s = math.sqrt(0.5)
imu = IMUSensor(prim_path=base + '/Imu', name='pelvis_imu', frequency=200,
                translation=np.array([0.0, -0.09, 0.10]), orientation=np.array([s, 0.0, 0.0, -s]))
robot = SingleArticulation(art, name='robot', position=np.array([0, 0, a.height]))
world.scene.add(robot)
world.reset()
imu.initialize()

names = robot.dof_names
log(f'articulation {art}, dof {robot.num_dof}, bodies {robot._articulation_view.num_bodies}')
masses = robot._articulation_view.get_body_masses()
log(f'total mass {float(np.sum(masses)):.3f} kg')
log('dof: ' + ' '.join(names))
q0 = np.zeros(robot.num_dof)
robot.set_joint_positions(q0)
robot.get_articulation_controller().apply_action(
    __import__('isaacsim.core.utils.types', fromlist=['ArticulationAction']).ArticulationAction(joint_positions=q0))

t0, hist = time.time(), []
n = int(a.seconds / world.get_physics_dt())
for k in range(n):
    world.step(render=a.gui or k % 4 == 0)
    if k % 20 == 0:
        p, q = robot.get_world_pose()
        w, x, y, z = q
        tilt = math.degrees(math.acos(max(-1, min(1, 1 - 2 * (x * x + y * y)))))
        jerr = float(np.max(np.abs(robot.get_joint_positions() - q0)))
        fr = imu.get_current_frame()
        acc = np.asarray(fr['lin_acc'])
        hist.append((k * world.get_physics_dt(), p[2], tilt, jerr, acc))
for t, h, tilt, jerr, acc in hist[::25] + hist[-1:]:
    log(f't={t:5.2f}s base z={h:.3f} m tilt={tilt:5.2f} deg max|q-q0|={jerr:.3f} rad imu acc={np.round(acc, 2)} |a|={np.linalg.norm(acc):.2f}')
jp = robot.get_joint_positions()
worst = np.argsort(-np.abs(jp))[:5]
log('largest joint deviations: ' + ', '.join(f'{names[i]}={jp[i]:+.3f}' for i in worst))
ok = hist[-1][1] > 0.8 and hist[-1][2] < 5
log(f'STAND {"PASS" if ok else "FAIL"} (final z {hist[-1][1]:.3f} m, tilt {hist[-1][2]:.2f} deg), wall {time.time() - t0:.1f}s')
open(a.out, 'w').write('\n'.join(lines) + '\n')
app.close()
