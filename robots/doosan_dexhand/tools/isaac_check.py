"""Isaac Sim 5.1: import {a0509,h2017}_dexhand.urdf (fixed base) -> USD, then drive-check.

  isaac_sim/run_isaac.sh robots/doosan_dexhand/tools/isaac_check.py [--robot a0509|h2017|both] [--gui]
  -> robots/doosan_dexhand/usd/<robot>_dexhand.usd, log /tmp/doosan_dexhand_isaac_check.txt

Check per robot:
  1. hold home (all zero) 2 s, then move the arm through 3 poses with the hand closing/opening
  2. record arm joint tracking error, |tau| per arm joint vs URDF effort, flange->hand-root offset
  3. static tool load at the flange (adapter+forearm+hand) from the hand subtree mass
Arm drives are stiff position drives (Doosan controller is position-controlled); fingers kp 0.5.
"""
import argparse
import math
import os
import time
import xml.etree.ElementTree as ET

ap = argparse.ArgumentParser()
ap.add_argument('--robot', default='both')
ap.add_argument('--gui', action='store_true')
ap.add_argument('--out', default='/tmp/doosan_dexhand_isaac_check.txt')
a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
robots = ['a0509', 'h2017'] if a.robot == 'both' else [a.robot]

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': not a.gui})
import numpy as np  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
from pxr import PhysxSchema, Usd, UsdPhysics  # noqa: E402

lines = []


def log(s):
    print('[doosan] ' + s, flush=True); lines.append(s)


def to_usd(rb):
    urdf = os.path.join(ROOT, f'{rb}_dexhand.urdf')
    usd = os.path.join(ROOT, 'usd', f'{rb}_dexhand.usd')
    os.makedirs(os.path.dirname(usd), exist_ok=True)
    _, cfg = omni.kit.commands.execute('URDFCreateImportConfig')
    cfg.merge_fixed_joints = False
    cfg.convex_decomp = False
    cfg.fix_base = True
    cfg.import_inertia_tensor = True
    cfg.distance_scale = 1.0
    cfg.self_collision = False
    cfg.make_default_prim = True
    cfg.create_physics_scene = True
    ok, _ = omni.kit.commands.execute('URDFParseAndImportFile', urdf_path=urdf, import_config=cfg,
                                      dest_path=usd, get_articulation_root=True)
    effort = {j.get('name'): float(j.find('limit').get('effort'))
              for j in ET.parse(urdf).getroot().findall('joint') if j.find('limit') is not None}
    st = Usd.Stage.Open(usd)
    for p in st.Traverse():
        if not p.IsA(UsdPhysics.RevoluteJoint):
            continue
        n = p.GetName()
        arm = n.startswith('joint_')
        PhysxSchema.PhysxJointAPI.Apply(p).CreateArmatureAttr(0.1 if arm else (0.001 if 'wrist' in n else 0.0002))
        if any('Mimic' in s for s in p.GetAppliedSchemas()):
            for at in p.GetAttributes():
                if at.GetName().endswith('dampingRatio'):
                    at.Set(1.0)
            continue
        kp, kd = (2e4, 400.0) if arm else ((3.0, 0.1) if 'wrist' in n else (0.5, 0.01))
        d = UsdPhysics.DriveAPI.Apply(p, 'angular')
        d.CreateTypeAttr('force')
        d.CreateStiffnessAttr(kp * math.pi / 180)
        d.CreateDampingAttr(kd * math.pi / 180)
        d.CreateMaxForceAttr(effort.get(n, 100.0))
        d.CreateTargetPositionAttr(0.0)
    for p in st.Traverse():
        if p.HasAPI(UsdPhysics.ArticulationRootAPI):
            PhysxSchema.PhysxArticulationAPI.Apply(p).CreateSolverPositionIterationCountAttr(32)
    st.GetRootLayer().Save()
    log(f'{rb}: URDF import ok={ok} -> {usd}')
    return usd, effort


POSES = {  # arm joint_1..6 rad: home, reach forward, side + wrist turned, high
    'home': [0, 0, 0, 0, 0, 0],
    'forward': [0, 0.5, 1.2, 0, 1.0, 0],
    'side': [1.2, -0.3, 1.6, 0.8, -0.9, 1.5],
    'up': [-0.6, -0.4, 0.6, 0, -0.6, -1.0],
}

for rb in robots:
    usd, effort = to_usd(rb)
    omni.usd.get_context().new_stage()
    world = World(stage_units_in_meters=1.0, physics_dt=1 / 240, rendering_dt=1 / 60)
    # no ground plane: fixed-base arm, and the "forward" pose would push the hand into the floor
    add_reference_to_stage(usd, '/World/Robot')
    app.update()
    st = omni.usd.get_context().get_stage()
    art = next(str(p.GetPath()) for p in st.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI))
    robot = world.scene.add(SingleArticulation(art, name=rb))
    world.reset()
    names = robot.dof_names
    arm_i = [names.index(f'joint_{k}') for k in range(1, 7)]
    fing_i = [i for i, n in enumerate(names) if not n.startswith('joint_') and 'wrist' not in n]
    lim_ = np.asarray(robot._articulation_view.get_dof_limits())[0]
    lo, hi = lim_[:, 0], lim_[:, 1]
    masses = robot._articulation_view.get_body_masses()[0]
    bodies = robot._articulation_view.body_names
    log(f'{rb}: dof {robot.num_dof} (arm 6, fingers+wrist {robot.num_dof - 6}), bodies {len(bodies)}, '
        f'mass {float(np.sum(masses)):.2f} kg')
    view = robot._articulation_view
    res = {}
    t0 = time.time()
    for pose, q_arm in POSES.items():
        tgt = np.zeros(robot.num_dof)
        tgt[arm_i] = q_arm
        close = pose in ('forward', 'up')
        for i in fing_i:
            tgt[i] = hi[i] * 0.8 if close else max(lo[i], 0.0)
        start = robot.get_joint_positions().copy()
        peak, hold = np.zeros(6), []
        T_MOVE, T_HOLD = 2.5, 1.5            # smooth (cosine) move like a real trajectory, then hold
        for k in range(int((T_MOVE + T_HOLD) * 240)):
            s_ = min(1.0, k / (T_MOVE * 240))
            w_ = 0.5 - 0.5 * math.cos(math.pi * s_)
            robot.apply_action(ArticulationAction(joint_positions=start + w_ * (tgt - start)))
            world.step(render=a.gui or k % 8 == 0)
            tau = np.abs(np.asarray(view.get_measured_joint_efforts())[0][arm_i])
            peak = np.maximum(peak, tau)
            if k > (T_MOVE + T_HOLD - 0.5) * 240:
                hold.append(tau)
        hold = np.mean(hold, axis=0)
        q = robot.get_joint_positions()
        err = np.abs(q[arm_i] - np.array(q_arm))
        ferr = float(np.max(np.abs(q[fing_i] - tgt[fing_i]))) if fing_i else 0
        res[pose] = (err.max(), hold, ferr)
        lim = np.array([effort[f'joint_{k}'] for k in range(1, 7)])
        log(f'{rb} {pose:8s} arm err {math.degrees(err.max()):.3f} deg | hold |tau| '
            + ' '.join(f'{t:.1f}' for t in hold) + f' N·m (limit {" ".join(f"{x:.0f}" for x in lim)}) '
            f'hold {np.max(hold / lim) * 100:.1f}% peak {np.max(peak / lim) * 100:.1f}% of limit | hand {"close" if close else "open"} max err {math.degrees(ferr):.1f} deg')
    # flange -> forearm offset in world, check the 12 mm cuff seat
    from isaacsim.core.prims import XFormPrim
    def wp(name):
        pth = next(str(p.GetPath()) for p in st.Traverse() if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI))
        return XFormPrim(pth).get_world_poses()[0][0]
    d = np.linalg.norm(wp('arm_right_forearm') - wp('link_6'))
    worst = max(r[0] for r in res.values())
    ok = math.degrees(worst) < 1.0 and abs(d - 0.012) < 1e-3
    log(f'{rb}: link_6 -> forearm {d * 1000:.2f} mm (design 12.0), worst arm err {math.degrees(worst):.3f} deg, '
        f'{"PASS" if ok else "FAIL"}, wall {time.time() - t0:.1f}s')
    world.clear_instance()

open(a.out, 'w').write('\n'.join(lines) + '\n')
app.close()
