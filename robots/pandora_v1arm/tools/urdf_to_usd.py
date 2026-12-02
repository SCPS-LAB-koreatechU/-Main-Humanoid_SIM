"""pandora_v1arm.urdf -> USD (Isaac Sim 5.1 URDF importer, headless).

  isaac_sim/run_isaac.sh robots/pandora_v1arm/tools/urdf_to_usd.py [--fix-base]
  -> robots/pandora_v1arm/usd/pandora_v1arm.usd (+ configuration/, keep them together)

- floating base (Isaac Lab 등에서 쓰는 기본). --fix-base 면 base_link 를 world 에 고정
- 고정 관절은 합치지 않음 (imu_link, upper_imu 같은 프레임 유지), 자체 충돌 꺼짐
- 위치 드라이브: 그룹별 kp/kd/armature, 최대 힘 = URDF <limit effort>
  다리·허리 = mjlab PANDORA 값 (10 Hz, 감쇠비 2, 추정 로터 관성; 실측 아님)
  발목 = 서 있기 시험값 kp 800 (robots/pandora_s1/README), 팔·손목·손가락 = 상체 묶음 시뮬 추정값
- mimic 관절(Flexor/DIP) 은 PhysxMimicJointAPI, 감쇠비 1 (기본 0.005 는 손 전체가 떨림)
"""
import argparse
import math
import os
import re
import sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--urdf', default=os.path.join(ROOT, 'pandora_v1arm.urdf'))
ap.add_argument('--out', default=os.path.join(ROOT, 'usd'))
ap.add_argument('--fix-base', action='store_true')
a = ap.parse_args()

usd_path = os.path.join(a.out, 'pandora_v1arm' + ('_fixed' if a.fix_base else '') + '.usd')
os.makedirs(a.out, exist_ok=True)
effort = {j.get('name'): float(j.find('limit').get('effort'))
          for j in ET.parse(a.urdf).getroot().findall('joint') if j.find('limit') is not None}

from isaacsim import SimulationApp  # noqa: E402

kit = SimulationApp({'headless': True})
import omni.kit.commands  # noqa: E402
from pxr import PhysxSchema, Usd, UsdPhysics  # noqa: E402

_, cfg = omni.kit.commands.execute('URDFCreateImportConfig')
cfg.merge_fixed_joints = False
cfg.convex_decomp = False
cfg.fix_base = a.fix_base
cfg.import_inertia_tensor = True
cfg.distance_scale = 1.0
cfg.self_collision = False
cfg.make_default_prim = True
cfg.create_physics_scene = True
ok, prim_path = omni.kit.commands.execute('URDFParseAndImportFile', urdf_path=a.urdf, import_config=cfg,
                                          dest_path=usd_path, get_articulation_root=True)
print(f'[usd] import ok={ok} root={prim_path}', flush=True)
if not ok:
    kit.close(); sys.exit(1)

W = 2 * math.pi * 10.0
# name regex -> (kp N·m/rad, kd N·m·s/rad, armature kg·m²)
GROUPS = [
    (r'PEL19_.*_(J1|knee)_joint|W_(ROLL|PITCH)_joint', (0.2 * W ** 2, 4 * 0.2 * W, 0.2)),
    (r'PEL19_.*_(J2|J3)_joint|W_YAW_joint', (0.075 * W ** 2, 4 * 0.075 * W, 0.075)),
    (r'PEL19_.*_ankle_(pitch|roll)_joint', (800.0, 40.0, 0.075)),
    (r'arm_.*_wrist_.*', (3.0, 0.1, 0.001)),
    (r'arm_.*', (20.0, 1.0, 0.005)),
    (r'[LR]_.*', (0.5, 0.01, 0.0002)),
]


def group(jn):
    for pat, g in GROUPS:
        if re.fullmatch(pat, jn):
            return g
    raise KeyError(jn)


stage = Usd.Stage.Open(usd_path)
n_drive = n_mimic = 0
for p in stage.Traverse():
    if not p.IsA(UsdPhysics.RevoluteJoint):
        continue
    jn = p.GetName()
    kp, kd, arm = group(jn)
    PhysxSchema.PhysxJointAPI.Apply(p).CreateArmatureAttr(arm)
    if any('Mimic' in s for s in p.GetAppliedSchemas()):
        for at in p.GetAttributes():
            if at.GetName().endswith('dampingRatio'):
                at.Set(1.0)
        n_mimic += 1
        continue
    d = UsdPhysics.DriveAPI.Apply(p, 'angular')
    d.CreateTypeAttr('force')
    d.CreateStiffnessAttr(kp * math.pi / 180.0)      # USD 각도 드라이브는 deg 단위
    d.CreateDampingAttr(kd * math.pi / 180.0)
    d.CreateMaxForceAttr(effort.get(jn, 1000.0))
    d.CreateTargetPositionAttr(0.0)
    n_drive += 1
# PANDORA README: 112 kg 몸 대 2 kg 발 질량비 때문에 위치 반복 8~16회면 서지 못함 -> 32
for p in stage.Traverse():
    if p.HasAPI(UsdPhysics.ArticulationRootAPI):
        api = PhysxSchema.PhysxArticulationAPI.Apply(p)
        api.CreateSolverPositionIterationCountAttr(32)
        api.CreateSolverVelocityIterationCountAttr(1)
stage.GetRootLayer().Save()
print(f'[usd] drives={n_drive} mimic={n_mimic} fix_base={a.fix_base} -> {usd_path}', flush=True)
kit.close()
