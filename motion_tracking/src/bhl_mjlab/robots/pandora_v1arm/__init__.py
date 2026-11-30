"""Whole-body robot: PANDORA S1 legs + 3-axis waist with our humanoid's upper body.

The PANDORA 20 kg reference box is removed and the BHL v1arm upper body (torso
"base" + both arms with the DexHand V1 forearms, the bhl_v1arm model) is mounted
on the waist yaw link W_YAW in its place:
  - the torso mesh bottom (z = 0.59 in the BHL base frame) sits where the box
    bottom was (W_YAW + 0.007 m), BHL forward/left (+x/+y) turned to PANDORA
    forward/left (-y/+x) -> shoulders ~0.18 m above W_YAW (~1.62 m from the floor
    at the home pose)
  - upper body total = 20 kg (the PANDORA design load): arms 2 x 2.81 kg as
    modelled, the torso body (4.44 kg in BHL) is raised to 14.38 kg (assumed
    battery / computer payload; CoM kept, inertia scaled by the same factor)
The BHL torso body is renamed "upper_torso". Arm actuators = real tuned v1arm
gains; legs / waist = PANDORA motors. wrist=False keeps the wrists rigid.
"""

from pathlib import Path

import mujoco
import numpy as np

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from bhl_mjlab.robots import pandora_s1 as P
from bhl_mjlab.robots.bhl_v1arm import (
  ACTUATOR_WRIST, ACTUATORS_ARM, ARM_ACTION_SCALE, V1ARM_XML, get_v1arm_spec)

UPPER_TOTAL_KG = 20.0
BOX = P.TORSO                      # removed
TORSO = "upper_torso"
MOUNT_Z = 0.007 - 0.59             # BHL base origin relative to W_YAW
ANCHOR, FEET = P.ANCHOR, P.FEET
HANDS = ("arm_left_index_bulk", "arm_right_index_bulk")
BODIES = tuple(b for b in P.BODIES if b != BOX) + (TORSO,) + tuple(
  f"arm_{s}_{b}" for s in ("left", "right")
  for b in ("shoulder_roll", "elbow_pitch", "forearm", "index_bulk"))
FOOT_GEOMS = P.FOOT_GEOMS
_RZ_M90 = [np.sqrt(0.5), 0.0, 0.0, -np.sqrt(0.5)]


def get_spec(wrist: bool = False, hand_extra_mass: float = 0.0,
             cad_visual: bool | None = None) -> mujoco.MjSpec:
  spec = P.get_spec(cad_visual=cad_visual)
  spec.delete(spec.body(BOX))
  up = get_v1arm_spec(full=False, wrist=wrist, hand_extra_mass=hand_extra_mass)
  for e in list(up.sensors) + list(up.actuators):
    up.delete(e)
  for st in list(up.sites):  # BHL imu sites clash with PANDORA's base imu
    st.name = "upper_" + st.name
  for s in ("left", "right"):  # legs of the BHL model are not used
    up.delete(up.body(f"leg_{s}_hip_roll"))
  m = up.compile()
  arm_mass = sum(float(m.body_subtreemass[m.body(f"arm_{s}_shoulder_pitch").id])
                 for s in ("left", "right"))
  torso = up.body("base")
  k = (UPPER_TOTAL_KG - arm_mass) / torso.mass
  torso.mass = UPPER_TOTAL_KG - arm_mass
  torso.inertia = [float(i) * k for i in torso.inertia]
  torso.pos = [0, 0, 0]; torso.quat = [1, 0, 0, 0]
  frame = spec.body("W_YAW").add_frame(pos=[0, 0, MOUNT_Z], quat=_RZ_M90)
  frame.attach_body(torso, "", "")
  spec.body("base").name = TORSO
  for g in spec.geoms:
    if g.name == "base_collision":
      g.name = "upper_torso_collision"
  _use_v1arm_visuals(spec)
  return spec


# get_v1arm_spec() starts from the original BHL model and grafts the v1arm only from
# the elbow roll down, so the torso and shoulder..elbow-pitch links carried the old BHL
# visuals (open frame torso). Body frames and masses are identical (checked), so only
# the visual meshes are swapped for the real v1arm ones (panel torso, v1arm upper arms).
_V1_VISUAL_BODIES = {"base": TORSO} | {
  f"arm_{s}_{j}": f"arm_{s}_{j}" for s in ("left", "right")
  for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch")}


# torso mesh without the two hip motor housings of the old BHL legs
# (~/humanoid_sim/pandora_s1/build_torso_visual.py)
TORSO_MESH = Path(__file__).parent / "meshes" / "torso_visual_nohip.stl"
UPPER_RGBA = [0.55, 0.58, 0.56, 1.0]   # v1arm colour, made opaque (source alpha 0.64-0.77)


def _use_v1arm_visuals(spec: mujoco.MjSpec) -> None:
  v1 = mujoco.MjSpec.from_file(str(V1ARM_XML))
  mdir = V1ARM_XML.parent / "meshes"
  for src, dst in _V1_VISUAL_BODIES.items():
    body = spec.body(dst)
    for g in list(body.geoms):
      if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 0 and g.conaffinity == 0:
        spec.delete(g)
    for g in v1.body(src).geoms:
      if g.type != mujoco.mjtGeom.mjGEOM_MESH or g.contype or g.conaffinity:
        continue
      vm = v1.mesh(g.meshname); name = f"v1vis_{g.meshname}"
      f = TORSO_MESH if src == "base" and TORSO_MESH.exists() else mdir / vm.file
      if spec.mesh(name) is None:
        spec.add_mesh(name=name, file=str(f), scale=list(vm.scale))
      body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=list(g.pos), quat=list(g.quat),
                    contype=0, conaffinity=0, group=1, density=0, rgba=UPPER_RGBA)


HOME = EntityCfg.InitialStateCfg(
  pos=P.HOME.pos, joint_pos=dict(P.HOME.joint_pos), joint_vel={".*": 0.0})

COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",), contype=1, conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision": 1},
  priority={FOOT_GEOMS: 1, ".*": 0}, friction={FOOT_GEOMS: (0.8,)})


def _acts(wrist):
  return (P.ACT_BIG, P.ACT_SMALL) + ACTUATORS_ARM + ((ACTUATOR_WRIST,) if wrist else ())


def get_robot_cfg(wrist: bool = False, hand_extra_mass: float = 0.0) -> EntityCfg:
  return EntityCfg(
    init_state=HOME, collisions=(COLLISION,),
    spec_fn=lambda: get_spec(wrist, hand_extra_mass),
    articulation=EntityArticulationInfoCfg(actuators=_acts(wrist),
                                           soft_joint_pos_limit_factor=0.9))


def action_scale(wrist: bool = False) -> dict[str, float]:
  out = P.action_scale()
  out.update({n: ARM_ACTION_SCALE for a in ACTUATORS_ARM for n in a.target_names_expr})
  if wrist:
    for n in ACTUATOR_WRIST.target_names_expr:
      out[n] = 0.25 * ACTUATOR_WRIST.effort_limit / ACTUATOR_WRIST.stiffness
  return out
