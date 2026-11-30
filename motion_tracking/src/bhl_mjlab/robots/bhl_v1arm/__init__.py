"""BHL with the control-PC v1arm forearms (DexHand V1 forearm, 3-axis wrist, hand).

The real robot is the BHL body/legs with the stock forearm replaced by the
DexHand V1 forearm (urdf berkeley_humanoid_lite_v1arm.urdf in ~/teleop). The
shoulder..elbow-pitch frames are identical to bhl.xml, so the model is built by
grafting the v1arm ``arm_*_elbow_roll`` subtree (MJCF made by
scripts/build_v1arm_mjcf.py) onto the stock BHL spec.

  full=True   floating base + legs (whole-body tracking)
  full=False  torso welded upright, legs removed (upper-body tasks)
  wrist=True  the three wrist joints per arm are actuated, else rigid at zero
Fingers are always rigid (open hand).
"""

from dataclasses import replace
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from bhl_mjlab.robots.bhl.bhl_constants import (
  BHL_ACTUATOR_ANKLE,
  BHL_ACTUATOR_LEG,
  FULL_COLLISION,
  HOME_KEYFRAME,
  get_spec,
)

V1ARM_XML = Path(__file__).parent / "v1arm_raw.xml"
SIDES = ("left", "right")
ARM_JOINTS = tuple(
  f"arm_{s}_{j}_joint"
  for s in SIDES
  for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow_pitch",
            "elbow_roll")
)
WRIST_JOINTS = tuple(
  f"arm_{s}_{j}_joint" for s in SIDES
  for j in ("wrist_pitch_lower", "wrist_yaw", "wrist_pitch_upper")
)
HAND_BODIES = ("arm_left_index_bulk", "arm_right_index_bulk")  # palm / hand base
FOREARM_BODIES = ("arm_left_forearm", "arm_right_forearm")
# Bodies of the grafted subtree that get self-collision (fingers do not).
_COLLIDE = ("forearm", "index_bulk")  # palm; finer hand parts are visual only

# Real v1arm arm gains, tuned on the robot 2026-11-06 (bhl_arms_left_tuned.yaml).
# The firmware runs at the rotor (gear ratio 1 in firmware), so joint values are
# kp * G^2, kd * G^2, torque_limit * G with G = 15. Check: elbow pitch kp 0.6 ->
# 135 Nm/rad; holding -90 deg at 2.1 A (3.7 Nm) predicts 1.6 deg sag, measured 1.53.
# (The earlier sim value kp 10 / 4 Nm was the stock BHL arm and cannot lift the
# DexHand forearm, which needs ~8 Nm at the shoulder held level.)
_G = 15.0
_ARM_ARMATURE = 0.008  # rotor inertia not measured; ~3.5e-5 kg m^2 x G^2


def _arm(joint: str, kp: float, kd: float, tlim: float) -> BuiltinPositionActuatorCfg:
  return BuiltinPositionActuatorCfg(
    target_names_expr=(f"arm_.*_{joint}_joint",), stiffness=kp * _G**2,
    damping=kd * _G**2, effort_limit=tlim * _G, armature=_ARM_ARMATURE)


ACTUATORS_ARM = (
  _arm("shoulder_pitch", 1.5, 0.01, 1.8),   # 337.5 Nm/rad, 27 Nm
  _arm("shoulder_roll", 0.6, 0.01, 1.2),    # 135, 18 Nm
  _arm("shoulder_yaw", 1.0, 0.01, 1.2),     # 225, 18 Nm
  _arm("elbow_pitch", 0.6, 0.0075, 1.2),    # 135, 18 Nm
  _arm("elbow_roll", 0.5, 0.01, 0.5),       # 112.5, 7.5 Nm
)
# Policy action scale for the arm joints [rad]. 0.25 * effort / kp would be only
# 0.02 rad for these stiff joints, so a fixed scale is used instead.
ARM_ACTION_SCALE = 0.5
# Feetech SCS wrist servos (hardware_joints.yaml). Gains are not measured yet:
# SCS15 stall torque ~1.5 Nm, position loop modelled as kp 4 / kd 0.2.
ACTUATOR_WRIST = BuiltinPositionActuatorCfg(
  target_names_expr=("arm_.*_wrist_.*_joint",),
  stiffness=4.0,
  damping=0.2,
  effort_limit=1.5,
  armature=0.005,
)


def _graft(spec: mujoco.MjSpec) -> None:
  for side in SIDES:
    v1 = mujoco.MjSpec.from_file(str(V1ARM_XML))
    v1.meshdir = str(V1ARM_XML.parent / "meshes")
    for e in list(v1.equalities):  # finger mimic couplings; fingers are rigid here
      v1.delete(e)
    spec.delete(spec.body(f"arm_{side}_elbow_roll"))
    frame = spec.body(f"arm_{side}_elbow_pitch").add_frame()
    frame.attach_body(v1.body(f"arm_{side}_elbow_roll"), f"{side}_", "")
  # attach() prefixes every name; strip it back so joint/body names match the URDF.
  for side in SIDES:
    p = f"{side}_"
    for coll in (spec.bodies, spec.joints, spec.geoms, spec.meshes, spec.materials):
      for e in coll:
        if e.name.startswith(p + "arm_") or e.name.startswith(p + "L_") or \
           e.name.startswith(p + "R_"):
          e.name = e.name[len(p):]
  for g in spec.geoms:
    body = g.parent.name
    if g.contype == 0 and g.conaffinity == 0:
      continue  # visual
    if body.startswith("arm_") and any(body.endswith(c) for c in _COLLIDE):
      if not g.name:
        g.name = f"{body}_{len([x for x in spec.geoms if x.name.startswith(body)])}_collision"
    elif not g.name.endswith("_collision"):
      g.contype = g.conaffinity = 0  # wrist / finger parts: visual only


def get_v1arm_spec(full: bool, wrist: bool, hand_extra_mass: float = 0.0
                   ) -> mujoco.MjSpec:
  spec = get_spec()
  _graft(spec)
  drop = {j.name for j in spec.joints if j.name.startswith(("L_", "R_"))}
  if not wrist:
    drop |= set(WRIST_JOINTS)
  if not full:
    drop |= {j.name for j in spec.joints if j.name.startswith("leg_")}
  for s in list(spec.sensors):
    if s.objname in drop:
      spec.delete(s)
  for j in list(spec.joints):
    if j.name in drop or (not full and j.type == mujoco.mjtJoint.mjJNT_FREE):
      spec.delete(j)
  for k in list(spec.keys):
    spec.delete(k)
  if hand_extra_mass:
    for b in HAND_BODIES:
      spec.body(b).mass += hand_extra_mass
  return spec


UPPER_BASE_HEIGHT = 0.9


def _legs(leg_effort_scale: float):
  """Leg/ankle actuators; a scale > 1 is a sim-only study (e.g. deep squats that
  the real 6 Nm knees cannot hold), never for deployment."""
  if leg_effort_scale == 1.0:
    return (BHL_ACTUATOR_LEG, BHL_ACTUATOR_ANKLE)
  return tuple(replace(a, effort_limit=a.effort_limit * leg_effort_scale)
               for a in (BHL_ACTUATOR_LEG, BHL_ACTUATOR_ANKLE))


def get_v1arm_robot_cfg(full: bool, wrist: bool, hand_extra_mass: float = 0.0,
                        leg_effort_scale: float = 1.0) -> EntityCfg:
  acts = ACTUATORS_ARM + ((ACTUATOR_WRIST,) if wrist else ())
  if full:
    acts += _legs(leg_effort_scale)
    init, coll = HOME_KEYFRAME, FULL_COLLISION
  else:
    init = EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, UPPER_BASE_HEIGHT), joint_pos={".*": 0.0},
      joint_vel={".*": 0.0},
    )
    coll = CollisionCfg(geom_names_expr=(".*_collision",), contype=1,
                        conaffinity=1, condim=1, priority=0)
  return EntityCfg(
    init_state=init,
    collisions=(coll,),
    spec_fn=lambda: get_v1arm_spec(full, wrist, hand_extra_mass),
    articulation=EntityArticulationInfoCfg(actuators=acts,
                                           soft_joint_pos_limit_factor=0.9),
  )


def action_scale(full: bool, wrist: bool, leg_effort_scale: float = 1.0
                 ) -> dict[str, float]:
  acts = [ACTUATOR_WRIST] if wrist else []
  if full:
    acts += list(_legs(leg_effort_scale))
  out = {n: ARM_ACTION_SCALE for a in ACTUATORS_ARM for n in a.target_names_expr}
  for a in acts:
    assert a.effort_limit is not None
    for n in a.target_names_expr:
      out[n] = 0.25 * a.effort_limit / a.stiffness
  return out
