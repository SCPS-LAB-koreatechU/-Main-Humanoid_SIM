"""Fixed-base upper-body BHL for the imitation-method comparison.

The torso is welded upright (no freejoint) and the leg joints are removed, so the
legs are rigid at their zero pose. Only the 10 arm joints remain, with the real
robot's gains and torque limits (kp 10 / kd 2 / 4 Nm, from bhl_constants).
"""

import mujoco

from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

from bhl_mjlab.robots.bhl.bhl_constants import BHL_ACTUATOR_ARM, get_spec

ARM_JOINT_NAMES: tuple[str, ...] = (
  "arm_left_shoulder_pitch_joint",
  "arm_left_shoulder_roll_joint",
  "arm_left_shoulder_yaw_joint",
  "arm_left_elbow_pitch_joint",
  "arm_left_elbow_roll_joint",
  "arm_right_shoulder_pitch_joint",
  "arm_right_shoulder_roll_joint",
  "arm_right_shoulder_yaw_joint",
  "arm_right_elbow_pitch_joint",
  "arm_right_elbow_roll_joint",
)
# Base height so the rigid legs hang clear of the floor.
BASE_HEIGHT = 0.9
# Extra mass per hand link to emulate a DexHand (1.09 kg vs 0.29 kg hand link).
DEXHAND_EXTRA_MASS = 0.8


def get_upper_spec(hand_extra_mass: float = 0.0) -> mujoco.MjSpec:
  spec = get_spec()
  legs = {j.name for j in spec.joints if j.name.startswith("leg_")}
  for s in list(spec.sensors):
    if s.objname in legs:
      spec.delete(s)
  for j in list(spec.joints):
    if j.type == mujoco.mjtJoint.mjJNT_FREE or j.name in legs:
      spec.delete(j)
  for k in list(spec.keys):
    spec.delete(k)
  if hand_extra_mass:
    for side in ("left", "right"):
      spec.body(f"arm_{side}_hand_link").mass += hand_extra_mass
  return spec


def get_upper_robot_cfg(hand_extra_mass: float = 0.0) -> EntityCfg:
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(
      pos=(0.0, 0.0, BASE_HEIGHT),
      joint_pos={".*": 0.0},
      joint_vel={".*": 0.0},
    ),
    collisions=(
      CollisionCfg(
        geom_names_expr=(".*_collision",),
        contype=1,
        conaffinity=1,
        condim=1,
        priority=0,
      ),
    ),
    spec_fn=lambda: get_upper_spec(hand_extra_mass),
    articulation=EntityArticulationInfoCfg(
      actuators=(BHL_ACTUATOR_ARM,), soft_joint_pos_limit_factor=0.9
    ),
  )


ARM_ACTION_SCALE = 0.25 * 4.0 / 10.0  # 0.25 * effort / kp, same rule as tracking
