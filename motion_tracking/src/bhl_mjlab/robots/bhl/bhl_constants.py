"""Berkeley Humanoid Lite (22 DOF, no hands) constants for mjlab.

Gains and torque limits follow the real robot
(Berkeley-Humanoid-Lite/configs/policy_humanoid.yaml): arms kp 10 / kd 2 / 4 Nm,
legs kp 20 / kd 2 / 6 Nm. Keep these in sync with the onboard controller,
otherwise the policy will not transfer.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

BHL_XML: Path = Path(__file__).parent / "bhl.xml"


def get_spec() -> mujoco.MjSpec:
  if not (BHL_XML.parent / "meshes").exists():
    raise FileNotFoundError(
      "BHL meshes missing. Run: python3 motion_tracking/tools/build_bhl_mjcf.py"
    )
  return mujoco.MjSpec.from_file(str(BHL_XML))


# Joint order used by the real robot and by the motion CSVs.
BHL_JOINT_NAMES: tuple[str, ...] = (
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
  "leg_left_hip_roll_joint",
  "leg_left_hip_yaw_joint",
  "leg_left_hip_pitch_joint",
  "leg_left_knee_pitch_joint",
  "leg_left_ankle_pitch_joint",
  "leg_left_ankle_roll_joint",
  "leg_right_hip_roll_joint",
  "leg_right_hip_yaw_joint",
  "leg_right_hip_pitch_joint",
  "leg_right_knee_pitch_joint",
  "leg_right_ankle_pitch_joint",
  "leg_right_ankle_roll_joint",
)

##
# Actuators.
##

BHL_ACTUATOR_ARM = BuiltinPositionActuatorCfg(
  target_names_expr=("arm_.*_joint",),
  stiffness=10.0,
  damping=2.0,
  effort_limit=4.0,
  armature=0.002,
)
BHL_ACTUATOR_LEG = BuiltinPositionActuatorCfg(
  target_names_expr=(
    "leg_.*_hip_.*_joint",
    "leg_.*_knee_pitch_joint",
  ),
  stiffness=20.0,
  damping=2.0,
  effort_limit=6.0,
  armature=0.007,
)
BHL_ACTUATOR_ANKLE = BuiltinPositionActuatorCfg(
  target_names_expr=("leg_.*_ankle_.*_joint",),
  stiffness=20.0,
  damping=2.0,
  effort_limit=6.0,
  armature=0.002,
)

BHL_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(BHL_ACTUATOR_ARM, BHL_ACTUATOR_LEG, BHL_ACTUATOR_ANKLE),
  soft_joint_pos_limit_factor=0.9,
)

##
# Initial state. The base frame origin sits near the ground when standing.
##

HOME_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos={
    ".*_hip_pitch_joint": -0.2,
    ".*_knee_pitch_joint": 0.4,
    ".*_ankle_pitch_joint": -0.3,
  },
  joint_vel={".*": 0.0},
)

##
# Collisions.
##

FOOT_GEOMS = r"^(left|right)_foot_collision$"

FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision": 1},
  priority={FOOT_GEOMS: 1, ".*": 0},
  friction={FOOT_GEOMS: (0.6,)},
)


def get_bhl_robot_cfg() -> EntityCfg:
  """Fresh BHL entity config (new instance each call)."""
  return EntityCfg(
    init_state=HOME_KEYFRAME,
    collisions=(FULL_COLLISION,),
    spec_fn=get_spec,
    articulation=BHL_ARTICULATION,
  )


BHL_ACTION_SCALE: dict[str, float] = {}
for _a in BHL_ARTICULATION.actuators:
  assert isinstance(_a, BuiltinPositionActuatorCfg)
  assert _a.effort_limit is not None
  for _n in _a.target_names_expr:
    BHL_ACTION_SCALE[_n] = 0.25 * _a.effort_limit / _a.stiffness
