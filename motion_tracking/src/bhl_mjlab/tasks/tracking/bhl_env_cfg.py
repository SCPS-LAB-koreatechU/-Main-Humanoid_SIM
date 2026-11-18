"""BHL flat-terrain BeyondMimic tracking environment."""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg

from bhl_mjlab.robots.bhl import BHL_ACTION_SCALE, get_bhl_robot_cfg

ANCHOR_BODY = "base"
TRACKED_BODIES = (
  "base",
  "leg_left_hip_pitch",
  "leg_left_knee_pitch",
  "leg_left_ankle_roll",
  "leg_right_hip_pitch",
  "leg_right_knee_pitch",
  "leg_right_ankle_roll",
  "arm_left_shoulder_roll",
  "arm_left_elbow_pitch",
  "arm_left_hand_link",
  "arm_right_shoulder_roll",
  "arm_right_elbow_pitch",
  "arm_right_hand_link",
)
END_EFFECTORS = (
  "leg_left_ankle_roll",
  "leg_right_ankle_roll",
  "arm_left_hand_link",
  "arm_right_hand_link",
)


def bhl_flat_tracking_env_cfg(
  has_state_estimation: bool = True,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  cfg = make_tracking_env_cfg()

  cfg.scene.entities = {"robot": get_bhl_robot_cfg()}
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = BHL_ACTION_SCALE

  motion_cmd = cfg.commands["motion"]
  assert isinstance(motion_cmd, MotionCommandCfg)
  motion_cmd.anchor_body_name = ANCHOR_BODY
  motion_cmd.body_names = TRACKED_BODIES

  cfg.events["foot_friction"].params[
    "asset_cfg"
  ].geom_names = r"^(left|right)_foot_collision$"
  cfg.events["base_com"].params["asset_cfg"].body_names = (ANCHOR_BODY,)
  cfg.terminations["ee_body_pos"].params["body_names"] = END_EFFECTORS
  cfg.viewer.body_name = ANCHOR_BODY

  if not has_state_estimation:
    cfg.observations["actor"] = ObservationGroupCfg(
      terms={
        k: v
        for k, v in cfg.observations["actor"].terms.items()
        if k not in ("motion_anchor_pos_b", "base_lin_vel")
      },
      concatenate_terms=True,
      enable_corruption=True,
    )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    motion_cmd.pose_range = {}
    motion_cmd.velocity_range = {}
    motion_cmd.sampling_mode = "start"

  return cfg
