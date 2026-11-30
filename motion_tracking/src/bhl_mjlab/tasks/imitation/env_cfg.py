"""DeepMimic vs AMP vs BeyondMimic on BHL (mjlab), upper body or whole body.

Robots (``robot``):
  bhl          stock BHL arms (short forearm, no hand)            - first study
  v1arm        control-PC model: DexHand V1 forearm, wrist rigid  - 10 arm DOF
  v1arm_wrist  same, 3-axis wrists actuated                       - 16 arm DOF
  v1arm_wrist_strong  same, leg torque x2 (sim-only deep-squat study)
  pandora_arm  PANDORA S1 legs + waist with the BHL v1arm upper body (torso + arms, 20 kg)
  pandora      PANDORA S1, 112 kg legs + 3-axis waist + 20 kg payload box (no
               arms), closed-loop knee / ankle linkages; whole body only. The
               "hand" end effector is the payload box (upper-body top).
``full=False`` welds the torso upright (legs removed); ``full=True`` is the
floating-base whole body with legs.

Shared by all three methods (only the method-specific parts differ):
  physics    MuJoCo Warp, 5 ms x 4 = 50 Hz policy, real gains (arm kp 10 / 4 Nm,
             legs kp 20 / 6 Nm, wrist servos kp 4 / 1.5 Nm assumed)
  action     q_target = q_default + 0.25 * effort / kp * a  (mjlab tracking rule)
  init       reference-state init (RSI) from the shared MotionCommand
  episode    10 s; upper: hand > 0.25 m off; whole body: mjlab tracking
             terminations (anchor height / orientation, end-effector height)
  proprio    joint pos (biased encoder), joint vel, last action (+ IMU ang vel
             and gravity for the whole body)
  PPO        identical rsl_rl settings (rl_cfg.py)

Method-specific, following each paper:
  DeepMimic   policy sees the phase clock only (no reference input);
              reward 0.65 pose + 0.10 joint vel + 0.15 end effectors
              (+ 0.10 root for the whole body; 0.75 pose when upper body);
              uniform RSI; no regularisers.
  AMP         policy sees a sparse goal (reference hands, + root target for the
              whole body); reward 0.5 style (discriminator on state
              transitions) + 0.5 task; uniform RSI.
  BeyondMimic policy sees the reference joint command; asymmetric critic with
              body poses; mjlab tracking rewards + action rate, joint limit and
              self-collision penalties; adaptive sampling.
"""

from dataclasses import fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import observations as eobs
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking import mdp as tmdp
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.tasks.tracking.tracking_env_cfg import make_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from bhl_mjlab.robots.bhl import BHL_ACTION_SCALE, get_bhl_robot_cfg
from bhl_mjlab.robots.bhl_v1arm import action_scale, get_v1arm_robot_cfg
from bhl_mjlab.robots import pandora_s1 as pandora
from bhl_mjlab.robots import pandora_v1arm

from . import mdp
from .robot import ARM_ACTION_SCALE, get_upper_robot_cfg

METHODS = ("deepmimic", "amp", "beyondmimic")
ROBOTS = ("bhl", "v1arm", "v1arm_wrist", "v1arm_wrist_strong", "pandora", "pandora_arm")
STRONG_LEGS = 2.0  # sim-only leg torque scale for the deep-squat study (knee p90 8.9 Nm)
ANCHOR = "base"
FEET = ("leg_left_ankle_roll", "leg_right_ankle_roll")
LEG_BODIES = ("leg_left_hip_pitch", "leg_left_knee_pitch", "leg_left_ankle_roll",
              "leg_right_hip_pitch", "leg_right_knee_pitch", "leg_right_ankle_roll")
K_HAND = 40.0  # DeepMimic end-effector kernel


def anchor_of(robot: str) -> str:
  return pandora.ANCHOR if robot.startswith("pandora") else ANCHOR


def feet_of(robot: str) -> tuple[str, ...]:
  return pandora.FEET if robot.startswith("pandora") else FEET


def hands_of(robot: str) -> tuple[str, ...]:
  if robot == "pandora":
    return (pandora.TORSO,)
  if robot == "pandora_arm":
    return pandora_v1arm.HANDS
  if robot == "bhl":
    return ("arm_left_hand_link", "arm_right_hand_link")
  return ("arm_left_index_bulk", "arm_right_index_bulk")


def bodies_of(robot: str, full: bool) -> tuple[str, ...]:
  if robot == "pandora":
    return pandora.BODIES
  if robot == "pandora_arm":
    return pandora_v1arm.BODIES
  hl, hr = hands_of(robot)
  arms = ("arm_left_shoulder_roll", "arm_left_elbow_pitch", hl,
          "arm_right_shoulder_roll", "arm_right_elbow_pitch", hr)
  if robot != "bhl":
    arms = arms[:2] + ("arm_left_forearm",) + arms[2:5] + ("arm_right_forearm", hr)
  return (ANCHOR,) + (LEG_BODIES if full else ()) + arms


def _robot_cfg(robot: str, full: bool, mass: float):
  if robot == "pandora":
    assert full
    return pandora.get_pandora_robot_cfg(mass), pandora.action_scale()
  if robot == "pandora_arm":
    assert full
    return (pandora_v1arm.get_robot_cfg(hand_extra_mass=mass),
            pandora_v1arm.action_scale())
  if robot == "bhl":
    if full:
      assert not mass
      return get_bhl_robot_cfg(), BHL_ACTION_SCALE
    return get_upper_robot_cfg(mass), ARM_ACTION_SCALE
  wrist = robot.startswith("v1arm_wrist")
  k = STRONG_LEGS if robot.endswith("_strong") else 1.0
  return (get_v1arm_robot_cfg(full, wrist, mass, k), action_scale(full, wrist, k))


def _proprio(noise: bool, full: bool) -> dict[str, ObservationTermCfg]:
  n = (lambda a: Unoise(n_min=-a, n_max=a)) if noise else (lambda a: None)
  imu = {}
  if full:
    imu = {
      "base_ang_vel": ObservationTermCfg(
        func=tmdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
        noise=n(0.2)),
      "gravity": ObservationTermCfg(func=eobs.projected_gravity, noise=n(0.05)),
    }
  return imu | {
    "joint_pos": ObservationTermCfg(
      func=tmdp.joint_pos_rel, params={"biased": noise}, noise=n(0.01)
    ),
    "joint_vel": ObservationTermCfg(func=tmdp.joint_vel_rel, noise=n(0.5)),
    "actions": ObservationTermCfg(func=tmdp.last_action),
  }


def _group(terms, noise):
  return ObservationGroupCfg(
    terms=terms, concatenate_terms=True, enable_corruption=noise
  )


def imitation_env_cfg(
  method: str,
  play: bool = False,
  hand_extra_mass: float = 0.0,
  robot: str = "bhl",
  full: bool = False,
) -> ManagerBasedRlEnvCfg:
  assert method in METHODS, method
  assert robot in ROBOTS, robot
  hands = hands_of(robot)
  anchor = anchor_of(robot)
  feet = feet_of(robot)
  ee = hands + (feet if full else ())
  cfg = make_tracking_env_cfg()
  ent, scale = _robot_cfg(robot, full, hand_extra_mass)
  cfg.scene.entities = {"robot": ent}
  cfg.sim.mujoco.ls_iterations = 50  # arms sit on joint limits; avoid cap floods
  if robot.startswith("v1arm") or robot == "pandora_arm":
    cfg.sim.nconmax = 80  # long DexHand forearms add self-contacts
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision",
      primary=ContactMatch(mode="subtree", pattern=anchor, entity="robot"),
      secondary=ContactMatch(mode="subtree", pattern=anchor, entity="robot"),
      fields=("found", "force"),
      reduce="none",
      num_slots=1,
      history_length=4,
    ),
  )
  act = cfg.actions["joint_pos"]
  assert isinstance(act, JointPositionActionCfg)
  act.scale = scale

  base_motion = cfg.commands["motion"]
  assert isinstance(base_motion, MotionCommandCfg)
  if full:
    motion = base_motion
  else:
    motion = mdp.FixedBaseMotionCommandCfg(
      **{f.name: getattr(base_motion, f.name) for f in fields(base_motion)}
    )
    cfg.commands["motion"] = motion
  motion.anchor_body_name = anchor
  motion.body_names = bodies_of(robot, full)
  motion.sampling_mode = "adaptive" if method == "beyondmimic" else "uniform"

  if full:
    # mjlab tracking defaults: pushes, base CoM / foot friction randomisation,
    # anchor height / orientation and end-effector terminations, RSI pose noise.
    cfg.events["foot_friction"].params["asset_cfg"].geom_names = (
      pandora.FOOT_GEOMS if robot.startswith("pandora") else r"^(left|right)_foot_collision$")
    cfg.events["base_com"].params["asset_cfg"].body_names = (anchor,)
    cfg.terminations["ee_body_pos"].params["body_names"] = ee
  else:
    # Each env is its own world; a welded robot cannot be moved to a per-env
    # origin, so all origins stay at zero (the reference is not offset).
    cfg.scene.env_spacing = 0.0
    motion.pose_range = {}
    motion.velocity_range = {}
    motion.joint_position_range = (-0.05, 0.05)
    cfg.events = {"encoder_bias": cfg.events["encoder_bias"]}
    cfg.terminations = {
      "time_out": TerminationTermCfg(func=tmdp.time_out, time_out=True),
      "hand_pos": TerminationTermCfg(
        func=tmdp.bad_motion_body_pos,
        params={"command_name": "motion", "threshold": 0.25, "body_names": hands},
      ),
    }
  cfg.viewer.body_name = anchor

  noise = not play
  c = {"command_name": "motion"}
  root_pos = RewardTermCfg(func=tmdp.motion_global_anchor_position_error_exp,
                           weight=0.05, params=c | {"std": 0.3})
  root_ori = RewardTermCfg(func=tmdp.motion_global_anchor_orientation_error_exp,
                           weight=0.05, params=c | {"std": 0.4})
  if method == "deepmimic":
    obs = {"phase": ObservationTermCfg(func=mdp.motion_phase, params=c)}
    cfg.observations = {
      "actor": _group(obs | _proprio(noise, full), noise),
      "critic": _group(obs | _proprio(False, full), False),
    }
    cfg.rewards = {
      "pose": RewardTermCfg(func=mdp.dm_joint_pos_exp,
                            weight=0.65 if full else 0.75, params=c | {"k": 2.0}),
      "vel": RewardTermCfg(func=mdp.dm_joint_vel_exp, weight=0.10,
                           params=c | {"k": 0.1}),
      "end_effector": RewardTermCfg(
        func=mdp.dm_body_pos_exp, weight=0.15,
        params=c | {"body_names": ee, "k": K_HAND / len(ee) * 2},
      ),
    }
    if full:
      cfg.rewards |= {"root_pos": root_pos, "root_ori": root_ori}
  elif method == "amp":
    goal = {"hand_goal": ObservationTermCfg(
      func=mdp.ref_body_pos_b, params=c | {"body_names": hands})}
    if full:
      goal |= {
        "root_goal_pos": ObservationTermCfg(func=tmdp.motion_anchor_pos_b, params=c),
        "root_goal_ori": ObservationTermCfg(func=tmdp.motion_anchor_ori_b, params=c),
      }
    cfg.observations = {
      "actor": _group(goal | _proprio(noise, full), noise),
      "critic": _group(goal | _proprio(False, full), False),
    }
    style = {"hand_body_names": hands, "floating": full}
    if full:
      style["foot_body_names"] = feet
    cfg.rewards = {
      "style": RewardTermCfg(func=mdp.amp_style_reward, weight=0.5,
                             params=c | style),
      "task_hand": RewardTermCfg(
        func=mdp.dm_body_pos_exp, weight=0.4 if full else 0.5,
        params=c | {"body_names": hands, "k": K_HAND},
      ),
    }
    if full:
      cfg.rewards |= {"root_pos": root_pos, "root_ori": root_ori}
  else:  # beyondmimic: mjlab tracking terms
    cmd = {"command": ObservationTermCfg(func=tmdp.generated_commands, params=c)}
    priv = {
      "body_pos": ObservationTermCfg(func=tmdp.robot_body_pos_b, params=c),
      "body_ori": ObservationTermCfg(func=tmdp.robot_body_ori_b, params=c),
    }
    if full:  # real BHL has no global position estimate: anchor ori only
      cmd["motion_anchor_ori_b"] = ObservationTermCfg(
        func=tmdp.motion_anchor_ori_b, params=c)
      priv["motion_anchor_pos_b"] = ObservationTermCfg(
        func=tmdp.motion_anchor_pos_b, params=c)
      priv["base_lin_vel"] = ObservationTermCfg(
        func=tmdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"})
    cfg.observations = {
      "actor": _group(cmd | _proprio(noise, full), noise),
      "critic": _group(cmd | priv | _proprio(False, full), False),
    }
    if not full:  # anchor terms are constant on a welded torso
      for k in ("motion_global_root_pos", "motion_global_root_ori"):
        cfg.rewards.pop(k)
    cfg.rewards["joint_limit"].params["asset_cfg"] = SceneEntityCfg(
      "robot", joint_names=(".*",)
    )
    if robot.startswith("pandora") and full:
      # PANDORA references sit on the real joint limits (ankle pitch +-25 deg, waist) for
      # most frames; with the 0.9 soft-limit factor and the G1-tuned self-collision weight
      # (-10) the penalties exceeded the tracking reward even when following the reference
      # exactly, and the policy learned to end episodes within ~5 steps (2026-12-01).
      cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor = 1.0
      cfg.rewards["self_collisions"].weight = -1.0

  if play:
    cfg.episode_length_s = int(1e9)
    motion.sampling_mode = "start"
    motion.joint_position_range = (0.0, 0.0)
    motion.pose_range = {}
    motion.velocity_range = {}
    cfg.events.pop("push_robot", None)
    for k in ("hand_pos", "anchor_pos", "anchor_ori", "ee_body_pos"):
      cfg.terminations.pop(k, None)
  return cfg
