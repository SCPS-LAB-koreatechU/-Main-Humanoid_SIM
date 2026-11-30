"""Imitation-method comparison tasks.

  Mjlab-Imitation-{Upper,Full}-{BHL,V1arm,V1armWrist}-{DeepMimic,AMP,BeyondMimic}

Upper = torso welded upright, arms only; Full = floating base whole body.
BHL = stock arms (first study), V1arm = control-PC model with the DexHand V1
forearm (wrist rigid), V1armWrist = same with the 3-axis wrists actuated. Pandora = PANDORA S1
(legs + waist, closed-loop linkages), whole body only.
Within a group, the three methods share the robot, physics, action space,
terminations and PPO settings; see env_cfg.py for what differs.
"""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from ..tracking.rl_cfg import bhl_tracking_ppo_runner_cfg
from .env_cfg import imitation_env_cfg

METHOD_NAMES = {"deepmimic": "DeepMimic", "amp": "AMP", "beyondmimic": "BeyondMimic"}
ROBOT_NAMES = {"bhl": "BHL", "v1arm": "V1arm", "v1arm_wrist": "V1armWrist",
               "v1arm_wrist_strong": "V1armWristStrong", "pandora": "Pandora", "pandora_arm": "PandoraArm"}


def task_id(method: str, robot: str = "bhl", full: bool = False) -> str:
  body = "Full" if full else "Upper"
  return f"Mjlab-Imitation-{body}-{ROBOT_NAMES[robot]}-{METHOD_NAMES[method]}"


def experiment_name(method: str, robot: str = "bhl", full: bool = False) -> str:
  if robot == "bhl" and not full:
    return f"bhl_upper_{method}"  # first study (keep its log folder)
  return f"{'full' if full else 'upper'}_{robot}_{method}"


for _full in (False, True):
  for _r in ROBOT_NAMES:
    if (_r.endswith("_strong") or _r.startswith("pandora")) and not _full:
      continue
    for _m in METHOD_NAMES:
      _rl = bhl_tracking_ppo_runner_cfg()
      _rl.experiment_name = experiment_name(_m, _r, _full)
      _rl.save_interval = 250
      register_mjlab_task(
        task_id=task_id(_m, _r, _full),
        env_cfg=imitation_env_cfg(_m, robot=_r, full=_full),
        play_env_cfg=imitation_env_cfg(_m, play=True, robot=_r, full=_full),
        rl_cfg=_rl,
        runner_cls=MotionTrackingOnPolicyRunner,
      )
