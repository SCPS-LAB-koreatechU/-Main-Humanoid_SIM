from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner

from .bhl_env_cfg import bhl_flat_tracking_env_cfg
from .rl_cfg import bhl_tracking_ppo_runner_cfg

# Real BHL has no global position estimate, so the deployable task drops
# motion_anchor_pos_b and base_lin_vel from the actor observations.
register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-BHL",
  env_cfg=bhl_flat_tracking_env_cfg(has_state_estimation=False),
  play_env_cfg=bhl_flat_tracking_env_cfg(has_state_estimation=False, play=True),
  rl_cfg=bhl_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)

register_mjlab_task(
  task_id="Mjlab-Tracking-Flat-BHL-State-Estimation",
  env_cfg=bhl_flat_tracking_env_cfg(),
  play_env_cfg=bhl_flat_tracking_env_cfg(play=True),
  rl_cfg=bhl_tracking_ppo_runner_cfg(),
  runner_cls=MotionTrackingOnPolicyRunner,
)
