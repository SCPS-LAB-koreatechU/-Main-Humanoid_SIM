"""Check that deploy/tracking_policy.py builds the same actor observation as mjlab.

Steps the mjlab play env (1 env) with random actions, feeds the robot state the
real robot would measure (joint pos with encoder bias, joint vel, IMU orientation,
IMU gyro) into TrackingPolicy.observation, and compares with env obs["actor"].

  cd ~/mjlab && uv run python ~/humanoid_sim/motion_tracking/tests/check_obs_parity.py \
      --onnx <policy.onnx> --motion-file <motion.npz>
"""

import sys
from pathlib import Path

import numpy as np
import torch
import tyro

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))

import bhl_mjlab  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from mjlab.tasks.tracking.mdp import MotionCommand  # noqa: E402
from tracking_policy import TrackingPolicy  # noqa: E402


def main(onnx: Path, motion_file: Path, task: str = "Mjlab-Tracking-Flat-BHL") -> None:
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = 1
  cfg.commands["motion"].motion_file = str(motion_file)  # type: ignore[attr-defined]
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  obs, _ = env.reset()
  pol = TrackingPolicy(str(onnx))
  robot = env.scene["robot"]
  cmd = env.command_manager.get_term("motion")
  assert isinstance(cmd, MotionCommand)
  assert list(robot.joint_names) == pol.joint_names
  imu_site = robot.site_names.index("imu") if "imu" in robot.site_names else None

  worst = 0.0
  for step in range(200):
    d = robot.data
    q = d.joint_pos_biased[0].cpu().numpy().astype(np.float64)
    dq = d.joint_vel[0].cpu().numpy().astype(np.float64)
    quat = d.body_link_quat_w[0, robot.body_names.index("base")].cpu().numpy()
    if imu_site is not None:
      quat_site = d.site_quat_w[0, imu_site].cpu().numpy()
      assert np.allclose(np.abs(quat_site @ quat), 1.0, atol=1e-5), "imu frame != base"
    gyro = env.scene.sensors["robot/imu_ang_vel"].data[0].cpu().numpy()

    pol.t = int(cmd.time_steps[0])
    pol.last_action = env.action_manager.action[0].cpu().numpy().astype(np.float64)
    mine = pol.observation(q, dq, quat.astype(np.float64), gyro.astype(np.float64))
    ref = obs["actor"][0].cpu().numpy()
    err = np.abs(mine - ref).max()
    worst = max(worst, err)
    if err > 1e-3:
      start = 0
      for name in pol.obs_names:
        n = {"command": 2 * pol.nj, "motion_anchor_ori_b": 6, "base_ang_vel": 3}.get(
          name, pol.nj
        )
        e = np.abs(mine[start : start + n] - ref[start : start + n]).max()
        print(f"step {step} {name}: max err {e:.2e}")
        start += n
      raise SystemExit("MISMATCH")
    action = torch.randn(1, pol.nj, device="cuda:0") * 0.5
    obs, *_ = env.step(action)
  print(f"OK: 200 steps, max |obs diff| = {worst:.2e}")


if __name__ == "__main__":
  tyro.cli(main)
