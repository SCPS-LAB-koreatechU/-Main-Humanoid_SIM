"""BHL version of mjlab's csv_to_npz: replay a motion CSV through MuJoCo Warp and
save the per-body reference (positions, orientations, velocities) to a local NPZ.

mjlab's own converter is hard-wired to the G1 and uploads to WandB; this one uses
the BHL scene and writes the file locally (no WandB needed). The body order in the
NPZ follows MuJoCo, so always build NPZs with this script, never with Isaac Lab.

  cd ~/mjlab && MUJOCO_GL=egl uv run python \
      ~/humanoid_sim/motion_tracking/scripts/csv_to_npz.py \
      --input-file ~/humanoid_sim/motion_tracking/data/take2_tri.csv \
      --output-file ~/humanoid_sim/motion_tracking/data/take2_tri.npz --render
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro

from bhl_mjlab.robots.bhl import BHL_JOINT_NAMES
from bhl_mjlab.tasks.tracking.bhl_env_cfg import bhl_flat_tracking_env_cfg
from mjlab.entity import Entity
from mjlab.scene import Scene
from mjlab.scripts.csv_to_npz import MotionLoader
from mjlab.sim.sim import Simulation, SimulationCfg
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from mjlab.viewer.viewer_config import ViewerConfig


def main(
  input_file: Path,
  output_file: Path,
  input_fps: float = 30.0,
  output_fps: float = 50.0,
  device: str = "cuda:0",
  render: bool = False,
) -> None:
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"

  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps
  scene = Scene(bhl_flat_tracking_env_cfg().scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)

  renderer = None
  frames = []
  if render:
    renderer = OffscreenRenderer(
      model=sim.mj_model,
      cfg=ViewerConfig(
        height=480,
        width=640,
        origin_type=ViewerConfig.OriginType.ASSET_ROOT,
        entity_name="robot",
        distance=1.8,
        elevation=-5.0,
        azimuth=20,
      ),
      scene=scene,
    )
    renderer.initialize()

  motion = MotionLoader(
    motion_file=str(input_file),
    input_fps=input_fps,  # type: ignore[arg-type]
    output_fps=output_fps,  # type: ignore[arg-type]
    device=sim.device,
  )
  robot: Entity = scene["robot"]
  joint_ids = robot.find_joints(list(BHL_JOINT_NAMES), preserve_order=True)[0]

  log: dict[str, Any] = {k: [] for k in (
    "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
    "body_lin_vel_w", "body_ang_vel_w",
  )}
  scene.reset()
  for _ in range(motion.output_frames):
    (base_pos, base_rot, base_lin_vel, base_ang_vel, dof_pos, dof_vel), _ = (
      motion.get_next_state()
    )
    root = robot.data.default_root_state.clone()
    root[:, 0:3] = base_pos
    root[:, :2] += scene.env_origins[:, :2]
    root[:, 3:7] = base_rot
    root[:, 7:10] = base_lin_vel
    root[:, 10:] = base_ang_vel
    robot.write_root_state_to_sim(root)

    jp = robot.data.default_joint_pos.clone()
    jv = robot.data.default_joint_vel.clone()
    jp[:, joint_ids] = dof_pos
    jv[:, joint_ids] = dof_vel
    robot.write_joint_state_to_sim(jp, jv)

    sim.forward()
    scene.update(sim.mj_model.opt.timestep)
    if renderer is not None:
      renderer.update(sim.data)
      frames.append(renderer.render())

    d = robot.data
    log["joint_pos"].append(d.joint_pos[0].cpu().numpy().copy())
    log["joint_vel"].append(d.joint_vel[0].cpu().numpy().copy())
    log["body_pos_w"].append(d.body_link_pos_w[0].cpu().numpy().copy())
    log["body_quat_w"].append(d.body_link_quat_w[0].cpu().numpy().copy())
    log["body_lin_vel_w"].append(d.body_link_lin_vel_w[0].cpu().numpy().copy())
    log["body_ang_vel_w"].append(d.body_link_ang_vel_w[0].cpu().numpy().copy())

  out = {k: np.stack(v) for k, v in log.items()}
  out["fps"] = np.array([output_fps])
  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output_file, **out)
  print(f"wrote {output_file}: {motion.output_frames} frames, "
        f"bodies {out['body_pos_w'].shape[1]}, joints {out['joint_pos'].shape[1]}")

  if renderer is not None:
    import mediapy as media

    video = output_file.with_suffix(".mp4")
    media.write_video(str(video), frames, fps=output_fps)
    print(f"wrote {video}")


if __name__ == "__main__":
  tyro.cli(main)
