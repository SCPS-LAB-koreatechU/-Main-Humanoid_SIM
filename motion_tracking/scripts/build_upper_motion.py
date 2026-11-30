"""Volumetric retarget result -> motion NPZ for the fixed-base upper-body tasks.

Takes the 10 arm joints of a retarget npz (qpos (T,77), BHL+DexHand floating
layout, 30 fps), resamples to the policy rate (50 Hz), clamps to the arm soft
limits and replays them through the fixed-base mjlab scene to get the per-body
reference (body order = mjlab entity order, as MotionCommand expects).

  cd ~/mjlab && uv run python ~/humanoid_sim/motion_tracking/scripts/build_upper_motion.py \
      ~/volumetric_retarget/out/take2_robot.npz \
      ~/humanoid_sim/motion_tracking/data/upper_take2.npz
"""

from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro

from bhl_mjlab.tasks.imitation.env_cfg import imitation_env_cfg
from bhl_mjlab.tasks.imitation.robot import ARM_JOINT_NAMES
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg

DEXHAND_FLOAT_SCENE = Path("~/berkeley_humanoid_lite_dexhand/scene_slim.xml")


def main(
  input_file: Path,
  output_file: Path,
  start: float = 0.0,
  end: float | None = None,
  output_fps: float = 50.0,
  lowpass_hz: float = 0.0,
  device: str = "cuda:0",
) -> None:
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  src = np.load(input_file.expanduser())
  q77, fps = src["qpos"], float(src["fps"])
  mf = mujoco.MjModel.from_xml_path(str(DEXHAND_FLOAT_SCENE.expanduser()))
  cols = [mf.jnt_qposadr[mf.joint(n).id] for n in ARM_JOINT_NAMES]
  q = q77[:, cols].astype(np.float64)
  t_src = np.arange(len(q)) / fps
  t_end = t_src[-1] if end is None else min(end, t_src[-1])
  t_out = np.arange(start, t_end, 1.0 / output_fps)
  q = np.stack([np.interp(t_out, t_src, q[:, j]) for j in range(q.shape[1])], 1)
  if lowpass_hz > 0:
    from scipy.signal import butter, filtfilt

    b, a = butter(2, lowpass_hz / (output_fps / 2))
    q = filtfilt(b, a, q, axis=0)

  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps
  scene = Scene(imitation_env_cfg("beyondmimic").scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  robot = scene["robot"]
  jids = robot.find_joints(list(ARM_JOINT_NAMES), preserve_order=True)[0]
  # Hard (physical) limits: the retarget IK already saturates many arm joints at
  # their range ends, so clipping to the 0.9 soft limits would distort the clip.
  lim = np.array([sim.mj_model.joint(f"robot/{n}").range for n in ARM_JOINT_NAMES])
  at_lim = np.mean((q <= lim[:, 0] + 1e-3) | (q >= lim[:, 1] - 1e-3), 0)
  q = np.clip(q, lim[:, 0], lim[:, 1])
  qd = np.gradient(q, 1.0 / output_fps, axis=0)

  keys = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
          "body_lin_vel_w", "body_ang_vel_w")
  log: dict[str, list] = {k: [] for k in keys}
  scene.reset()
  for i in range(len(q)):
    jp = robot.data.default_joint_pos.clone()
    jv = robot.data.default_joint_vel.clone()
    jp[:, jids] = torch.tensor(q[i], dtype=jp.dtype, device=device)
    jv[:, jids] = torch.tensor(qd[i], dtype=jv.dtype, device=device)
    robot.write_joint_state_to_sim(jp, jv)
    sim.forward()
    scene.update(sim.mj_model.opt.timestep)
    d = robot.data
    for k, v in zip(keys, (d.joint_pos, d.joint_vel, d.body_link_pos_w,
                           d.body_link_quat_w, d.body_link_lin_vel_w,
                           d.body_link_ang_vel_w)):
      log[k].append(v[0].cpu().numpy().copy())
  out = {k: np.stack(v).astype(np.float32) for k, v in log.items()}
  out["fps"] = np.array([output_fps])
  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output_file, **out)
  print(f"wrote {output_file}: {len(q)} frames ({len(q) / output_fps:.1f} s), "
        f"bodies {out['body_pos_w'].shape[1]}, joints {out['joint_pos'].shape[1]}")
  print("joint order:", robot.joint_names)
  print("reference at a joint range end [% frames]:",
        {n.replace("_joint", ""): round(100 * float(c), 1)
         for n, c in zip(ARM_JOINT_NAMES, at_lim) if c > 0.01})
  print("peak |qd| [rad/s]:", np.round(np.abs(qd).max(0), 1))


if __name__ == "__main__":
  tyro.cli(main)
