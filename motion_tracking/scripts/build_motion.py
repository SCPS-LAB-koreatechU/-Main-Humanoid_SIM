"""Volumetric retarget result -> motion NPZ for the imitation-comparison tasks.

Takes the arm (and optionally wrist) joints of a retarget npz (qpos (T,77),
BHL+DexHand floating layout, 30 fps), resamples to 50 Hz, optional low-pass,
clamps to the hard joint limits and replays them through the task's scene to
log the per-body reference (body order = mjlab entity order).

  --robot bhl|v1arm|v1arm_wrist   model (see tasks/imitation/env_cfg.py)
  --legs none                     upper body, torso welded at 0.9 m
  --robot pandora --legs retarget PANDORA S1 from a retarget_pandora.py result
  --legs retarget                 whole body from a retarget_v1arm.py result (root +
                                  legs + arms + wrists as solved, e.g. with squat limits)
  --legs stand                    whole body: floating base upright, legs at the
                                  home crouch, feet flat on the floor; only the
                                  arms move (take2's own leg retarget is not
                                  physically feasible, see check_motion_feasibility)

  cd ~/mjlab && uv run python ~/humanoid_sim/motion_tracking/scripts/build_motion.py \
      --input-file ~/volumetric_retarget/out/take2_robot.npz \
      --output-file ~/humanoid_sim/motion_tracking/data/full_v1arm_take2.npz \
      --robot v1arm --legs stand --lowpass-hz 3
"""

from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
import torch
import tyro

from bhl_mjlab.robots.bhl_v1arm import ARM_JOINTS, WRIST_JOINTS
from bhl_mjlab.tasks.imitation.env_cfg import imitation_env_cfg
from mjlab.scene import Scene
from mjlab.sim.sim import Simulation, SimulationCfg

DEXHAND_FLOAT_SCENE = Path("~/berkeley_humanoid_lite_dexhand/scene_slim.xml")


def _src_name(n: str) -> str:
  """v1arm wrist joint -> the DexHand V1 wrist joint of the merged retarget model."""
  if "_wrist_" in n:
    side = "lh" if "_left_" in n else "rh"
    return f"{side}_{n.split('_wrist_')[1].replace('_joint', '')}".replace(
      f"{side}_", f"{side}_wrist_", 1)
  return n


def main(
  input_file: Path,
  output_file: Path,
  robot: Literal["bhl", "v1arm", "v1arm_wrist", "pandora", "pandora_arm"] = "v1arm",
  legs: Literal["none", "stand", "retarget"] = "none",
  start: float = 0.0,
  end: float | None = None,
  output_fps: float = 50.0,
  lowpass_hz: float = 3.0,
  device: str = "cuda:0",
) -> None:
  if device.startswith("cuda") and not torch.cuda.is_available():
    device = "cpu"
  full = legs != "none"
  names = list(ARM_JOINTS) + (list(WRIST_JOINTS) if robot == "v1arm_wrist" else [])
  src = np.load(input_file.expanduser())
  qs, fps = src["qpos"], float(src["fps"])
  root_src = None
  if "joint_names" in src.files:  # retarget_v1arm.py output: qpos = root(7) + joints
    jn = [str(x) for x in src["joint_names"]]
    if robot.startswith("pandora"):  # retarget_pandora.py: every joint (motors + loop joints)
      assert legs == "retarget"
      names = list(jn)
      root_src = qs[:, :7].astype(np.float64)
    elif legs == "retarget":
      names = [n for n in jn if n.startswith("leg_")] + names
      root_src = qs[:, :7].astype(np.float64)
    cols = [7 + jn.index(n) for n in names]
  else:  # retarget_bhl.py output, 77-wide BHL+DexHand layout
    assert legs != "retarget", "--legs retarget needs a retarget_v1arm.py result"
    mf = mujoco.MjModel.from_xml_path(str(DEXHAND_FLOAT_SCENE.expanduser()))
    cols = [mf.jnt_qposadr[mf.joint(_src_name(n)).id] for n in names]
  q = qs[:, cols].astype(np.float64)
  t_src = np.arange(len(q)) / fps
  t_end = t_src[-1] if end is None else min(end, t_src[-1])
  t_out = np.arange(start, t_end, 1.0 / output_fps)
  q = np.stack([np.interp(t_out, t_src, q[:, j]) for j in range(q.shape[1])], 1)
  rp = rq = None
  if root_src is not None:
    from scipy.spatial.transform import Rotation, Slerp

    rp = np.stack([np.interp(t_out, t_src, root_src[:, k]) for k in range(3)], 1)
    rot = Rotation.from_quat(root_src[:, [4, 5, 6, 3]])
    rq = Slerp(t_src, rot)(np.clip(t_out, t_src[0], t_src[-1]))
  if lowpass_hz > 0:
    from scipy.signal import butter, filtfilt

    b, a = butter(2, lowpass_hz / (output_fps / 2))
    q = filtfilt(b, a, q, axis=0)
    if rp is not None:
      rp = filtfilt(b, a, rp, axis=0)
      qq = rq.as_quat()
      for k in range(1, len(qq)):  # sign continuity before filtering
        if qq[k] @ qq[k - 1] < 0:
          qq[k] = -qq[k]
      qq = filtfilt(b, a, qq, axis=0)
      rq = Rotation.from_quat(qq / np.linalg.norm(qq, axis=1, keepdims=True))

  sim_cfg = SimulationCfg()
  sim_cfg.mujoco.timestep = 1.0 / output_fps
  env_cfg = imitation_env_cfg("beyondmimic", robot=robot, full=full)
  env_cfg.scene.num_envs = 1
  env_cfg.scene.env_spacing = 0.0
  scene = Scene(env_cfg.scene, device=device)
  model = scene.compile()
  sim = Simulation(num_envs=1, cfg=sim_cfg, model=model, device=device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  ent = scene["robot"]
  jids = ent.find_joints(names, preserve_order=True)[0]
  lim = np.array([sim.mj_model.joint(f"robot/{n}").range for n in names])
  at_lim = np.mean((q <= lim[:, 0] + 1e-3) | (q >= lim[:, 1] - 1e-3), 0)
  q = np.clip(q, lim[:, 0], lim[:, 1])
  qd = np.gradient(q, 1.0 / output_fps, axis=0)

  root = None
  if rp is not None:
    rpd = np.gradient(rp, 1.0 / output_fps, axis=0)
    rel = (rq[1:] * rq[:-1].inv()).as_rotvec() * output_fps  # world-frame ang vel
    rw = np.concatenate([rel, rel[-1:]], 0)
    roots = np.concatenate([rp, rq.as_quat()[:, [3, 0, 1, 2]], rpd, rw], 1)
  elif full:
    # Home crouch, upright base; lift so the lowest foot geom touches z = 0.
    jp = ent.data.default_joint_pos.clone()
    rs = ent.data.default_root_state.clone()
    rs[:, :3] = 0.0
    rs[:, 3:7] = torch.tensor([1.0, 0, 0, 0], device=device)
    rs[:, 7:] = 0.0
    ent.write_root_state_to_sim(rs)
    ent.write_joint_state_to_sim(jp, torch.zeros_like(jp))
    sim.forward()
    mj = sim.mj_model
    zs = []
    for g in range(mj.ngeom):
      if mj.geom(g).name.endswith("foot_collision"):
        zs.append(float(sim.data.geom_xpos[0, g, 2].cpu()) - float(mj.geom_size[g, 2]))
    rs[:, 2] = -min(zs) + 0.002
    root = rs

  keys = ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
          "body_lin_vel_w", "body_ang_vel_w")
  log: dict[str, list] = {k: [] for k in keys}
  scene.reset()
  for i in range(len(q)):
    jp = ent.data.default_joint_pos.clone()
    jv = torch.zeros_like(jp)
    jp[:, jids] = torch.tensor(q[i], dtype=jp.dtype, device=device)
    jv[:, jids] = torch.tensor(qd[i], dtype=jv.dtype, device=device)
    if rp is not None:
      ent.write_root_state_to_sim(torch.tensor(roots[i:i + 1], dtype=jp.dtype, device=device))
    elif root is not None:
      ent.write_root_state_to_sim(root)
    ent.write_joint_state_to_sim(jp, jv)
    sim.forward()
    scene.update(sim.mj_model.opt.timestep)
    d = ent.data
    for k, v in zip(keys, (d.joint_pos, d.joint_vel, d.body_link_pos_w,
                           d.body_link_quat_w, d.body_link_lin_vel_w,
                           d.body_link_ang_vel_w)):
      log[k].append(v[0].cpu().numpy().copy())
  out = {k: np.stack(v).astype(np.float32) for k, v in log.items()}
  out["fps"] = np.array([output_fps])
  output_file = output_file.expanduser()
  output_file.parent.mkdir(parents=True, exist_ok=True)
  np.savez(output_file, **out)
  print(f"wrote {output_file}: {len(q)} frames ({len(q) / output_fps:.1f} s), "
        f"bodies {out['body_pos_w'].shape[1]}, joints {out['joint_pos'].shape[1]}")
  if root is not None:
    print("base height", round(float(root[0, 2]), 3))
  print("reference at a joint range end [% frames]:",
        {n.replace("_joint", ""): round(100 * float(c), 1)
         for n, c in zip(names, at_lim) if c > 0.01})


if __name__ == "__main__":
  tyro.cli(main)
