"""Render an arm trajectory JSON from the front and the side, and report
self-collisions, to check it before sending it to the robot.

Default model: BHL + DexHand V1 (forearm, wrist, fingers; fixed base;
~/berkeley_humanoid_lite_dexhand/scene_fixed_slim.xml), which matches the real
upper body. Hand joints stay at zero (the hands are not driven yet). Contacts that
already exist in the zero pose (DexHand-internal overlaps) are ignored.
--model bhl uses the plain 22-DOF BHL model without the forearm.

  MUJOCO_GL=egl python3 scripts/preview_arm_trajectory.py data/take2_arms_16_46_a03.json
"""

import argparse
import json
from pathlib import Path

import mediapy
import mujoco
import numpy as np

MODELS = {
  "dexhand": Path.home() / "berkeley_humanoid_lite_dexhand/scene_fixed_slim.xml",
  "bhl": Path(__file__).resolve().parents[1] / "src/bhl_mjlab/robots/bhl/bhl.xml",
}


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("trajectory", type=Path)
  ap.add_argument("--out", type=Path)
  ap.add_argument("--fps", type=float, default=25.0)
  ap.add_argument("--model", choices=tuple(MODELS), default="dexhand")
  args = ap.parse_args()

  traj = json.loads(args.trajectory.read_text())
  names, T, P = traj["joint_names"], np.array(traj["times"]), np.array(traj["positions"])
  model = mujoco.MjModel.from_xml_path(str(MODELS[args.model]))
  data = mujoco.MjData(model)
  adr = [model.joint(n).qposadr[0] for n in names]
  if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
    data.qpos[3] = 1.0

  def contact_pairs() -> set[tuple[str, str]]:
    return {
      tuple(sorted((model.body(model.geom_bodyid[c.geom1]).name,
                    model.body(model.geom_bodyid[c.geom2]).name)))
      for c in data.contact[: data.ncon] if c.dist < 0
    }

  mujoco.mj_forward(model, data)
  baseline = contact_pairs()
  model.vis.headlight.ambient[:] = 0.5
  model.vis.headlight.diffuse[:] = 0.6
  r = mujoco.Renderer(model, 480, 400)
  cams = []
  for az in (180.0, 90.0):  # front (robot faces +x), side
    c = mujoco.MjvCamera()
    c.lookat[:] = (0, 0, 0.62)
    c.distance, c.elevation, c.azimuth = 2.0, -8.0, az
    cams.append(c)
  # Start at the zero pose (where the commander ramps from after enable).
  t_out = np.arange(0.0, T[-1], 1.0 / args.fps)
  frames = []
  hits: dict[tuple[str, str], list[float]] = {}
  for t in t_out:
    for j, a in enumerate(adr):
      data.qpos[a] = np.interp(t, np.r_[0.0, T], np.r_[0.0, P[:, j]])
    mujoco.mj_forward(model, data)
    for pair in contact_pairs() - baseline:
      hits.setdefault(pair, []).append(t)
    views = []
    for c in cams:
      r.update_scene(data, c)
      views.append(r.render())
    frames.append(np.concatenate(views, axis=1))
  out = args.out or args.trajectory.with_name(f"{args.trajectory.stem}_{args.model}.mp4")
  mediapy.write_video(str(out), frames, fps=args.fps)
  print(f"wrote {out} ({len(frames)} frames)")
  if not hits:
    print("self-collision: none")
  for (a, b), ts in hits.items():
    print(f"self-collision {a} <-> {b}: {len(ts)} frames, t = {ts[0]:.1f}..{ts[-1]:.1f} s")


if __name__ == "__main__":
  main()
