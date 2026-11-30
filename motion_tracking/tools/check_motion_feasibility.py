"""Check whether a motion NPZ is physically trackable by BHL before training.

Run from ~/mjlab:  uv run python ~/humanoid_sim/motion_tracking/tools/check_motion_feasibility.py <motion.npz>

Static, per-frame checks on the reference (no simulation):
  - base pitch/roll (torso lean)
  - foot sole tilt from flat, and how often both soles touch the ground
  - joints pinned at their limits
  - knee torque needed just to hold the pose (gravity only, weight split over the
    feet on the ground) vs. the actuator limit
Prints a per-window table and a PASS/WARN summary. Exit code 1 if any check fails.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

BHL_XML = Path(__file__).resolve().parents[1] / "src/bhl_mjlab/robots/bhl/bhl.xml"
FEET = ("left_foot_collision", "right_foot_collision")
KNEES = ("leg_left_knee_pitch_joint", "leg_right_knee_pitch_joint")


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  ap.add_argument("motion", type=Path)
  ap.add_argument("--knee-limit", type=float, default=6.0, help="Nm (bhl_constants)")
  ap.add_argument("--max-lean", type=float, default=25.0, help="deg, base pitch/roll")
  ap.add_argument("--max-sole-tilt", type=float, default=15.0, help="deg")
  ap.add_argument("--contact-tol", type=float, default=0.01, help="m")
  ap.add_argument("--model", type=Path, default=None, help="MJCF (default bhl.xml)")
  ap.add_argument("--window", type=float, default=2.0, help="s per table row")
  a = ap.parse_args()

  m = mujoco.MjModel.from_xml_path(str(a.model or BHL_XML))
  d = mujoco.MjData(m)
  mot = np.load(a.motion)
  fps = float(mot["fps"][0])
  base_p, base_q = mot["body_pos_w"][:, 0], mot["body_quat_w"][:, 0]
  q = mot["joint_pos"]
  T = len(q)
  assert q.shape[1] == m.nq - 7, "joint count mismatch with the model"

  feet = [m.geom(n).id for n in FEET]
  knees = [m.joint(n).id for n in KNEES]
  weight = m.body_subtreemass[1] * 9.81

  def fk(i):
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = base_p[i], base_q[i], q[i]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)

  fk(0)  # box axis that is vertical in the first (standing) frame = sole normal
  sole_ax = [int(np.abs(d.geom_xmat[g].reshape(3, 3)[2]).argmax()) for g in feet]
  corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])

  sole_z = np.zeros((T, 2))
  sole_tilt = np.zeros((T, 2))
  knee_tau = np.zeros((T, 2))
  for i in range(T):
    fk(i)
    for k, g in enumerate(feet):
      R = d.geom_xmat[g].reshape(3, 3)
      sole_z[i, k] = (d.geom_xpos[g] + (corners * m.geom_size[g]) @ R.T)[:, 2].min()
      sole_tilt[i, k] = np.degrees(np.arccos(min(1.0, abs(R[2, sole_ax[k]]))))
    on = [k for k in range(2) if sole_z[i, k] < sole_z[i].min() + a.contact_tol]
    com = d.subtree_com[1]
    for k in on:
      r = np.array([com[0], com[1], 0.0]) - np.r_[d.xanchor[knees[k]][:2], 0.0]
      f = np.array([0.0, 0.0, weight / len(on)])
      knee_tau[i, k] = abs(np.cross(r, f) @ d.xaxis[knees[k]])

  ypr = Rotation.from_quat(base_q[:, [1, 2, 3, 0]]).as_euler("ZYX", degrees=True)
  lean = np.maximum(np.abs(ypr[:, 1]), np.abs(ypr[:, 2]))
  both = (sole_z.max(1) < sole_z.min(1) + a.contact_tol)
  lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
  pinned = ((q <= lo + 0.02) | (q >= hi - 0.02)).mean(0)
  jn = [m.joint(j).name for j in range(1, m.njnt)]

  print(f"{a.motion.name}: {T} frames, {T / fps:.1f} s, mass {weight / 9.81:.1f} kg")
  print(f"{'t[s]':>6} {'lean°':>6} {'soleTilt°':>9} {'both%':>6} {'knee Nm':>8}")
  w = int(a.window * fps)
  for s in range(0, T, w):
    e = slice(s, s + w)
    print(f"{s / fps:6.1f} {lean[e].max():6.1f} {sole_tilt[e].max():9.1f} "
          f"{both[e].mean() * 100:6.0f} {knee_tau[e].max():8.1f}")

  checks = [
    ("base lean (p90)", np.percentile(lean, 90), a.max_lean, "°"),
    ("sole tilt (p50)", np.median(sole_tilt.max(1)), a.max_sole_tilt, "°"),
    ("knee torque (p90)", np.percentile(knee_tau.max(1), 90), a.knee_limit, " Nm"),
    ("both feet down", both.mean() * 100, None, " %"),
  ]
  bad = False
  print()
  for name, val, lim, unit in checks:
    if lim is None:
      ok = val >= 50
      print(f"{'PASS' if ok else 'WARN'} {name:18s} {val:6.1f}{unit} (want ≥ 50)")
    else:
      ok = val <= lim
      print(f"{'PASS' if ok else 'FAIL'} {name:18s} {val:6.1f}{unit} (limit {lim})")
      bad |= not ok
  for j in np.argsort(-pinned):
    if pinned[j] < 0.2:
      break
    print(f"WARN {jn[j]} at joint limit {pinned[j] * 100:.0f}% of frames")
  return 1 if bad else 0


if __name__ == "__main__":
  sys.exit(main())
