"""Convert a volumetric retarget result to a BHL motion CSV for mjlab.

Input: ~/volumetric_retarget/out/*_robot.npz (qpos (T,77) on the BHL+DexHand model:
base pos(3) + quat wxyz(4) + 70 joints).
Output: CSV rows in Unitree/BeyondMimic convention, one frame per row:
  x y z qx qy qz qw  <22 BHL joints in BHL_JOINT_NAMES order>

Fingers are dropped (the 22-DOF BHL has no hands). The script also
  - clamps joints to 95 % of their limits,
  - puts the lowest foot collision box on z = 0 (per frame by default),
  - optionally slows the clip down (--speed < 1) for the weak 4-6 Nm actuators,
  - adds smooth blends from/to the standing home pose at both ends, so the policy
    starts and ends from the pose the real robot is in when RL mode is entered.

Usage (any Python with mujoco/numpy/scipy):
  python3 scripts/retarget_to_csv.py ~/volumetric_retarget/out/take2_tri_robot.npz \
      data/take2_tri.csv --start 2.0 --end 30.0 --speed 0.75
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
BHL_XML = ROOT / "src/bhl_mjlab/robots/bhl/bhl.xml"
DEXHAND_XML = Path.home() / "berkeley_humanoid_lite_dexhand/scene.xml"

JOINTS = (
  "arm_left_shoulder_pitch_joint",
  "arm_left_shoulder_roll_joint",
  "arm_left_shoulder_yaw_joint",
  "arm_left_elbow_pitch_joint",
  "arm_left_elbow_roll_joint",
  "arm_right_shoulder_pitch_joint",
  "arm_right_shoulder_roll_joint",
  "arm_right_shoulder_yaw_joint",
  "arm_right_elbow_pitch_joint",
  "arm_right_elbow_roll_joint",
  "leg_left_hip_roll_joint",
  "leg_left_hip_yaw_joint",
  "leg_left_hip_pitch_joint",
  "leg_left_knee_pitch_joint",
  "leg_left_ankle_pitch_joint",
  "leg_left_ankle_roll_joint",
  "leg_right_hip_roll_joint",
  "leg_right_hip_yaw_joint",
  "leg_right_hip_pitch_joint",
  "leg_right_knee_pitch_joint",
  "leg_right_ankle_pitch_joint",
  "leg_right_ankle_roll_joint",
)
HOME = {
  "leg_left_hip_pitch_joint": -0.2,
  "leg_left_knee_pitch_joint": 0.4,
  "leg_left_ankle_pitch_joint": -0.3,
  "leg_right_hip_pitch_joint": -0.2,
  "leg_right_knee_pitch_joint": 0.4,
  "leg_right_ankle_pitch_joint": -0.3,
}


def foot_min_z(model: mujoco.MjModel, data: mujoco.MjData) -> float:
  """Lowest corner of the two foot collision boxes."""
  zmin = np.inf
  for side in ("left", "right"):
    g = model.geom(f"{side}_foot_collision")
    R = data.geom_xmat[g.id].reshape(3, 3)
    c = data.geom_xpos[g.id]
    corners = np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T * g.size
    zmin = min(zmin, float((c + corners @ R.T)[:, 2].min()))
  return zmin


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("input", type=Path)
  ap.add_argument("output", type=Path)
  ap.add_argument("--start", type=float, default=0.0, help="clip start [s]")
  ap.add_argument("--end", type=float, default=None, help="clip end [s]")
  ap.add_argument("--speed", type=float, default=1.0, help="playback speed factor")
  ap.add_argument("--blend", type=float, default=1.5, help="home-pose blend [s]")
  ap.add_argument("--hold", type=float, default=1.0, help="hold home pose [s]")
  ap.add_argument(
    "--ground",
    choices=("frame", "clip"),
    default="frame",
    help="frame: lowest foot touches z=0 every frame (0.2 s smoothed); "
    "clip: one offset for the whole clip (keeps jumps)",
  )
  args = ap.parse_args()

  src = np.load(args.input)
  q_src = src["qpos"]
  fps = float(src["fps"])
  dex = mujoco.MjModel.from_xml_path(str(DEXHAND_XML))
  model = mujoco.MjModel.from_xml_path(str(BHL_XML))
  data = mujoco.MjData(model)
  if q_src.shape[1] != dex.nq:
    raise ValueError(f"expected qpos width {dex.nq}, got {q_src.shape[1]}")

  i0 = int(round(args.start * fps))
  i1 = q_src.shape[0] if args.end is None else int(round(args.end * fps))
  q_src = q_src[i0:i1]

  src_adr = [dex.joint(n).qposadr[0] for n in JOINTS]
  dst_adr = [model.joint(n).qposadr[0] for n in JOINTS]
  lo = np.array([model.joint(n).range[0] for n in JOINTS])
  hi = np.array([model.joint(n).range[1] for n in JOINTS])
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.95

  pos = q_src[:, :3].copy()
  rot = Rotation.from_quat(q_src[:, 3:7], scalar_first=True)
  jnt = np.clip(q_src[:, src_adr], mid - half, mid + half)

  # Time-scale (resample at the original fps over a stretched timeline).
  if args.speed != 1.0:
    t_old = np.arange(len(pos)) / fps
    t_new = np.arange(0.0, t_old[-1] / args.speed, 1.0 / fps) * args.speed
    pos = np.stack([np.interp(t_new, t_old, pos[:, k]) for k in range(3)], 1)
    jnt = np.stack([np.interp(t_new, t_old, jnt[:, k]) for k in range(22)], 1)
    rot = Slerp(t_old, rot)(t_new)

  # Ground contact: shift so the lowest foot point over the clip is at z = 0.
  def fk_min_z(p, r, j):
    data.qpos[:3] = p
    data.qpos[3:7] = r.as_quat(scalar_first=True)
    data.qpos[dst_adr] = j
    mujoco.mj_kinematics(model, data)
    return foot_min_z(model, data)

  per_frame = np.array([fk_min_z(pos[i], rot[i], jnt[i]) for i in range(len(pos))])
  if args.ground == "clip":
    pos[:, 2] -= np.percentile(per_frame, 2)
  else:  # per-frame: lowest foot on the floor every frame (no flight phases)
    k = max(1, int(0.2 * fps))
    pad = np.pad(per_frame, (k, k), mode="edge")
    pos[:, 2] -= np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), "valid")

  # Home pose at the clip's first/last xy and heading, feet on the ground.
  home_j = np.array([HOME.get(n, 0.0) for n in JOINTS])

  def home_at(p, r):
    yaw = Rotation.from_euler("z", r.as_euler("ZYX")[0])
    hp = np.array([p[0], p[1], 0.0])
    hp[2] -= fk_min_z(hp, yaw, home_j)
    return hp, yaw

  nb, nh = int(args.blend * fps), int(args.hold * fps)
  w = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, nb))  # smooth 0 -> 1

  def segment(p_a, r_a, j_a, p_b, r_b, j_b):
    s = Slerp([0, 1], Rotation.concatenate([r_a, r_b]))(w)
    return p_a + w[:, None] * (p_b - p_a), s, j_a + w[:, None] * (j_b - j_a)

  hp0, hr0 = home_at(pos[0], rot[0])
  hp1, hr1 = home_at(pos[-1], rot[-1])
  pre = segment(hp0, hr0, home_j, pos[0], rot[0], jnt[0])
  post = segment(pos[-1], rot[-1], jnt[-1], hp1, hr1, home_j)
  hold0 = (np.repeat(hp0[None], nh, 0), Rotation.concatenate([hr0] * nh),
           np.repeat(home_j[None], nh, 0))
  hold1 = (np.repeat(hp1[None], nh, 0), Rotation.concatenate([hr1] * nh),
           np.repeat(home_j[None], nh, 0))
  parts = [hold0, pre, (pos, rot, jnt), post, hold1]
  P = np.concatenate([p[0] for p in parts])
  R = Rotation.concatenate([p[1] for p in parts])
  J = np.concatenate([p[2] for p in parts])

  out = np.concatenate([P, R.as_quat(), J], axis=1)  # quat xyzw
  args.output.parent.mkdir(parents=True, exist_ok=True)
  np.savetxt(args.output, out, delimiter=",", fmt="%.6f")
  vel = np.abs(np.diff(J, axis=0)).max(0) * fps
  print(f"wrote {args.output}: {len(out)} frames @ {fps:g} fps "
        f"({len(out) / fps:.1f} s), base z [{P[:, 2].min():.3f}, {P[:, 2].max():.3f}]")
  print("peak joint speed [rad/s]:",
        ", ".join(f"{n.replace('_joint', '')} {v:.1f}" for n, v in
                  sorted(zip(JOINTS, vel), key=lambda x: -x[1])[:5]))


if __name__ == "__main__":
  main()
