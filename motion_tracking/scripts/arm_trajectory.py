"""Turn a retargeted motion into an arm-only trajectory the BHL board will accept.

Upper-body first: the real robot drives only the 10 arm motors (legs not wired),
through bhl_onboard_ws (RDK X5). This script applies the board's constraints:

  - joint limits from bhl_x5.yaml, pulled in by the board's limit_margin
  - joints with `enabled: false` (CAN 8, right elbow pitch) are dropped
  - zero-phase low-pass (default 2 Hz) to remove retarget jitter
  - optional amplitude scaling toward the zero pose (--amplitude 0.3 for first runs)
  - uniform time stretch so no joint exceeds --vmax (board slews at 1 rad/s)
  - a lead-in so the commander's ramp from the current pose also stays under vmax

Input: a motion CSV from retarget_to_csv.py (BHL joint order) or a raw
~/volumetric_retarget/out/*_robot.npz. Output: JSON {joint_names, times, positions}
for deploy/send_arm_trajectory.py, plus a short summary.

  python3 scripts/arm_trajectory.py ~/volumetric_retarget/out/take2_tri_robot.npz \
      data/take2_arms.json --start 16 --end 46 --amplitude 0.5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, filtfilt

BOARD_YAML = Path.home() / "bhl_onboard_ws/src/bhl_onboard/config/bhl_x5.yaml"
DEXHAND_XML = Path.home() / "berkeley_humanoid_lite_dexhand/scene.xml"
ARM_JOINTS = (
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
)


def load_arm_motion(path: Path, fps_csv: float) -> tuple[np.ndarray, float]:
  if path.suffix == ".csv":
    d = np.loadtxt(path, delimiter=",")
    return d[:, 7:17], fps_csv  # BHL order: 10 arm joints first
  import mujoco

  src = np.load(path)
  dex = mujoco.MjModel.from_xml_path(str(DEXHAND_XML))
  adr = [dex.joint(n).qposadr[0] for n in ARM_JOINTS]
  return src["qpos"][:, adr], float(src["fps"])


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
  ap.add_argument("input", type=Path)
  ap.add_argument("output", type=Path)
  ap.add_argument("--start", type=float, default=0.0, help="clip start [s]")
  ap.add_argument("--end", type=float, default=None, help="clip end [s]")
  ap.add_argument("--csv-fps", type=float, default=30.0)
  ap.add_argument("--cutoff", type=float, default=2.0, help="low-pass [Hz]")
  ap.add_argument("--amplitude", type=float, default=1.0, help="scale toward q=0")
  ap.add_argument("--vmax", type=float, default=0.8, help="max joint speed [rad/s]")
  ap.add_argument("--rate", type=float, default=25.0, help="output points per second")
  ap.add_argument("--board-yaml", type=Path, default=BOARD_YAML)
  ap.add_argument("--joints", default="all", choices=("all", "left", "right"))
  args = ap.parse_args()

  q, fps = load_arm_motion(args.input, args.csv_fps)
  i0 = int(round(args.start * fps))
  i1 = len(q) if args.end is None else int(round(args.end * fps))
  q = q[i0:i1]

  board = yaml.safe_load(args.board_yaml.read_text())
  margin = float(board["safety"]["limit_margin"])
  motors = {m["name"]: m for m in board["motors"] if "device_id" in m}
  keep = [
    i for i, n in enumerate(ARM_JOINTS)
    if n in motors and motors[n].get("enabled", False)
    and (args.joints == "all" or f"_{args.joints}_" in n)
  ]
  dropped = [n for i, n in enumerate(ARM_JOINTS) if i not in keep]
  names = [ARM_JOINTS[i] for i in keep]
  q = q[:, keep]
  lo = np.array([motors[n]["lower"] for n in names]) + margin
  hi = np.array([motors[n]["upper"] for n in names]) - margin

  b, a = butter(2, args.cutoff / (fps / 2))
  q = filtfilt(b, a, q, axis=0)
  # Amplitude toward 0 (the board's zero pose: arms down), then clamp. Zero is
  # inside every arm range except where it is a limit, which the clamp handles.
  q = np.clip(q * args.amplitude, lo, hi)

  # Uniform time stretch to respect vmax.
  v = np.abs(np.gradient(q, 1.0 / fps, axis=0))
  stretch = max(1.0, float(v.max()) / args.vmax)
  t_src = np.arange(len(q)) / fps * stretch
  t_out = np.arange(0.0, t_src[-1], 1.0 / args.rate)
  q_out = np.stack([np.interp(t_out, t_src, q[:, j]) for j in range(len(names))], 1)

  # Lead-in: the commander ramps linearly from wherever the arm is. Budget for
  # the worst case (arm at the far end of its range) at half speed.
  lead = float(np.max(np.maximum(np.abs(q_out[0] - lo), np.abs(hi - q_out[0])))) / (
    0.5 * args.vmax
  )
  lead = max(lead, 2.0)
  times = (t_out + lead).tolist()

  out = {
    "joint_names": names,
    "times": [round(t, 4) for t in times],
    "positions": np.round(q_out, 5).tolist(),
    "source": str(args.input),
    "clip": [args.start, args.end],
    "amplitude": args.amplitude,
    "vmax": args.vmax,
    "time_stretch": round(stretch, 3),
    "dropped_joints": dropped,
  }
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(out))
  vv = np.abs(np.diff(q_out, axis=0)).max() * args.rate
  print(f"wrote {args.output}: {len(names)} joints, {len(times)} points, "
        f"lead-in {lead:.1f} s + motion {t_out[-1]:.1f} s (stretch x{stretch:.2f}), "
        f"peak speed {vv:.2f} rad/s")
  if dropped:
    print("dropped (disabled on the board or not selected):", ", ".join(dropped))


if __name__ == "__main__":
  main()
