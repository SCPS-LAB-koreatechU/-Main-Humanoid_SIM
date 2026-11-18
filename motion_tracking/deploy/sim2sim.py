"""Sim2sim check: run an exported tracking policy in plain MuJoCo (CPU) through
TrackingPolicy, the same runner the real robot uses.

Differences from training on purpose: explicit PD torques with the real torque
limits computed at 1 kHz (training uses MuJoCo position actuators at 200 Hz), the
MJCF's own joint friction/armature, no reference-state init (starts standing in
the home pose), and the IMU yaw is randomised so yaw alignment is exercised.

  python3 deploy/sim2sim.py <policy.onnx> [--video out.mp4] [--viewer]

Prints per-second tracking errors and exits non-zero if the robot falls.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from tracking_policy import TrackingPolicy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BHL_XML = ROOT / "src/bhl_mjlab/robots/bhl/bhl.xml"
EFFORT = {"arm_": 4.0, "leg_": 6.0}  # keep in sync with bhl_constants.py

FLOOR = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" rgba="0.3 0.35 0.4 1"
          friction="0.6"/>
  </worldbody>
</mujoco>
"""


def build_model(dt: float) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(BHL_XML))
  floor = mujoco.MjSpec.from_string(FLOOR)
  spec.attach(floor, frame=spec.worldbody.add_frame())
  spec.option.timestep = dt
  for g in spec.geoms:  # enable collision geoms like the training config
    if g.name.endswith("_collision"):
      g.contype, g.conaffinity = 1, 1
      g.condim = 3 if "foot" in g.name else 1
      if "foot" in g.name:
        g.friction[0] = 0.6
  return spec.compile()


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("onnx")
  ap.add_argument("--video", type=Path)
  ap.add_argument("--viewer", action="store_true")
  ap.add_argument("--dt", type=float, default=0.001)
  ap.add_argument("--yaw", type=float, default=None, help="initial yaw [rad]")
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args()

  pol = TrackingPolicy(args.onnx)
  model = build_model(args.dt)
  data = mujoco.MjData(model)
  decim = int(round(0.02 / args.dt))

  qadr = np.array([model.joint(n).qposadr[0] for n in pol.joint_names])
  vadr = np.array([model.joint(n).dofadr[0] for n in pol.joint_names])
  effort = np.array([next(v for k, v in EFFORT.items() if n.startswith(k))
                     for n in pol.joint_names])
  gyro_adr = model.sensor("imu_ang_vel").adr[0]
  imu_site = model.site("imu").id

  # Start: home pose standing, random yaw (the real robot's IMU yaw is arbitrary).
  rng = np.random.default_rng(args.seed)
  yaw = rng.uniform(-np.pi, np.pi) if args.yaw is None else args.yaw
  data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
  data.qpos[qadr] = pol.ref_q[0]
  mujoco.mj_kinematics(model, data)
  zmin = min(
    data.geom_xpos[model.geom(f"{s}_foot_collision").id][2] for s in ("left", "right")
  )
  data.qpos[2] = -zmin + 0.02 + 0.001
  target = pol.ref_q[0].copy()

  def imu_quat() -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, data.site_xmat[imu_site])
    return q

  # Let the feet touch down (0.1 s). PD alone cannot hold BHL upright for long
  # (it tips over after ~1.3 s), so the policy must take over right away.
  for _ in range(int(0.1 / args.dt)):
    q, dq = data.qpos[qadr], data.qvel[vadr]
    tau = pol.kp * (target - q) - pol.kd * dq
    data.qfrc_applied[vadr] = np.clip(tau, -effort, effort)
    mujoco.mj_step(model, data)

  pol.reset(imu_quat())
  model.vis.headlight.ambient[:] = 0.5
  model.vis.headlight.diffuse[:] = 0.6
  renderer = mujoco.Renderer(model, 480, 640) if args.video else None
  cam = mujoco.MjvCamera()
  cam.distance, cam.elevation = 2.0, -10
  ref_data = mujoco.MjData(model)  # reference pose, rendered beside the robot
  post_fall = 0  # keep filming 1 s after a fall
  frames = []
  viewer = None
  if args.viewer:
    import importlib

    viewer = importlib.import_module("mujoco.viewer").launch_passive(model, data)

  err_q, fell = [], False
  while not pol.done:
    q, dq = data.qpos[qadr].copy(), data.qvel[vadr].copy()
    gyro = data.sensordata[gyro_adr : gyro_adr + 3].copy()
    t_ref = pol.t
    target = pol.step(q, dq, imu_quat(), gyro)
    if not fell:
      err_q.append(np.abs(q - pol.ref_q[t_ref]))
      t_end = pol.t
    for _ in range(decim):
      q, dq = data.qpos[qadr], data.qvel[vadr]
      tau = pol.kp * (target - q) - pol.kd * dq
      data.qfrc_applied[vadr] = np.clip(tau, -effort, effort)
      mujoco.mj_step(model, data)
    up = data.xmat[model.body("base").id].reshape(3, 3)[2, 2]
    if up < 0.3 and not fell:
      fell = True
      print(f"FELL at t={pol.t * 0.02:.2f} s")
    if fell:
      post_fall += 1
      if renderer is None or post_fall > 50:
        break
    if viewer is not None:
      viewer.sync()
    if renderer is not None and pol.t % 2 == 0:
      # Left: reference (clip frame), right: simulated robot (yaw-rotated view).
      k = min(pol.t, pol.num_steps - 1)
      ref_data.qpos[:3] = pol.ref_anchor_pos[k] - pol.ref_anchor_pos[0] * [1, 1, 0]
      ref_data.qpos[3:7] = pol.ref_anchor_quat[k]
      ref_data.qpos[qadr] = pol.ref_q[k]
      mujoco.mj_kinematics(model, ref_data)
      ref_yaw = 2 * np.arctan2(pol.ref_anchor_quat[0][3], pol.ref_anchor_quat[0][0])
      views = []
      for d, az in ((ref_data, ref_yaw), (data, yaw)):
        cam.lookat[:] = d.xpos[model.body("base").id] * [1, 1, 0] + [0, 0, 0.45]
        cam.azimuth = 90 + np.degrees(az)
        renderer.update_scene(d, cam)
        views.append(renderer.render())
      frames.append(np.concatenate(views, axis=1))
    if pol.t % 50 == 0:
      e = np.degrees(np.mean(err_q[-50:], axis=0))
      print(f"t={pol.t * 0.02:5.1f}s joint err mean {e.mean():5.1f} deg "
            f"(legs {e[10:].mean():5.1f}, arms {e[:10].mean():5.1f})")

  e = np.degrees(np.mean(err_q, axis=0))
  print(f"\n{'FELL' if fell else 'OK'}: {t_end * 0.02:.1f}/{pol.num_steps * 0.02:.1f} s, "
        f"mean joint err {e.mean():.1f} deg")
  if renderer is not None and frames:
    import mediapy

    mediapy.write_video(str(args.video), frames, fps=25)
    print(f"wrote {args.video}")
  return 1 if fell else 0


if __name__ == "__main__":
  sys.exit(main())
