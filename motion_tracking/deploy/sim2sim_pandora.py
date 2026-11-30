"""Sim2sim gate for PANDORA S1 + v1arm whole-body tracking policies (BeyondMimic ONNX).

Runs the exported policy through TrackingPolicy -- the runner the real robot uses --
in plain MuJoCo (CPU), with on purpose differences from training:
  - explicit PD torques at 1 kHz, clipped to the motor peak torque (training: MuJoCo
    position actuators at 200 Hz),
  - passive loop joints (knee, ankle pitch/roll, rods) are NOT read from the simulator:
    LoopSolver estimates them from the motor angles exactly as on the robot,
  - random initial yaw (the IMU yaw is arbitrary), start from reference frame 0.

  cd ~/mjlab && uv run python ~/humanoid_sim/motion_tracking/deploy/sim2sim_pandora.py <policy.onnx> \
      [--seconds 20] [--video out.mp4] [--true-passive]

Exit 0 only if the robot did not fall. Use it as the gate before any hardware run.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pandora_kinematics import LoopSolver  # noqa: E402
from tracking_policy import TrackingPolicy  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
XML = ROOT / "omniretarget/models/pandora_v1arm.xml"
CAD_XML = ROOT / "omniretarget/models/pandora_v1arm_cad.xml"


def actuator_table():
  """(regex, effort, armature) from the training actuator configs."""
  from bhl_mjlab.robots import pandora_s1 as P
  from bhl_mjlab.robots.bhl_v1arm import ACTUATORS_ARM
  rows = []
  for a in (P.ACT_BIG, P.ACT_SMALL) + tuple(ACTUATORS_ARM):
    for e in a.target_names_expr:
      rows.append((re.compile(e), float(a.effort_limit), float(a.armature)))
  return rows


def build_model(dt: float, table) -> mujoco.MjModel:
  spec = mujoco.MjSpec.from_file(str(XML))
  spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                          rgba=[0.3, 0.35, 0.4, 1])
  spec.option.timestep = dt
  for g in spec.geoms:  # collision setup as in training (pandora_v1arm.COLLISION)
    if g.name.endswith("_collision"):
      g.contype = g.conaffinity = 1
      foot = re.fullmatch(r"[LR]_foot_collision", g.name) is not None
      g.condim = 3 if foot else 1
      if foot:
        g.friction[0] = 0.8; g.priority = 1
  for j in spec.joints:
    for rx, _, arm in table:
      if rx.fullmatch(j.name):
        j.armature = arm
  return spec.compile()


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("onnx")
  ap.add_argument("--seconds", type=float, default=0.0, help="0 = whole clip")
  ap.add_argument("--dt", type=float, default=0.001)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--true-passive", action="store_true", help="read passive joints from the sim")
  ap.add_argument("--video", type=Path)
  a = ap.parse_args()

  pol = TrackingPolicy(a.onnx)
  table = actuator_table()
  m = actuator_m = build_model(a.dt, table)
  d = mujoco.MjData(m)
  solver = LoopSolver(XML)
  decim = int(round(0.02 / a.dt))
  names = pol.joint_names
  qadr = np.array([m.joint(n).qposadr[0] for n in names])
  vadr = np.array([m.joint(n).dofadr[0] for n in names])
  act = pol.action_joint_names
  aq = np.array([m.joint(n).qposadr[0] for n in act]); av = np.array([m.joint(n).dofadr[0] for n in act])
  effort = np.array([next(e for rx, e, _ in table if rx.fullmatch(n)) for n in act])
  sol_idx = np.array([solver.index(n) for n in names])
  gyro = m.sensor("imu_ang_vel").adr[0]; imu = m.site("imu").id; base = m.body("base_link").id

  rng = np.random.default_rng(a.seed)
  yaw = rng.uniform(-np.pi, np.pi)
  d.qpos[qadr] = pol.ref_q[0]
  qy = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]); q0 = np.zeros(4)
  mujoco.mju_mulQuat(q0, qy, pol.ref_anchor_quat[0]); d.qpos[3:7] = q0
  mujoco.mj_kinematics(m, d)
  zmin = min(d.geom_xpos[m.geom(f"{s}_foot_collision").id][2] for s in "LR")
  d.qpos[2] = pol.ref_anchor_pos[0][2] if zmin > 0 else d.qpos[2]
  mujoco.mj_kinematics(m, d)
  zmin = min(d.geom_xpos[m.geom(f"{s}_foot_collision").id][2] - 0.01 for s in "LR")
  d.qpos[2] -= zmin - 0.001
  target = pol.ref_q[0][pol.act_idx].copy()

  def imu_quat():
    q = np.zeros(4); mujoco.mju_mat2Quat(q, d.site_xmat[imu]); return q

  def observe():
    if a.true_passive:
      return d.qpos[qadr].copy(), d.qvel[vadr].copy()
    q, dq = solver.full_state(act, d.qpos[aq], d.qvel[av])
    return q[sol_idx], dq[sol_idx]

  for _ in range(int(0.1 / a.dt)):  # settle on the floor with PD
    tau = pol.kp * (target - d.qpos[aq]) - pol.kd * d.qvel[av]
    d.qfrc_applied[:] = 0; d.qfrc_applied[av] = np.clip(tau, -effort, effort)
    mujoco.mj_step(m, d)
  pol.reset(imu_quat())
  steps = pol.num_steps - 1 if a.seconds <= 0 else min(pol.num_steps - 1, int(a.seconds / 0.02))
  log, err, sat, fell = [], [], [], None
  for k in range(steps):
    q, dq = observe()
    t_ref = pol.t
    target = pol.step(q, dq, imu_quat(), d.sensordata[gyro:gyro + 3].copy())
    err.append(np.abs(d.qpos[qadr] - pol.ref_q[t_ref]).mean())
    for _ in range(decim):
      tau = pol.kp * (target - d.qpos[aq]) - pol.kd * d.qvel[av]
      sat.append(np.mean(np.abs(tau) >= effort))
      d.qfrc_applied[:] = 0; d.qfrc_applied[av] = np.clip(tau, -effort, effort)
      mujoco.mj_step(m, d)
    log.append(d.qpos.copy())
    up = d.xmat[base].reshape(3, 3)[2, 2]
    dz = pol.ref_anchor_pos[pol.t][2] - d.qpos[2]
    if fell is None and (up < 0.5 or dz > 0.25):
      fell = k * 0.02
      print(f"FELL at t={fell:.2f} s (up {up:.2f}, height drop {dz:.2f} m)")
      break
    if k % 50 == 0:
      print(f"t={k * 0.02:5.1f}s  joint err {np.degrees(err[-1]):5.1f} deg  base z {d.qpos[2]:.2f} "
            f"(ref {pol.ref_anchor_pos[pol.t][2]:.2f})  torque-saturated {100 * np.mean(sat[-decim * 50:]):.0f}%", flush=True)
  dur = len(log) * 0.02
  print(f"RESULT: {'FELL at %.2f s' % fell if fell is not None else 'stayed up'} / {steps * 0.02:.1f} s, "
        f"mean joint err {np.degrees(np.mean(err)):.1f} deg, torque saturation {100 * np.mean(sat):.1f}%, "
        f"passive from {'sim' if a.true_passive else 'LoopSolver'}")
  if a.video:  # render in a fresh process: physics + 4.5 M-face CAD model do not fit in RAM together
    import subprocess
    npz = a.video.with_suffix(".qpos.npz"); np.savez(npz, qpos=np.array(log))
    del m, d, solver
    subprocess.run(["python3", __file__, "--render-log", str(npz), str(a.video)], check=False)
  return 0 if fell is None else 1


def render(log, path):
  import subprocess
  m = mujoco.MjModel.from_xml_path(str(CAD_XML))
  m.vis.global_.offwidth, m.vis.global_.offheight = 640, 720
  m.vis.headlight.ambient[:] = [0.35] * 3; m.vis.headlight.diffuse[:] = [0.6] * 3
  d = mujoco.MjData(m); r = mujoco.Renderer(m, 720, 640)
  cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 3.0, 160.0, -8.0
  opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", "640x720", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                        stdin=subprocess.PIPE)
  for i in range(0, len(log), 2):
    d.qpos[:] = log[i]; mujoco.mj_kinematics(m, d)
    cam.lookat[:] = [log[i][0], log[i][1], 0.8]
    r.update_scene(d, cam, opt)
    g = r.scene.geoms[r.scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_PLANE, np.array([6.0, 6.0, 0.1]), np.zeros(3),
                        np.eye(3).ravel(), np.array([0.22, 0.32, 0.45, 1], np.float32)); r.scene.ngeom += 1
    ff.stdin.write(r.render().tobytes())
  ff.stdin.close(); ff.wait(); print("wrote", path)


if __name__ == "__main__":
  if len(sys.argv) == 4 and sys.argv[1] == "--render-log":
    render(np.load(sys.argv[2])["qpos"], Path(sys.argv[3]))
    import os
    sys.stdout.flush(); os._exit(0)
  rc = main()
  import os
  sys.stdout.flush(); os._exit(rc)
