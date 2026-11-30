"""Robot-side runner for mjlab BeyondMimic tracking policies (numpy, onnx, onnxruntime).

The same class drives the MuJoCo sim2sim check (sim2sim.py) and the real robot, so
whatever passes sim2sim is exactly the code that runs on hardware.

Everything the runner needs comes from the ONNX file mjlab exports:
  inputs  obs (1, N), time_step (1, 1)
  outputs actions, joint_pos, joint_vel, body_pos_w, body_quat_w, ... (the reference
          motion is baked into the file)
  metadata joint_names, joint_stiffness/damping, default_joint_pos, action_scale,
          observation_names, anchor_body_name, body_names

Supported actor observation terms (mjlab tracking task):
  command               ref joint_pos[t], ref joint_vel[t]
  motion_anchor_pos_b   (state-estimation variant only; not supported on hardware)
  motion_anchor_ori_b   first two columns of R(q_robot^-1 * q_ref), row-major
  base_lin_vel          (state-estimation variant only)
  base_ang_vel          IMU gyro in the base frame
  gravity               IMU attitude: R(q_base)^T (0, 0, -1)
  joint_pos             q - q_default
  joint_vel             dq
  actions               previous raw policy output

Quaternions are wxyz throughout.
"""

from __future__ import annotations

import numpy as np
import onnx
import onnxruntime as ort


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = a
  bw, bx, by, bz = b
  return np.array([
    aw * bw - ax * bx - ay * by - az * bz,
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
  ])


def _quat_conj(q: np.ndarray) -> np.ndarray:
  return np.array([q[0], -q[1], -q[2], -q[3]])


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
  w, x, y, z = q / np.linalg.norm(q)
  return np.array([
    [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
  ])


def _yaw_quat(q: np.ndarray) -> np.ndarray:
  w, x, y, z = q
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def _csv(meta: dict[str, str], key: str) -> list[str]:
  return meta[key].split(",")


class TrackingPolicy:
  SUPPORTED_OBS = (
    "command",
    "motion_anchor_ori_b",
    "base_ang_vel",
    "gravity",
    "joint_pos",
    "joint_vel",
    "actions",
  )

  def __init__(self, onnx_path: str):
    self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    meta = self.session.get_modelmeta().custom_metadata_map
    self.joint_names = _csv(meta, "joint_names")
    self.kp = np.array(_csv(meta, "joint_stiffness"), dtype=np.float64)
    self.kd = np.array(_csv(meta, "joint_damping"), dtype=np.float64)
    self.default_q = np.array(_csv(meta, "default_joint_pos"), dtype=np.float64)
    self.action_scale = np.array(_csv(meta, "action_scale"), dtype=np.float64)
    self.obs_names = _csv(meta, "observation_names")
    unsupported = [n for n in self.obs_names if n not in self.SUPPORTED_OBS]
    if unsupported:
      raise ValueError(
        f"observation terms {unsupported} need a global state estimate; "
        "export the *-BHL (no state estimation) task instead"
      )
    self.body_names = _csv(meta, "body_names")
    self.anchor_idx = self.body_names.index(meta["anchor_body_name"])
    self.num_obs = self.session.get_inputs()[0].shape[1]
    self.nj = len(self.joint_names)
    # Closed-loop robots (PANDORA): observations cover all joints, actions only the
    # actuated ones (mjlab metadata lists kp/kd/action_scale for actuated joints in
    # joint order). action_joint_names: from the metadata if present, else every joint
    # that is not a passive PANDORA loop joint.
    if len(self.action_scale) == self.nj:
      self.action_joint_names = list(self.joint_names)
    elif "action_joint_names" in meta:
      self.action_joint_names = _csv(meta, "action_joint_names")
    else:
      from pandora_kinematics import is_pandora_motor
      self.action_joint_names = [n for n in self.joint_names
                                 if not n.startswith("PEL19_") or is_pandora_motor(n)]
    self.act_idx = np.array([self.joint_names.index(n) for n in self.action_joint_names])
    assert len(self.act_idx) == len(self.action_scale) == len(self.kp), (
      len(self.act_idx), len(self.action_scale), len(self.kp))
    self.na = len(self.act_idx)
    self.default_q_act = self.default_q[self.act_idx]

    # Pull the whole reference out once (outputs only depend on time_step).
    # The frame count is the first dim of the baked-in joint_pos buffer.
    num_frames = next(
      int(i.dims[0])
      for i in onnx.load(onnx_path).graph.initializer
      if i.name.split(".")[0] == "joint_pos" and len(i.dims) == 2
    )
    zero = np.zeros((1, self.num_obs), dtype=np.float32)
    ref_q, ref_dq, ref_quat, ref_pos = [], [], [], []
    for t in range(num_frames):
      out = self.session.run(None, {"obs": zero, "time_step": np.array([[t]], np.float32)})
      ref_q.append(out[1][0])
      ref_dq.append(out[2][0])
      ref_pos.append(out[3][0, self.anchor_idx])
      ref_quat.append(out[4][0, self.anchor_idx])
    self.ref_q = np.array(ref_q, dtype=np.float64)
    self.ref_dq = np.array(ref_dq, dtype=np.float64)
    self.ref_anchor_pos = np.array(ref_pos, dtype=np.float64)
    self.ref_anchor_quat = np.array(ref_quat, dtype=np.float64)
    self.num_steps = len(self.ref_q)
    self.reset()

  def reset(self, base_quat: np.ndarray | None = None) -> None:
    """Call once when tracking starts. base_quat is the robot's current IMU
    orientation; its yaw is aligned to the reference's first frame."""
    self.t = 0
    self.last_action = np.zeros(self.na)
    if base_quat is None:
      self.yaw_align = np.array([1.0, 0.0, 0.0, 0.0])
    else:
      self.yaw_align = _quat_mul(
        _yaw_quat(self.ref_anchor_quat[0]), _quat_conj(_yaw_quat(base_quat))
      )

  @property
  def done(self) -> bool:
    return self.t >= self.num_steps - 1

  def observation(
    self, q: np.ndarray, dq: np.ndarray, base_quat: np.ndarray, gyro: np.ndarray
  ) -> np.ndarray:
    t = min(self.t, self.num_steps - 1)
    robot_q = _quat_mul(self.yaw_align, base_quat)
    rel = _quat_mul(_quat_conj(robot_q), self.ref_anchor_quat[t])
    terms = {
      "command": np.concatenate([self.ref_q[t], self.ref_dq[t]]),
      "motion_anchor_ori_b": _quat_to_mat(rel)[:, :2].reshape(-1),
      "base_ang_vel": gyro,
      # projected gravity in the base frame (yaw-independent, from the IMU attitude)
      "gravity": _quat_to_mat(base_quat).T @ np.array([0.0, 0.0, -1.0]),
      "joint_pos": q - self.default_q,
      "joint_vel": dq,
      "actions": self.last_action,
    }
    obs = np.concatenate([terms[n] for n in self.obs_names]).astype(np.float32)
    assert obs.shape[0] == self.num_obs, (obs.shape, self.num_obs)
    return obs

  def step(
    self, q: np.ndarray, dq: np.ndarray, base_quat: np.ndarray, gyro: np.ndarray
  ) -> np.ndarray:
    """One 50 Hz policy step. Inputs (all joints) in self.joint_names order; returns
    position targets for self.action_joint_names (= all joints unless the robot has
    passive loop joints). Advances the reference by one frame."""
    obs = self.observation(q, dq, base_quat, gyro)
    t_in = np.array([[min(self.t, self.num_steps - 1)]], dtype=np.float32)
    action = self.session.run(["actions"], {"obs": obs[None], "time_step": t_in})[0][0]
    self.last_action = action.astype(np.float64)
    self.t += 1
    return self.default_q_act + self.action_scale * self.last_action
