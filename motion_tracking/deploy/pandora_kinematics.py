"""Passive-joint estimation for PANDORA S1 (+ v1arm) from the motor encoders.

The real robot only measures the 15 PANDORA motors (hip J1/J2/J3, knee crank, ankle
drives A/B, waist roll/pitch/yaw) and the arm motors. The tracking policy observes
all 45 hinge joints of the mjlab model, including the passive ones closed by the
6 connect equalities (knee four-bar link + knee, ankle pitch/roll and the two rods'
spherical joints). LoopSolver fills them in by Gauss-Newton on the loop residual
with the MuJoCo model (warm-started, 2-4 iterations per 50 Hz step), and maps
the motor velocities to passive velocities through the constraint Jacobian.

  solver = LoopSolver(xml)                   # omniretarget/models/pandora_v1arm.xml
  q, dq = solver.full_state(names, q_meas, dq_meas)   # names: measured joints
  q[solver.index(n)] ...                     # full 45-joint vectors, model order
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

MOTOR_PATTERNS = ("_J1_joint", "_J2_joint", "_J3_joint", "_crank_joint",
                  "_ankle_drive_A_joint", "_ankle_drive_B_joint")
DEFAULT_XML = Path(__file__).resolve().parents[2] / "omniretarget/models/pandora_v1arm.xml"


def is_pandora_motor(name: str) -> bool:
  return name.startswith("W_") or (name.startswith("PEL19_") and name.endswith(MOTOR_PATTERNS))


class LoopSolver:
  def __init__(self, xml: str | Path = DEFAULT_XML, iters: int = 4, damping: float = 1e-6):
    self.m = mujoco.MjModel.from_xml_path(str(xml))
    self.d = mujoco.MjData(self.m)
    self.iters, self.damping = iters, damping
    m = self.m
    self.names = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    self.qadr = np.array([m.joint(n).qposadr[0] for n in self.names])
    self.vadr = np.array([m.joint(n).dofadr[0] for n in self.names])
    loop_bodies = {m.body(m.eq_obj1id[e]).name for e in range(m.neq)} | {m.body(m.eq_obj2id[e]).name for e in range(m.neq)}
    # passive = hinge joints inside the leg loops that have no motor
    self.passive = [n for n in self.names if n.startswith("PEL19_") and not is_pandora_motor(n)]
    self.p_v = np.array([m.joint(n).dofadr[0] for n in self.passive])
    self.p_q = np.array([m.joint(n).qposadr[0] for n in self.passive])
    self.q = m.qpos0.copy()
    self.q[2] = 1.0
    self.warm = False
    assert loop_bodies, "model has no loop equalities"

  def index(self, name: str) -> int:
    return self.names.index(name)

  def _residual_and_jac(self):
    m, d = self.m, self.d
    r, J = [], []
    for e in range(m.neq):
      b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
      p1 = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[e, :3]
      p2 = d.xpos[b2] + d.xmat[b2].reshape(3, 3) @ m.eq_data[e, 3:6]
      j1 = np.zeros((3, m.nv)); j2 = np.zeros((3, m.nv))
      mujoco.mj_jac(m, d, j1, None, p1, b1); mujoco.mj_jac(m, d, j2, None, p2, b2)
      r.append(p1 - p2); J.append(j1 - j2)
    return np.concatenate(r), np.vstack(J)

  def full_state(self, names, q_meas, dq_meas):
    """names/q_meas/dq_meas: measured joints (motors + arms). Returns (q, dq) for all
    hinge joints in self.names order; passive ones solved from the loops."""
    m, d = self.m, self.d
    adr = np.array([m.joint(n).qposadr[0] for n in names])
    vadr = np.array([m.joint(n).dofadr[0] for n in names])
    self.q[adr] = q_meas
    if not self.warm:  # parallelogram knee: knee = crank, link = -crank (first call)
      for s in "LR":
        c = self.q[m.joint(f"PEL19_{s}_crank_joint").qposadr[0]]
        self.q[m.joint(f"PEL19_{s}_knee_joint").qposadr[0]] = c
        self.q[m.joint(f"PEL19_{s}_link_joint").qposadr[0]] = -c
      self.warm = True
    d.qpos[:] = self.q
    for _ in range(self.iters):
      mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)  # mj_jac needs cdof from mj_comPos
      r, J = self._residual_and_jac()
      if np.abs(r).max() < 1e-6:
        break
      Jp = J[:, self.p_v]
      dx = -np.linalg.solve(Jp.T @ Jp + self.damping * np.eye(len(self.p_v)), Jp.T @ r)
      d.qpos[self.p_q] += np.clip(dx, -0.3, 0.3)  # stay on the current branch
    self.q[:] = d.qpos
    self.residual = float(np.abs(r).max())
    # velocities: J_p dq_p + J_m dq_m = 0
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    _, J = self._residual_and_jac()
    dq_all = np.zeros(m.nv)
    dq_all[vadr] = dq_meas
    Jp = J[:, self.p_v]
    dq_all[self.p_v] = -np.linalg.solve(Jp.T @ Jp + self.damping * np.eye(len(self.p_v)), Jp.T @ (J @ dq_all))
    return self.q[self.qadr].copy(), dq_all[self.vadr].copy()
