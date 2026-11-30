"""MDP terms for the DeepMimic / AMP side of the comparison.

BeyondMimic uses mjlab's own tracking terms unchanged. All terms read the
reference from the shared MotionCommand, so the three methods see the same clip,
the same reference-state initialisation and the same physics.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import nn

from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.reward_manager import RewardTermCfg


class FixedBaseMotionCommand(MotionCommand):
  """MotionCommand for a welded robot: reference-state init writes joints only."""

  def _write_reference_state_to_sim(
    self, env_ids, root_pos, root_ori, root_lin_vel, root_ang_vel, joint_pos, joint_vel
  ) -> None:
    del root_pos, root_ori, root_lin_vel, root_ang_vel
    # Hard limits: the retargeted arms sit at their range ends much of the time,
    # so the 0.9 soft-limit clip would start every episode off the reference.
    lim = self.robot.data.joint_pos_limits[env_ids]
    joint_pos = torch.clip(joint_pos, lim[:, :, 0], lim[:, :, 1])
    self.robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
    self.robot.reset(env_ids=env_ids)

  def _debug_vis_impl(self, visualizer) -> None:
    """Ghost of the reference arms (the parent assumes a free joint)."""
    if self.cfg.viz.mode != "ghost":
      return super()._debug_vis_impl(visualizer)
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return
    if self._ghost_model is None:
      self._ghost_model = copy.deepcopy(self._env.sim.mj_model)
      m = self._ghost_model
      for gi in range(m.ngeom):
        if m.geom_contype[gi] != 0 or m.geom_conaffinity[gi] != 0:
          m.geom_rgba[gi, 3] = 0
        else:
          m.geom_rgba[gi] = self._ghost_color
    adr = self.robot.indexing.joint_q_adr.cpu().numpy()
    for b in env_indices:
      qpos = self._env.sim.mj_model.qpos0.copy()
      qpos[adr] = self.joint_pos[b].cpu().numpy()
      visualizer.add_ghost_mesh(qpos, model=self._ghost_model, label=f"ghost_{b}")


@dataclass(kw_only=True)
class FixedBaseMotionCommandCfg(MotionCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> FixedBaseMotionCommand:
    return FixedBaseMotionCommand(self, env)


def _cmd(env: ManagerBasedRlEnv, name: str) -> MotionCommand:
  return cast(MotionCommand, env.command_manager.get_term(name))


def _idx(cmd: MotionCommand, body_names: tuple[str, ...]) -> list[int]:
  return [cmd.cfg.body_names.index(n) for n in body_names]


##
# Observations.
##


def motion_phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  """DeepMimic clock: normalised clip time and its sin/cos."""
  cmd = _cmd(env, command_name)
  ph = cmd.time_steps.float() / max(cmd.motion.time_step_total - 1, 1)
  w = 2 * torch.pi * ph
  return torch.stack([ph, torch.sin(w), torch.cos(w)], dim=-1)


def ref_body_pos_b(
  env: ManagerBasedRlEnv, command_name: str, body_names: tuple[str, ...]
) -> torch.Tensor:
  """AMP goal: reference positions of the given bodies in the robot base frame."""
  cmd = _cmd(env, command_name)
  ids = _idx(cmd, body_names)
  p = cmd.body_pos_w[:, ids] - cmd.robot_anchor_pos_w[:, None]
  q = cmd.robot_anchor_quat_w[:, None].expand(-1, len(ids), -1)
  return quat_apply_inverse(q, p).reshape(env.num_envs, -1)


def robot_body_pos_b(
  env: ManagerBasedRlEnv, command_name: str, body_names: tuple[str, ...]
) -> torch.Tensor:
  cmd = _cmd(env, command_name)
  ids = _idx(cmd, body_names)
  p = cmd.robot_body_pos_w[:, ids] - cmd.robot_anchor_pos_w[:, None]
  q = cmd.robot_anchor_quat_w[:, None].expand(-1, len(ids), -1)
  return quat_apply_inverse(q, p).reshape(env.num_envs, -1)


##
# DeepMimic rewards (Peng et al. 2018, fixed-base form: no root / CoM terms).
##


def dm_joint_pos_exp(env: ManagerBasedRlEnv, command_name: str, k: float):
  cmd = _cmd(env, command_name)
  err = (cmd.robot_joint_pos - cmd.joint_pos).square().sum(-1)
  return torch.exp(-k * err)


def dm_joint_vel_exp(env: ManagerBasedRlEnv, command_name: str, k: float):
  cmd = _cmd(env, command_name)
  err = (cmd.robot_joint_vel - cmd.joint_vel).square().sum(-1)
  return torch.exp(-k * err)


def dm_body_pos_exp(
  env: ManagerBasedRlEnv, command_name: str, body_names: tuple[str, ...], k: float
):
  cmd = _cmd(env, command_name)
  ids = _idx(cmd, body_names)
  err = (cmd.robot_body_pos_w[:, ids] - cmd.body_pos_w[:, ids]).square().sum((-1, -2))
  return torch.exp(-k * err)


##
# AMP style reward (Peng et al. 2021) with an online-trained discriminator.
##


class _Disc(nn.Module):
  def __init__(self, dim: int, hidden=(1024, 512)):
    super().__init__()
    layers, d = [], dim
    for h in hidden:
      layers += [nn.Linear(d, h), nn.ReLU()]
      d = h
    self.trunk = nn.Sequential(*layers)
    self.head = nn.Linear(d, 1)

  def forward(self, x):
    return self.head(self.trunk(x))


class amp_style_reward:
  """r_style = max(0, 1 - 0.25 (D(s, s') - 1)^2), D trained as an LSGAN.

  AMP state s = arm joint pos, arm joint vel, hand positions in the base frame.
  Reference transitions come from consecutive motion frames (the motion runs at
  the policy rate, 50 Hz). The discriminator is updated inside the reward call
  once per PPO rollout (every ``update_every`` env steps), from a replay buffer
  of recent policy transitions; this keeps AMP a pure env-side term so the
  standard rsl_rl PPO runner is shared by all three methods.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    p = cfg.params
    self.env = env
    self.command_name = p["command_name"]
    # Key bodies whose base-frame positions enter the AMP state (hands, + feet
    # for whole-body), and base height / gravity / velocities if floating.
    self.hand_names = tuple(p["hand_body_names"]) + tuple(p.get("foot_body_names", ()))
    self.floating = bool(p.get("floating", False))
    self.update_every = int(p.get("update_every", 24))
    self.num_updates = int(p.get("num_updates", 16))
    self.batch = int(p.get("batch_size", 4096))
    self.gp = float(p.get("grad_penalty", 10.0))
    self.logit_reg = float(p.get("logit_reg", 0.05))
    cap = int(p.get("buffer_size", 200_000))
    cmd = _cmd(env, self.command_name)
    dev = env.device

    with torch.inference_mode(False):
      ref = self._ref_features(cmd)  # (T, F)
      self.mean = ref.mean(0)
      self.std = ref.std(0).clamp_min(1e-3)
      refn = (ref - self.mean) / self.std
      self.ref_pairs = torch.cat([refn[:-1], refn[1:]], -1)
      dim = self.ref_pairs.shape[1]
      self.disc = _Disc(dim).to(dev)
      self.opt = torch.optim.Adam(self.disc.parameters(), lr=float(p.get("lr", 1e-4)))
      self.buf = torch.zeros(cap, dim, device=dev)
    self.buf_n, self.buf_i, self.calls = 0, 0, 0
    self.prev = None
    self.prev_t = None
    self.stats = {"amp_disc_acc_ref": 0.0, "amp_disc_acc_pol": 0.0, "amp_disc_loss": 0.0}

  def _ref_features(self, cmd: MotionCommand) -> torch.Tensor:
    m = cmd.motion
    ids = _idx(cmd, self.hand_names)
    anchor = cmd.motion_anchor_body_index
    p = m.body_pos_w[:, ids] - m.body_pos_w[:, anchor : anchor + 1]
    q = m.body_quat_w[:, anchor : anchor + 1].expand(-1, len(ids), -1)
    hp = quat_apply_inverse(q, p).reshape(m.time_step_total, -1)
    f = [m.joint_pos, m.joint_vel * 0.1, hp]
    if self.floating:
      qa = m.body_quat_w[:, anchor]
      f += self._root_terms(m.body_pos_w[:, anchor], qa, m.body_lin_vel_w[:, anchor],
                            m.body_ang_vel_w[:, anchor])
    return torch.cat(f, -1)

  @staticmethod
  def _root_terms(pos, quat, lin, ang):
    g = torch.zeros_like(pos)
    g[:, 2] = -1.0
    return [pos[:, 2:3], quat_apply_inverse(quat, g),
            quat_apply_inverse(quat, lin) * 0.5, quat_apply_inverse(quat, ang) * 0.1]

  def _features(self) -> torch.Tensor:
    cmd = _cmd(self.env, self.command_name)
    hp = robot_body_pos_b(self.env, self.command_name, self.hand_names)
    f = [cmd.robot_joint_pos, cmd.robot_joint_vel * 0.1, hp]
    if self.floating:
      f += self._root_terms(cmd.robot_anchor_pos_w - self.env.scene.env_origins,
                            cmd.robot_anchor_quat_w, cmd.robot_anchor_lin_vel_w,
                            cmd.robot_anchor_ang_vel_w)
    return (torch.cat(f, -1) - self.mean) / self.std

  def reset(self, env_ids=None):
    if self.prev is not None and env_ids is not None:
      self.prev_t[env_ids] = -10  # mark: no valid previous state

  def __call__(self, env: ManagerBasedRlEnv, **kwargs) -> torch.Tensor:
    cmd = _cmd(env, self.command_name)
    cur = self._features()
    t = cmd.time_steps.clone()
    if self.prev is None:
      self.prev, self.prev_t = cur.clone(), t.clone()
    # A transition is valid only if the clip advanced by exactly one frame
    # (no reset / wrap-around teleport in between).
    valid = (t - self.prev_t) == 1
    trans = torch.cat([self.prev, cur], -1)
    with torch.no_grad():
      d = self.disc(trans).squeeze(-1)
    r = torch.clamp(1.0 - 0.25 * (d - 1.0).square(), min=0.0) * valid

    v = trans[valid]
    if v.shape[0]:
      n = v.shape[0]
      cap = self.buf.shape[0]
      idx = (torch.arange(n, device=v.device) + self.buf_i) % cap
      self.buf[idx] = v
      self.buf_i = (self.buf_i + n) % cap
      self.buf_n = min(self.buf_n + n, cap)
    self.prev, self.prev_t = cur.clone(), t.clone()

    self.calls += 1
    if self.calls % self.update_every == 0 and self.buf_n >= self.batch:
      self._update()
    log = env.extras.setdefault("log", {})
    for k, val in self.stats.items():
      log[f"Metrics/{k}"] = val
    return r

  def _update(self):
    dev = self.buf.device
    with torch.inference_mode(False), torch.enable_grad():
      acc_r = acc_p = loss_s = 0.0
      for _ in range(self.num_updates):
        pi = self.buf[torch.randint(0, self.buf_n, (self.batch,), device=dev)].clone()
        ri = self.ref_pairs[
          torch.randint(0, self.ref_pairs.shape[0], (self.batch,), device=dev)
        ].clone()
        ri.requires_grad_(True)
        dr, dp = self.disc(ri), self.disc(pi)
        loss = 0.5 * ((dr - 1).square().mean() + (dp + 1).square().mean())
        g = torch.autograd.grad(dr.sum(), ri, create_graph=True)[0]
        loss_gp = self.gp * 0.5 * g.square().sum(-1).mean()
        loss_w = self.logit_reg * self.disc.head.weight.square().sum()
        self.opt.zero_grad()
        (loss + loss_gp + loss_w).backward()
        self.opt.step()
        acc_r += (dr > 0).float().mean().item()
        acc_p += (dp < 0).float().mean().item()
        loss_s += loss.item()
    k = self.num_updates
    self.stats = {
      "amp_disc_acc_ref": acc_r / k,
      "amp_disc_acc_pol": acc_p / k,
      "amp_disc_loss": loss_s / k,
    }
