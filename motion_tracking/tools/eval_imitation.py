"""Evaluate DeepMimic / AMP / BeyondMimic policies on the same clip.

  cd ~/mjlab && MUJOCO_GL=egl uv run python \
      ~/humanoid_sim/motion_tracking/tools/eval_imitation.py \
      --motion ~/humanoid_sim/motion_tracking/data/upper_take2.npz \
      --out ~/Desktop/모방학습_비교/2_mjlab_통일 [--video] [--checkpoint model_6000.pt]

  --robot bhl|v1arm|v1arm_wrist|v1arm_wrist_strong  [--full]  [--run-name tag]

Each controller plays the whole clip once from frame 0 (deterministic, no
termination) in two conditions:
  nominal   the training model
  payload   extra mass on each hand, never seen in training (bhl: +0.8 kg =
            DexHand mass; v1arm models already have the DexHand: +0.5 kg object)
"PD" is the no-policy baseline: PD target = reference joint angle.

Outputs: metrics.json / metrics.md, error_timeline.png, metrics_bar.png,
rollouts.npz, and with --video compare_grid.mp4 (camera | PD | DeepMimic /
AMP | BeyondMimic | live error), reference drawn as a ghost in every pane.
"""

from __future__ import annotations

import os
import io
import json
import multiprocessing as mp
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch
import tyro

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from bhl_mjlab.tasks.imitation import experiment_name, task_id  # noqa: E402
from bhl_mjlab.tasks.imitation.env_cfg import hands_of, imitation_env_cfg  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_rl_cfg  # noqa: E402
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner  # noqa: E402

LOGS = Path(os.environ.get("MJLAB_LOGS", "~/mjlab/logs/rsl_rl")).expanduser()
CAM_VIDEO = Path("~/Desktop/볼류메트릭 영상/260818/mp4/2/untitled 5_cam-011.mp4").expanduser()
FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"
W, H = 640, 480
METHODS = {  # key: (label, color, task suffix)
  "pd": ("PD 재생 (정책 없음)", (150, 150, 150), None),
  "deepmimic": ("DeepMimic", (31, 119, 180), "DeepMimic"),
  "amp": ("AMP", (214, 39, 40), "AMP"),
  "beyondmimic": ("BeyondMimic", (44, 160, 44), "BeyondMimic"),
}
plt.rcParams["font.family"] = "NanumSquareRound"
plt.rcParams["axes.unicode_minus"] = False


def latest_run(method: str, run_name: str | None, robot: str, full: bool) -> Path:
  pat = f"*{run_name}*" if run_name else "*"
  exp = LOGS / experiment_name(method, robot, full)
  runs = sorted(p for p in exp.glob(pat) if p.is_dir())
  if not runs:
    raise FileNotFoundError(f"no run for {method} under {LOGS}")
  return runs[-1]


def checkpoint(run: Path, name: str | None) -> Path:
  if name:
    return run / name
  return max(run.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))


def _jpeg(img: np.ndarray) -> bytes:
  b = io.BytesIO()
  Image.fromarray(img).save(b, format="JPEG", quality=92)
  return b.getvalue()


def _unjpeg(b: bytes) -> np.ndarray:
  return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def rollout(method, motion, mass, ckpt, video, device, frame_dir, robot, full):
  task = "deepmimic" if method == "pd" else method
  cfg = imitation_env_cfg(task, play=True, hand_extra_mass=mass, robot=robot, full=full)
  cfg.scene.num_envs = 1
  cfg.commands["motion"].motion_file = str(motion)
  cfg.commands["motion"].debug_vis = video
  cfg.viewer.width, cfg.viewer.height = W, H
  if full:
    cfg.viewer.distance, cfg.viewer.azimuth, cfg.viewer.elevation = 1.9, 160.0, -8.0
    cfg.viewer.lookat = (0.0, 0.0, 0.35)
  else:
    cfg.viewer.distance, cfg.viewer.azimuth, cfg.viewer.elevation = 1.1, 160.0, -10.0
    cfg.viewer.lookat = (0.0, 0.0, 0.95)
  env = ManagerBasedRlEnv(cfg, device=device, render_mode="rgb_array" if video else None)
  venv = RslRlVecEnvWrapper(env)
  policy = None
  if method != "pd":
    rl = load_rl_cfg(task_id(method, robot, full))
    runner = MotionTrackingOnPolicyRunner(venv, asdict(rl), device=device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
  cmd = env.command_manager.get_term("motion")
  ent = env.scene["robot"]
  hand_ids = [cmd.cfg.body_names.index(h) for h in hands_of(robot)]
  q0 = ent.data.default_joint_pos
  aterm = env.action_manager.get_term("joint_pos")
  scale, tid = aterm._scale, aterm._target_ids
  T = cmd.motion.time_step_total
  obs = venv.get_observations()
  rec = {k: [] for k in REC + REC_POSE}
  if robot == "pandora":  # "arm" metrics = the 15 motor joints (loop joints follow)
    arm = np.zeros(len(ent.joint_names), bool); arm[tid.cpu().numpy()] = True
  else:
    arm = np.array([n.startswith("arm_") for n in ent.joint_names])
  lim = env.sim.mj_model.actuator_forcerange[:, 1].copy()
  frames = []
  with torch.inference_mode():
    for i in range(T - 1):
      if policy is None:
        nxt = torch.clamp(cmd.time_steps + 1, max=T - 1)
        act = (cmd.motion.joint_pos[nxt][:, tid] - q0[:, tid]) / scale
      else:
        act = policy(obs)
      obs, _, _, _ = venv.step(act)
      rec["q"].append(cmd.robot_joint_pos[0].cpu().numpy())
      rec["q_ref"].append(cmd.joint_pos[0].cpu().numpy())
      rec["hand"].append(cmd.robot_body_pos_w[0, hand_ids].cpu().numpy())
      rec["hand_ref"].append(cmd.body_pos_w[0, hand_ids].cpu().numpy())
      rec["tau"].append(ent.data.actuator_force[0].cpu().numpy())
      rec["act"].append(act[0].cpu().numpy())
      rec["root"].append(cmd.robot_anchor_pos_w[0].cpu().numpy())
      rec["root_ref"].append(cmd.anchor_pos_w[0].cpu().numpy())
      g = cmd.robot_anchor_quat_w[0].cpu().numpy()  # tilt from upright
      rec["quat"].append(g); rec["quat_ref"].append(cmd.anchor_quat_w[0].cpu().numpy())
      rec["tilt"].append(np.degrees(np.arccos(np.clip(1 - 2 * (g[1] ** 2 + g[2] ** 2), -1, 1))))
      if video and i % 2 == 0:
        # raw frames would be ~2.5 GB per method: keep them on disk
        (frame_dir / f"{i // 2:05d}.jpg").write_bytes(_jpeg(env.render()))
        frames.append(i // 2)
  env.close()
  out = {k: np.asarray(v) for k, v in rec.items()}
  # continuous rating (PANDORA: DM-J10422P 400 peak / 100 cont, DM-J10010L 120 / 40)
  if robot.startswith("pandora"):  # arms (<= 27 Nm): no continuous rating known -> limit
    cont = np.where(lim >= 399, lim / 4, np.where(lim >= 119, lim / 3, lim))
  else:
    cont = lim
  out["arm_mask"], out["tau_lim"], out["tau_cont"] = arm, lim, cont
  out["joint_names"] = np.array(ent.joint_names)
  return out, frames, 1.0 / env.step_dt


ROBOT_DESC = {
  "bhl": "BHL 기본 팔(짧은 전완), kp 10 / 4 Nm",
  "v1arm": "실제 제어 모델 v1arm(DexHand 전완, 손목 고정), 팔 실물 튜닝 게인(어깨 27 Nm·팔꿈치 18 Nm)",
  "v1arm_wrist": "실제 제어 모델 v1arm(DexHand 전완 + 손목 3축), 팔 실물 튜닝 게인",
  "v1arm_wrist_strong": "v1arm + 손목 3축, 다리 토크 2배(시뮬레이션 전용)",
  "pandora_arm": "PANDORA S1 다리·허리 + 우리 휴머노이드 상체(BHL v1arm 몸통·양팔, 실물 튜닝 게인), 상체 총 20 kg, 112 kg",
  "pandora": "PANDORA S1 112 kg(다리 + 허리 3축 + 상체 20 kg 박스, 무릎·발목 폐루프), 모터 순간 최대 토크",
}
REC = ("q", "q_ref", "hand", "hand_ref", "tau", "act", "root", "root_ref", "tilt")
# full base pose for offline rendering (tools/render_cad.py); not needed by the metrics
REC_POSE = ("quat", "quat_ref")


def metrics(r, dt):
  arm = r["arm_mask"].astype(bool)
  dq = np.abs(r["q"] - r["q_ref"])[:, arm].mean(1)
  he = np.linalg.norm(r["hand"] - r["hand_ref"], axis=-1)  # (T, 2)
  qdd = np.diff(r["q"][:, arm], 2, axis=0) / dt**2
  sat = np.abs(r["tau"]) >= 0.98 * r["tau_lim"]
  root = r["root"] - r["root_ref"]
  fallen = (np.abs(root[:, 2]) > 0.15) | (r["tilt"] > 45)
  return dict(
    all_err_mean_deg=float(np.degrees(np.abs(r["q"] - r["q_ref"]).mean())),
    root_err_mm=float(np.linalg.norm(root, axis=1).mean() * 1000),
    fallen_pct=float(fallen.mean() * 100),
    arm_err_mean_deg=float(np.degrees(dq.mean())),
    arm_err_p95_deg=float(np.degrees(np.percentile(dq, 95))),
    hand_err_mean_mm=float(he.mean() * 1000),
    hand_err_p95_mm=float(np.percentile(he.max(1), 95) * 1000),
    lost_pct=float((he.max(1) > 0.25).mean() * 100),
    arm_acc_mean=float(np.abs(qdd).mean()),
    action_rate=float(np.abs(np.diff(r["act"], axis=0)).mean()),
    torque_rms=float(np.sqrt((r["tau"][:, :arm.sum()] ** 2).mean())),
    torque_sat_pct=float(sat.any(1).mean() * 100),
    cont_over_pct=float((np.abs(r["tau"]) > r["tau_cont"]).any(1).mean() * 100),
  ), dq, he.max(1)


ROWS_FULL = [
  ("fallen_pct", "넘어짐 (높이 15 cm·기울기 45° 초과) [%]", "{:.1f}"),
  ("root_err_mm", "몸통(루트) 위치 오차 [mm]", "{:.0f}"),
  ("all_err_mean_deg", "전신 관절 오차 평균 [°]", "{:.1f}"),
]
ROWS = [
  ("arm_err_mean_deg", "팔 관절 오차 평균 [°]", "{:.1f}"),
  ("arm_err_p95_deg", "팔 관절 오차 p95 [°]", "{:.1f}"),
  ("hand_err_mean_mm", "손 위치 오차 평균 [mm]", "{:.0f}"),
  ("hand_err_p95_mm", "손 위치 오차 p95 [mm]", "{:.0f}"),
  ("lost_pct", "추종 상실 (손 > 25 cm) [%]", "{:.1f}"),
  ("arm_acc_mean", "팔 각가속도 평균 [rad/s²] (부드러움)", "{:.1f}"),
  ("action_rate", "행동 변화량 평균", "{:.3f}"),
  ("torque_rms", "팔 토크 RMS [Nm]", "{:.2f}"),
  ("torque_sat_pct", "토크 포화(한계 98%↑) 프레임 [%]", "{:.1f}"),
]
ROW_CONT = ("cont_over_pct", "연속 정격 토크 초과 프레임 [%]", "{:.1f}")
# PANDORA has no arms: the "arm" metrics are its 15 motor joints and the "hand"
# end effector is the top of the 20 kg payload box (upper body).
PANDORA_TERMS = (("팔 오차", "모터 오차"), ("  손 ", "  상체 "), ("팔 관절", "모터 관절"), ("팔 각가속도", "모터 관절 각가속도"),
                 ("팔 토크", "모터 토크"), ("손 위치", "상체 상단 위치"),
                 ("손 > 25 cm", "상체 상단 > 25 cm"))
TERMS: tuple = ()


def T(text: str) -> str:
  for a, b in TERMS:
    text = text.replace(a, b)
  return text


def label(img, text, sub, color):
  im = Image.fromarray(img)
  d = ImageDraw.Draw(im)
  d.rectangle([0, 0, W, 64], fill=(0, 0, 0))
  d.text((12, 6), text, font=ImageFont.truetype(FONT, 26), fill=color)
  d.text((12, 38), sub, font=ImageFont.truetype(FONT, 18), fill=(220, 220, 220))
  return np.asarray(im)


def make_video(out, frames, series, fps, n):
  """Compose the 3x2 grid at fps/2 (frames were rendered every 2nd step)."""
  vfps = fps / 2
  tmp = Path(tempfile.mkdtemp())
  writer = imageio.get_writer(tmp / "grid.mp4", fps=vfps, quality=7, macro_block_size=8)
  cam = imageio.get_reader(str(CAM_VIDEO))
  cam_fps = cam.get_meta_data()["fps"]
  cam_iter, cam_idx, cam_fr = iter(cam), -1, None
  x = np.arange(n) / fps
  fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
  for k, (dq, _) in series.items():
    ax.plot(x, np.degrees(dq), color=np.array(METHODS[k][1]) / 255, lw=0.8,
            label=METHODS[k][0])
  ax.set_xlim(0, x[-1]); ax.set_ylim(0, 40)
  ax.set_xlabel("시간 [s]"); ax.set_ylabel(T("팔 관절 평균 오차 [°]"))
  ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
  cursor = ax.axvline(0, color="k", lw=1)
  fig.tight_layout()
  for j in range(len(list(frames["pd"].glob("*.jpg")))):
    i = 2 * j
    t = i / fps
    want = int(round(t * cam_fps))
    while cam_idx < want:
      cam_fr = next(cam_iter, cam_fr)
      cam_idx += 1
    if cam_fr is not None:
      h, w = cam_fr.shape[:2]
      cw, ch = min(w, int(h * W / H)), min(h, int(w * H / W))  # centre crop to W:H
      crop = cam_fr[(h - ch) // 2:(h - ch) // 2 + ch, (w - cw) // 2:(w - cw) // 2 + cw]
      fr = np.asarray(Image.fromarray(crop).resize((W, H)))
    else:
      fr = np.zeros((H, W, 3), np.uint8)
    tiles = [label(fr, "볼류메트릭 캡처 (cam-011)", f"take2  {t:5.1f} s", (255, 255, 255))]
    for k in ("pd", "deepmimic", "amp", "beyondmimic"):
      dq, he = series[k]
      sub = T(f"팔 오차 {np.degrees(dq[min(i, n - 1)]):4.1f}°  손 {he[min(i, n - 1)] * 1000:4.0f} mm")
      col = METHODS[k][1] if k != "pd" else (255, 255, 255)
      tiles.append(label(_unjpeg((frames[k] / f"{j:05d}.jpg").read_bytes()), METHODS[k][0], sub + "  (반투명 = 레퍼런스)", col))
    if j % 2 == 0:
      cursor.set_xdata([t, t])
      ax.set_title(f"추종 오차 (t = {t:5.1f} s)", fontsize=11)
      fig.canvas.draw()
      plot = np.asarray(Image.fromarray(
        np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()).resize((W, H)))
    tiles.append(plot)
    writer.append_data(np.concatenate([np.concatenate(tiles[:3], 1),
                                       np.concatenate(tiles[3:], 1)], 0))
  writer.close()
  plt.close(fig)
  subprocess.run(["mv", str(tmp / "grid.mp4"), str(out / "compare_grid.mp4")], check=True)


def main(
  motion: Path = Path("~/humanoid_sim/motion_tracking/data/upper_take2.npz"),
  out: Path = Path("~/Desktop/모방학습_비교/2_mjlab_통일"),
  run_name: str | None = None,
  checkpoint_name: str | None = None,
  video: bool = False,
  methods: tuple[str, ...] = ("pd", "deepmimic", "amp", "beyondmimic"),
  device: str = "cuda:0",
  compose_only: bool = False,
  robot: str = "bhl",
  full: bool = False,
  payload: float | None = None,
) -> None:
  """payload: extra kg per hand for the unseen condition (default bhl 0.8, else 0.5)."""
  motion, out = motion.expanduser(), out.expanduser()
  if compose_only:
    return _compose_only(out, methods)
  global TERMS
  if robot == "pandora":
    TERMS = PANDORA_TERMS
    ROWS[:] = [(k, T(l), f) for k, l, f in ROWS] + [ROW_CONT]
  if payload is None:
    payload = {"bhl": 0.8, "pandora": 10.0}.get(robot, 0.5)
  pay_name = ("상체 무게 +%g kg" % payload if robot == "pandora" else
              ("DexHand 무게" if robot == "bhl" else "손에 든 물체") + f" +{payload} kg/손")
  out.mkdir(parents=True, exist_ok=True)
  results, series, frames, ckpts = {}, {}, {}, {}
  rolls = {}
  for cond, mass in (("nominal", 0.0), ("payload", payload)):
    results[cond] = {}
    for m in methods:
      ck = None if m == "pd" else checkpoint(
        latest_run(m, run_name, robot, full), checkpoint_name)
      ckpts[m] = str(ck)
      print(f"[{cond}] {m}: {ck}", flush=True)
      fd = out / "_frames" / m
      vid = video and cond == "nominal"
      if vid:
        fd.mkdir(parents=True, exist_ok=True)
      # one fresh process per rollout: env.close() does not give back the MuJoCo
      # Warp / renderer memory, and 8 rollouts in one process hit the OOM killer
      with mp.get_context("spawn").Pool(1) as pool:
        r, fr, fps = pool.apply(rollout, (m, motion, mass, ck, vid, device, fd, robot, full))
      met, dq, he = metrics(r, 1.0 / fps)
      results[cond][m] = met
      rolls.update({f"{cond}_{m}_{k}": v for k, v in r.items()})
      if cond == "nominal":
        series[m], frames[m] = (dq, he), fd
      print("   ", {k: round(v, 2) for k, v in met.items()}, flush=True)

  meta = dict(
    motion=str(motion), checkpoints=ckpts, fps=fps,
    robot=ROBOT_DESC[robot] + (" · 전신(부유 베이스)" if full else " · 상체(몸통 고정)"),
    payload=f"{pay_name} (학습에 없던 조건)",
  )
  (out / "metrics.json").write_text(
    json.dumps(dict(meta=meta, results=results), ensure_ascii=False, indent=2))
  md = [f"- {k}: {v}" for k, v in meta.items() if k != "checkpoints"]
  rows = (ROWS_FULL if full else []) + ROWS
  for cond, name in (("nominal", "기본 (학습 조건)"), ("payload", pay_name)):
    res = results[cond]
    md += ["", f"### {name}", "",
           "| 지표 | " + " | ".join(METHODS[m][0] for m in res) + " |",
           "|---|" + "---|" * len(res)]
    md += [f"| {t} | " + " | ".join(f.format(res[m][k]) for m in res) + " |"
           for k, t, f in rows]
  (out / "metrics.md").write_text("\n".join(md) + "\n")
  print("\n".join(md))
  np.savez_compressed(out / "rollouts.npz", **rolls)

  n = len(series["pd"][0])
  x = np.arange(n) / fps
  fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
  for m, (dq, he) in series.items():
    c = np.array(METHODS[m][1]) / 255
    axs[0].plot(x, np.degrees(dq), color=c, lw=0.8, label=METHODS[m][0])
    axs[1].plot(x, he * 1000, color=c, lw=0.8)
  axs[0].set_ylabel(T("팔 관절 평균 오차 [°]")); axs[1].set_ylabel(T("손 위치 최대 오차 [mm]"))
  axs[1].set_xlabel("시간 [s]"); axs[0].legend(ncol=4)
  axs[0].set_title(f"take2 전체 클립 추종 오차 — {meta['robot']}")
  for ax in axs:
    ax.grid(alpha=0.3)
  fig.tight_layout(); fig.savefig(out / "error_timeline.png", dpi=150); plt.close(fig)

  keys = [("arm_err_mean_deg", T("팔 관절 오차 평균 [°]")),
          ("hand_err_mean_mm", T("손 위치 오차 평균 [mm]")),
          ("arm_acc_mean", T("팔 각가속도 평균 [rad/s²]")),
          ("torque_sat_pct", "토크 포화 프레임 [%]")]
  if full:
    keys = [("fallen_pct", "넘어짐 [%]"), ("root_err_mm", "몸통 위치 오차 [mm]")] + keys
  fig, axs = plt.subplots(1, len(keys), figsize=(4.3 * len(keys), 4))
  ms = list(results["nominal"])
  xx = np.arange(len(ms))
  for ax, (k, t) in zip(axs, keys):
    for o, (cond, hatch, nm) in enumerate((("nominal", "", "기본"),
                                            ("payload", "//", pay_name))):
      v = [results[cond][m][k] for m in ms]
      b = ax.bar(xx + (o - 0.5) * 0.38, v, 0.38, hatch=hatch, label=nm,
                 color=[np.array(METHODS[m][1]) / 255 for m in ms],
                 edgecolor="k", linewidth=0.4)
      ax.bar_label(b, fmt="%.1f", fontsize=7)
    ax.set_xticks(xx, [METHODS[m][0].split(" ")[0] for m in ms], fontsize=9)
    ax.set_title(t)
  axs[0].legend(fontsize=8)
  fig.tight_layout(); fig.savefig(out / "metrics_bar.png", dpi=150); plt.close(fig)

  if video:
    # Frames are on disk under out/_frames; compose them in a fresh process
    # (this one holds CUDA / MuJoCo Warp, ~3-4 GB):  --compose-only --out <out>
    print("frames written; now run with --compose-only", flush=True)
  print("wrote", out)


def _compose_only(out: Path, methods) -> None:
  rolls = np.load(out / "rollouts.npz")
  fps = json.loads((out / "metrics.json").read_text())["meta"]["fps"]
  series, frames = {}, {}
  for m in methods:
    r = {k: rolls[f"nominal_{m}_{k}"] for k in REC + ("arm_mask", "tau_lim", "tau_cont")}
    _, dq, he = metrics(r, 1.0 / fps)
    series[m], frames[m] = (dq, he), out / "_frames" / m
  make_video(out, frames, series, fps, len(series["pd"][0]))


if __name__ == "__main__":
  tyro.cli(main)
