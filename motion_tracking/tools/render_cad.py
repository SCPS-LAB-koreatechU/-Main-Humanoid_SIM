"""Offline CAD rendering of eval_imitation rollouts (PANDORA + v1arm whole body).

mjlab cannot load the 4.5 M-face CAD visuals on this PC (out of memory), so the eval
runs without --video, records the base pose ("quat", "quat_ref") and joint positions,
and this script replays them in plain MuJoCo with omniretarget/models/pandora_v1arm_cad.xml:
robot opaque, reference translucent. Frames go to <out>/_frames/<method>/%05d.jpg
(every 2nd step, as eval_imitation --video), then eval_imitation --compose-only builds
compare_grid.mp4.

  MUJOCO_GL=egl python3 tools/render_cad.py --out ~/Desktop/모방학습_비교/12_... [--methods pd deepmimic amp beyondmimic]
"""
import argparse
import io
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "omniretarget/models/pandora_v1arm_cad.xml"
W, H = 640, 480  # same tile size as eval_imitation (W, H)
COPY = ("type", "dataid", "objtype", "objid", "category", "matid", "texcoord", "segid",
        "size", "pos", "mat", "rgba", "emission", "specular", "shininess", "reflectance")


def set_pose(m, d, adr, root, quat, q):
  d.qpos[:] = m.qpos0
  d.qpos[:3] = root; d.qpos[3:7] = quat
  d.qpos[adr] = q
  mujoco.mj_kinematics(m, d)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--out", required=True)
  ap.add_argument("--methods", nargs="+", default=["pd", "deepmimic", "amp", "beyondmimic"])
  ap.add_argument("--cond", default="nominal")
  ap.add_argument("--step", type=int, default=2)
  ap.add_argument("--ghost-alpha", type=float, default=0.28)
  a = ap.parse_args()
  out = Path(a.out).expanduser()
  R = np.load(out / "rollouts.npz")
  m = mujoco.MjModel.from_xml_path(str(MODEL))
  m.vis.global_.offwidth, m.vis.global_.offheight = W, H
  m.vis.headlight.ambient[:] = [0.35] * 3; m.vis.headlight.diffuse[:] = [0.6] * 3
  floor_spec = None  # the exported MJCF has no floor: draw one as a plane geom per frame
  d, dr = mujoco.MjData(m), mujoco.MjData(m)
  ren = mujoco.Renderer(m, H, W)
  opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
  ghost = mujoco.MjvScene(m, maxgeom=20000)
  cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 3.4, 160.0, -8.0
  for meth in a.methods:
    k = f"{a.cond}_{meth}_"
    names = [str(n) for n in R[k + "joint_names"]]
    adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in names])
    q, qr = R[k + "q"], R[k + "q_ref"]
    root, rref, quat, qref = R[k + "root"], R[k + "root_ref"], R[k + "quat"], R[k + "quat_ref"]
    fd = out / "_frames" / meth; fd.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(q), a.step):
      set_pose(m, dr, adr, rref[i], qref[i], qr[i])
      set_pose(m, d, adr, root[i], quat[i], q[i])
      cam.lookat[:] = [root[i, 0], root[i, 1], 0.8]
      mujoco.mjv_updateScene(m, dr, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, ghost)
      ren.update_scene(d, cam, opt)
      sc = ren.scene
      # floor
      if sc.ngeom < sc.maxgeom:
        g = sc.geoms[sc.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_PLANE, np.array([6.0, 6.0, 0.1]),
                            np.zeros(3), np.eye(3).ravel(), np.array([0.22, 0.32, 0.45, 1], np.float32))
        sc.ngeom += 1
      for j in range(ghost.ngeom):  # reference, translucent
        if sc.ngeom >= sc.maxgeom:
          break
        src, dst = ghost.geoms[j], sc.geoms[sc.ngeom]
        mujoco.mjv_initGeom(dst, int(src.type), np.asarray(src.size, np.float64), np.asarray(src.pos, np.float64),
                            np.asarray(src.mat, np.float64).ravel(), np.asarray(src.rgba, np.float32))  # clears label etc.
        for f in COPY:
          setattr(dst, f, getattr(src, f))
        dst.rgba = np.array([0.55, 0.75, 1.0, a.ghost_alpha], np.float32)
        sc.ngeom += 1
      img = Image.fromarray(ren.render())
      buf = io.BytesIO(); img.save(buf, format="JPEG", quality=88)
      (fd / f"{i // a.step:05d}.jpg").write_bytes(buf.getvalue())
    print(meth, "frames", len(range(0, len(q), a.step)), "->", fd, flush=True)
  # EGL teardown of the extra MjvScene segfaults at interpreter exit: leave directly
  sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
  main()
