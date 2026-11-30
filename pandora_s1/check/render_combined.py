import sys, numpy as np, mujoco
from PIL import Image
m = mujoco.MjModel.from_xml_path(sys.argv[1]); d = mujoco.MjData(m)
d.qpos[2] = 0.92; mujoco.mj_forward(m, d)
W, H = 600, 700; m.vis.global_.offwidth, m.vis.global_.offheight = W, H
r = mujoco.Renderer(m, H, W); tiles = []
groups = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1, 1, 1, 0, 0, 0]
for az in (90, 0, 135):
    cam = mujoco.MjvCamera(); cam.lookat[:] = [0, 0, float(sys.argv[4]) if len(sys.argv) > 4 else 1.25]; cam.distance = float(sys.argv[5]) if len(sys.argv) > 5 else 1.4
    cam.azimuth = az; cam.elevation = -10
    opt = mujoco.MjvOption(); opt.geomgroup[:] = groups
    r.update_scene(d, cam, opt); tiles.append(r.render())
Image.fromarray(np.concatenate(tiles, 1)).save(sys.argv[2])
