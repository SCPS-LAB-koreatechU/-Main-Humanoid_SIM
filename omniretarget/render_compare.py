"""Side-by-side video: scaled human skeleton | baseline robot | OmniRetarget robot.

  MUJOCO_GL=egl python3 render_compare.py --human ~/volumetric_retarget/out/take2_tri_world.npz \
      base=~/volumetric_retarget/out/take2_pandora_v1arm.npz omni=out/take2_omni.npz -o out/compare.mp4
"""
import argparse
import os
import subprocess

import mujoco
import numpy as np

from evaluate import to_model_q
from retarget_omni import compute_stance, load_model
from smplx_joints import J

BONES = [('pelvis', 'L_hip'), ('pelvis', 'R_hip'), ('L_hip', 'L_knee'), ('L_knee', 'L_ankle'),
         ('R_hip', 'R_knee'), ('R_knee', 'R_ankle'), ('L_ankle', 'L_heel'), ('L_ankle', 'L_bigtoe'),
         ('R_ankle', 'R_heel'), ('R_ankle', 'R_bigtoe'), ('pelvis', 'spine3'), ('spine3', 'neck'),
         ('neck', 'head'), ('neck', 'L_shoulder'), ('neck', 'R_shoulder'), ('L_shoulder', 'L_elbow'),
         ('L_elbow', 'L_wrist'), ('R_shoulder', 'R_elbow'), ('R_elbow', 'R_wrist')]


def add_capsule(scn, a, b, r, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                        np.array(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, r, np.asarray(a, float), np.asarray(b, float))
    scn.ngeom += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clips', nargs='+'); ap.add_argument('--human', required=True)
    ap.add_argument('-o', '--out', default='out/compare.mp4')
    ap.add_argument('--scale', type=float, default=0.0, help='human scale (0: from first clip s_leg)')
    ap.add_argument('--step', type=int, default=2); ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=-1)
    ap.add_argument('--w', type=int, default=480); ap.add_argument('--h', type=int, default=540)
    a = ap.parse_args()
    H = np.load(os.path.expanduser(a.human)); fps = float(H['fps']); joints = H['joints']
    stance = compute_stance(joints, fps)
    m = load_model()
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, a.w)
    m.vis.global_.offheight = max(m.vis.global_.offheight, a.h)
    clips = []
    for c in a.clips:
        lab, p = c.split('=', 1)
        Z = np.load(os.path.expanduser(p), allow_pickle=True)
        clips.append((lab, to_model_q(m, Z)))
        if not a.scale and 's_leg' in Z.files and lab != 'base':
            a.scale = float(Z['s_leg'])
    s = a.scale or 1.0
    end = len(joints) if a.end < 0 else a.end
    R = mujoco.Renderer(m, a.h, a.w)
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 3.2, -12, 150
    opt = mujoco.MjvOption()
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                           '-s', f'{a.w * (len(clips) + 1)}x{a.h}', '-r', str(fps / a.step), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23', a.out],
                          stdin=subprocess.PIPE)
    for t in range(a.start, end, a.step):
        panels = []
        j = s * joints[t]
        center = clips[-1][1][t, :3].copy(); center[2] = 0.8
        # human panel (robot hidden: draw only skeleton, place camera at pelvis)
        d.qpos[:] = clips[-1][1][t]; d.qpos[2] = -10; mujoco.mj_forward(m, d)
        cam.lookat[:] = [j[J['pelvis'], 0], j[J['pelvis'], 1], 0.8]
        R.update_scene(d, cam, opt)
        for b0, b1 in BONES:
            add_capsule(R.scene, j[J[b0]], j[J[b1]], 0.025, (0.9, 0.5, 0.2, 1))
        for k, S in enumerate('LR'):
            if stance[t, k]:
                add_capsule(R.scene, j[J[S + '_heel']], j[J[S + '_bigtoe']], 0.035, (0.1, 0.9, 0.1, 1))
        panels.append(R.render().copy())
        for lab, Q in clips:
            d.qpos[:] = Q[t]; mujoco.mj_forward(m, d)
            cam.lookat[:] = center if lab != 'base' else [Q[t, 0], Q[t, 1], 0.8]
            R.update_scene(d, cam, opt)
            for k in range(2):  # stance marker under the robot foot
                if stance[t, k]:
                    g = m.geom(f'{"LR"[k]}_foot_collision').id
                    p = d.geom_xpos[g].copy(); p[2] = 0.002
                    add_capsule(R.scene, p - [0.05, 0, 0], p + [0.05, 0, 0], 0.02, (0.1, 0.9, 0.1, 1))
            panels.append(R.render().copy())
        frame = np.concatenate(panels, 1)
        ff.stdin.write(frame.tobytes())
    ff.stdin.close(); ff.wait()
    print('wrote', a.out, 'panels: human |', ' | '.join(l for l, _ in clips))


if __name__ == '__main__':
    main()
