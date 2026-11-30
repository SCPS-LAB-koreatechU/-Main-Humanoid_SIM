"""Render source URDF CAD meshes (merged per link) on the pandora_s1.xml kinematic tree next to the sim models.
  MUJOCO_GL=egl python3 render_urdf_vs_model.py [combined.xml]"""
import sys, time, numpy as np, mujoco, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Rot
from PIL import Image, ImageDraw, ImageFont
U = '/home/scps-ubuntu1/Downloads/URDF_1/URDF/'
SIM = '/home/scps-ubuntu1/humanoid_sim/pandora_s1/pandora_s1.xml'
t0 = time.time()
root = ET.parse(U + 'pandora_s1_full_mechanism_20kg.urdf').getroot()
def load_obj(p):
    V, F = [], []
    for l in open(p):
        if l.startswith('v '): V.append(l.split()[1:4])
        elif l.startswith('f '):
            idx = [int(x.split('/')[0]) for x in l.split()[1:]]
            F += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]
    return np.array(V, float), np.array(F, int) - 1
sp = mujoco.MjSpec.from_file(SIM)
sp.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
for g in sp.geoms:  # sim collision primitives: translucent red overlay in group 3
    g.group = 3; g.rgba = [1, 0.15, 0.1, 0.45]
nv = 0
for L in root.findall('link'):
    Vs, Fs, off = [], [], 0
    for v in L.findall('visual'):
        mesh = v.find('geometry/mesh'); o = v.find('origin')
        if mesh is None: continue
        xyz = np.array((o.get('xyz') if o is not None else '0 0 0').split(), float)
        rpy = np.array((o.get('rpy') if o is not None else '0 0 0').split(), float)
        V, F = load_obj(U + mesh.get('filename'))
        V = Rot.from_euler('xyz', rpy).apply(V * np.array((mesh.get('scale') or '1 1 1').split(), float)) + xyz
        # vertex-clustering decimation on a 3 mm grid (CAD meshes are ~470 MB in total)
        key = np.round(V / 0.003).astype(np.int64)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1); V = V[first]; F = inv[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        if len(F) == 0: continue
        Vs.append(V); Fs.append(F + off); off += len(V)
    if not Vs: continue
    V, F = np.concatenate(Vs), np.concatenate(Fs); nv += len(V)
    name = L.get('name'); body = sp.body(name)
    if body is None:  # W_FIXED is fused? attach to parent with fixed transform
        print('missing body', name); continue
    sp.add_mesh(name=f'cad_{name}', uservert=V.flatten(), userface=F.flatten(), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'cad_{name}', contype=0, conaffinity=0, group=1,
                  density=0, rgba=[0.75, 0.75, 0.78, 1])
print('verts', nv, 'parse', round(time.time() - t0, 1), 's')
mc = sp.compile(); print('compiled', round(time.time() - t0, 1), 's')

import sys
sys.path.insert(0, '.')
from scipy.optimize import least_squares
m = mc; d = mujoco.MjData(m)
qa = lambda n: m.jnt_qposadr[m.joint(n).id]
def loops():
    r = []
    for e in range(m.neq):
        b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
        r.append(d.xpos[b1] + d.xmat[b1].reshape(3,3) @ m.eq_data[e,:3] - d.xpos[b2] - d.xmat[b2].reshape(3,3) @ m.eq_data[e,3:6])
    return np.concatenate(r)
def pose(knee, hip, ankle):
    fixed = {}
    for s in 'LR':
        fixed.update({f'PEL19_{s}_crank_joint': knee, f'PEL19_{s}_knee_joint': knee, f'PEL19_{s}_J1_joint': hip,
                      f'PEL19_{s}_ankle_pitch_joint': ankle, f'PEL19_{s}_ankle_roll_joint': 0})
    free = [qa(m.joint(j).name) for j in range(m.njnt) if m.jnt_type[j] == 3 and m.joint(j).name not in fixed
            and any(k in m.joint(j).name for k in ('link', 'drive', 'passive_ball'))]
    q0 = m.qpos0.copy()
    for k, v in fixed.items(): q0[qa(k)] = v
    def f(x):
        d.qpos[:] = q0; d.qpos[free] = x; mujoco.mj_kinematics(m, d); return loops()
    q0[free] = least_squares(f, q0[free]).x
    d.qpos[:] = q0; mujoco.mj_forward(m, d)
    print(f'pose knee {np.degrees(knee):.0f}: loop residual {1000*np.abs(loops()).max():.2f} mm')
W, H = 620, 760
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 22)
r = mujoco.Renderer(m, H, W); tiles = []
for (knee, hip, ank, lab) in [(0.0, 0.0, 0.0, '기본 자세'), (np.radians(90), np.radians(-45), np.radians(-25), '무릎 90°')]:
    pose(knee, hip, ank)
    for az, el, name in [(90, -5, '정면'), (0, -5, '옆면')]:
        cam = mujoco.MjvCamera(); cam.lookat[:] = [0, -0.1, 0.2]; cam.distance = 2.6; cam.azimuth = az; cam.elevation = el
        opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, 1, 1, 1, 0, 0]
        r.update_scene(d, cam, opt); img = Image.fromarray(r.render())
        ImageDraw.Draw(img).text((10, 8), f'{lab} · {name}  (회색 CAD / 빨강 시뮬 충돌형상)', font=font, fill=(255, 255, 0))
        tiles.append(np.array(img))
Image.fromarray(np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)).save('urdf_overlay.png'); print('saved')
