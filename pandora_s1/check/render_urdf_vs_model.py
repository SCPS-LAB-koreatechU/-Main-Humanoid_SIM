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
for g in sp.geoms:  # hide sim primitives in the CAD view
    g.group = 3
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
ms = mujoco.MjModel.from_xml_path(SIM)
models = [('URDF CAD 메시', mc, [1, 0, 0]), ('시뮬레이션 pandora_s1.xml', ms, [1, 1, 1])]
if len(sys.argv) > 1:
    models.append(('결합 pandora_v1arm', mujoco.MjModel.from_xml_path(sys.argv[1]), [1, 1, 1]))
W, H = 560, 720
font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 22)
rows = []
for az, el, name in [(90, -5, '정면'), (0, -5, '옆면'), (135, -20, '사선')]:
    tiles = []
    for lab, m, grp in models:
        m.vis.global_.offwidth, m.vis.global_.offheight = max(W, m.vis.global_.offwidth), max(H, m.vis.global_.offheight)
        d = mujoco.MjData(m); mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, H, W); cam = mujoco.MjvCamera()
        cam.lookat[:] = [0, -0.1, 0.25]; cam.distance = 2.4; cam.azimuth = az; cam.elevation = el
        opt = mujoco.MjvOption(); opt.geomgroup[:] = [1, grp[0], 1 if grp[1] else 0, 0, 0, 0] if lab.startswith('URDF') else [1, 1, 1, 0, 0, 0]
        r.update_scene(d, cam, opt); img = Image.fromarray(r.render())
        ImageDraw.Draw(img).text((10, 8), f'{lab} · {name}', font=font, fill=(255, 255, 0))
        tiles.append(np.array(img)); r.close()
    rows.append(np.concatenate(tiles, 1))
Image.fromarray(np.concatenate(rows, 0)).save('urdf_vs_model.png'); print('saved', round(time.time() - t0, 1), 's')
