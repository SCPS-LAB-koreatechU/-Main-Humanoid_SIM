"""Original vs decimated CAD of one link, rendered close up."""
import sys, numpy as np, mujoco, xml.etree.ElementTree as ET, fast_simplification
from scipy.spatial.transform import Rotation as Rot
from PIL import Image, ImageDraw, ImageFont
U = '/home/scps-ubuntu1/Downloads/URDF_1/URDF/'; LINK = sys.argv[1] if len(sys.argv) > 1 else 'PEL19_L_knee'
def load_obj(p):
    V, F = [], []
    for l in open(p):
        if l.startswith('v '): V.append(l.split()[1:4])
        elif l.startswith('f '):
            i = [int(x.split('/')[0]) for x in l.split()[1:]]; F += [[i[0], i[k], i[k+1]] for k in range(1, len(i)-1)]
    return np.array(V, float), np.array(F, int) - 1
L = [l for l in ET.parse(U + 'pandora_s1_full_mechanism_20kg.urdf').getroot().findall('link') if l.get('name') == LINK][0]
parts = []
for v in L.findall('visual'):
    m = v.find('geometry/mesh')
    if m is None: continue
    o = v.find('origin'); V, F = load_obj(U + m.get('filename'))
    if o is None: o = ET.Element('origin')
    V = Rot.from_euler('xyz', np.array(o.get('rpy', '0 0 0').split(), float)).apply(V) + np.array(o.get('xyz', '0 0 0').split(), float)
    parts.append((V, F))
def weld(V, F, tol=1e-5):
    _, first, inv = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    F = inv.reshape(-1)[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F
def perpart(keep, cap, floor, do_weld=True):
    out = []
    for V, F in parts:
        if do_weld: V, F = weld(V, F)
        if len(F) > floor:
            V, F = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=int(np.clip(len(F) * keep, floor, cap)))
        out.append((V, F))
    return out
variants = [('원본', parts), ('지금(링크 통째 15k)', None), ('부품별 12% (상한 없음)', perpart(0.12, 10**9, 300)), ('부품별 25% (상한 없음)', perpart(0.25, 10**9, 300))]
spec = mujoco.MjSpec(); spec.visual.global_.offwidth = 2000; spec.visual.global_.offheight = 1000
for k, (lab, ps) in enumerate(variants):
    b = spec.worldbody.add_body(pos=[0.35 * k, 0, 0])
    if ps is None:
        spec.add_mesh(name='cur', file=f'/home/scps-ubuntu1/humanoid_sim/motion_tracking/src/bhl_mjlab/robots/pandora_s1/meshes_cad/{LINK}.stl')
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname='cur', rgba=[.62, .64, .68, 1]); continue
    for j, (V, F) in enumerate(ps):
        if len(F) == 0: continue
        spec.add_mesh(name=f'm{k}_{j}', uservert=V.flatten(), userface=F.flatten())
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'm{k}_{j}', rgba=[.62, .64, .68, 1])
    print(lab, 'faces', sum(len(F) for _, F in ps))
spec.worldbody.add_light(pos=[0.4, -1, 1], dir=[0, 1, -1]); m = spec.compile(); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, 700, 1900); cam = mujoco.MjvCamera(); cam.lookat[:] = [0.52, 0, -0.2]; cam.distance = 1.6; cam.azimuth = 60; cam.elevation = -15
r.update_scene(d, cam); im = Image.fromarray(r.render()); dr = ImageDraw.Draw(im)
font = ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 26)
for k, (lab, _) in enumerate(variants): dr.text((60 + 470 * k, 10), lab, font=font, fill=(255, 255, 0))
im.save(f'quality_{LINK}.png')
