"""Whole-body URDF: PANDORA S1 legs + 3-axis waist (serial approximation) + BHL v1arm upper body.

Sources
  legs/waist  robots/pandora_s1/train/pandora_s1_train.urdf  (knee / ankle pitch / ankle roll driven
              directly, crank/link/drive/rod masses lumped into J3 / knee, total 112.00 kg)
  CAD visual  ~/Downloads/URDF_1/URDF/pandora_s1_full_mechanism_20kg.urdf (2457 OBJ, 11.3 M faces)
  upper body  ~/Desktop/BHL_upper_body_urdf_20261130/berkeley_humanoid_lite_v1arm.urdf
              (= ~/teleop berkeley_humanoid_lite_description working copy, 48 joints, 16 mimic)

What it does
  - removes the 20 kg payload box, mounts the v1arm torso ("base" -> "upper_torso") on W_YAW the
    same way as the mjlab pandora_v1arm model: torso origin at W_YAW + (0, 0, 0.007 - 0.59),
    rotated -90 deg about z (BHL forward +x -> PANDORA forward -y)
  - upper body total mass = UPPER_KG (arms as modelled, torso mass scaled, inertia scaled alike)
  - PANDORA visuals = CAD parts, each welded (10 um) and decimated on its own (quadric), written as
    binary STL split at 200 k faces (MuJoCo STL limit). Lumped links (crank, link, ankle drives,
    rods) are drawn on their parent at the zero pose (they do not move with the knee/ankle).
  - torso visual without the old BHL hip motors (torso_visual_nohip.stl), hand-cover meshes
    renamed (Isaac importer rejects '-'), zero inertia diagonals -> 1e-8, links without
    <inertial> and the 1e-9 kg imu frame
    -> 1 g (PhysX would add 1 kg each / jitters on 1e-9 kg), bogus axis/limit on fixed joints removed

  python3 build_full_urdf.py [--keep 0.12] [--keep-big 0.3] [--upper-kg 10.0] [--skip-cad]
"""
import argparse
import json
import math
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # robots/pandora_v1arm
HS = ROOT.parents[1]                                 # ~/humanoid_sim
LEGS = HS / 'robots/pandora_s1/train/pandora_s1_train.urdf'
CAD_SRC = Path.home() / 'Downloads/URDF_1/URDF'
UPPER = Path.home() / 'Desktop/BHL_upper_body_urdf_20261130'
UPPER_URDF = UPPER / 'berkeley_humanoid_lite_v1arm.urdf'
TORSO_NOHIP = HS / 'motion_tracking/src/bhl_mjlab/robots/pandora_v1arm/meshes/torso_visual_nohip.stl'
OUT_URDF = ROOT / 'pandora_v1arm.urdf'
MESH = ROOT / 'meshes'

MOUNT_XYZ = (0.0, 0.0, 0.007 - 0.59)
MOUNT_RPY = (0.0, 0.0, -math.pi / 2)
BOX, BOX_JOINT = 'upper_payload_20kg', 'upper_payload_mount'
# lumped in the train model: drawn on this parent link
LUMP = {f'PEL19_{s}_{p}': f'PEL19_{s}_{q}' for s in 'LR' for p, q in (
    ('crank', 'J3'), ('link', 'J3'), ('ankle_drive_A', 'knee'), ('ankle_drive_B', 'knee'),
    ('ankle_rod_A', 'knee'), ('ankle_rod_B', 'knee'))}
BIG = {'base_link', 'PEL19_L_J1', 'PEL19_R_J1', 'W_FIXED', 'W_ROLL', 'W_PITCH', 'W_YAW'}
UPPER_RENAME = {'base': 'upper_torso', 'imu': 'upper_imu', 'imu_2': 'upper_imu_mount'}
UPPER_JOINT_RENAME = {'imu': 'upper_imu_mount_joint', 'imu_frame': 'upper_imu_joint'}
STL_MAX = 200_000
MIN_FRAME_KG = 1e-3
PANDORA_RGBA = '0.30 0.31 0.33 1'
UPPER_RGBA = '0.55 0.58 0.56 1'


def f(v):
    return ' '.join(f'{x:.9g}' for x in v)


def vec(s, d='0 0 0'):
    return np.array((s or d).split(), float)


# ---------------------------------------------------------------- CAD meshes (PANDORA)
def load_obj(p):
    V, F = [], []
    with open(p) as fh:
        for line in fh:
            if line.startswith('v '):
                V.append(line.split()[1:4])
            elif line.startswith('f '):
                i = [int(x.split('/')[0]) for x in line.split()[1:]]
                F += [(i[0], i[k], i[k + 1]) for k in range(1, len(i) - 1)]
    return np.asarray(V, np.float64), np.asarray(F, np.int64) - 1


def weld(V, F, tol=1e-5):
    _, first, inv = np.unique(np.round(V / tol).astype(np.int64), axis=0,
                              return_index=True, return_inverse=True)
    F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F


def _simplify(V, F, keep, floor):
    import fast_simplification
    if len(F) <= floor:
        return V, F
    V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32),
                                          target_count=max(floor, int(len(F) * keep)))
    return (V2, F2) if len(F2) else (V, F)


def decimate(V, F, keep, floor):
    """Weld, then quadric-decimate the whole CAD file. Motor files (~500 solids, many screw
    holes) stall at ~24 % whatever the target; per-solid decimation and pyfqmr without border
    preservation stalled at the same point (checked 2026-12-02)."""
    V, F = weld(V, F)
    return _simplify(V, F, keep, floor)


def write_stl(p, V, F):
    tri = V[F].astype('<f4')
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec['n'], rec['v'] = n, tri
    with open(p, 'wb') as fh:
        fh.write(b'\0' * 80 + struct.pack('<I', len(F)))
        fh.write(rec.tobytes())


def build_cad(keep, keep_big, floor):
    """-> {train link: [stl files relative to ROOT]}"""
    src = ET.parse(CAD_SRC / 'pandora_s1_full_mechanism_20kg.urdf').getroot()
    parent = {j.find('child').get('link'): (j.find('parent').get('link'), vec(j.find('origin').get('xyz')))
              for j in src.findall('joint')}

    def offset(link, target):  # zero-pose translation of `link` frame in `target` frame
        o = np.zeros(3)
        while link != target:
            link, xyz = parent[link][0], o + parent[link][1]
            o = xyz
        return o

    out = MESH / 'pandora'
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    acc, tot0, tot = {}, 0, 0
    for L in src.findall('link'):
        name = L.get('name')
        tgt = LUMP.get(name, name)
        sh = offset(name, tgt) if tgt != name else np.zeros(3)
        for v in L.findall('visual'):
            mesh = v.find('geometry/mesh')
            if mesh is None:
                continue
            o = v.find('origin')
            assert o is None or not vec(o.get('rpy')).any(), 'visual rpy not handled'
            xyz = vec(o.get('xyz')) if o is not None else np.zeros(3)
            V, F = load_obj(CAD_SRC / mesh.get('filename')); tot0 += len(F)
            V = V * vec(mesh.get('scale'), '1 1 1') + xyz + sh
            V, F = decimate(V, F, keep_big if tgt in BIG else keep, floor)
            if len(F):
                acc.setdefault(tgt, []).append((V, F))
    files = {}
    for tgt, parts in acc.items():
        chunks, cur, n = [], [], 0          # split by part so no chunk passes STL_MAX
        for V, F in parts:
            if cur and n + len(F) > STL_MAX:
                chunks.append(cur); cur, n = [], 0
            cur.append((V, F)); n += len(F)
        chunks.append(cur)
        for k, ch in enumerate(chunks):
            off, Vs, Fs = 0, [], []
            for V, F in ch:
                Vs.append(V); Fs.append(F + off); off += len(V)
            V, F = np.concatenate(Vs), np.concatenate(Fs)
            if len(F) > STL_MAX:             # a single huge part: plain face split
                for a in range(0, len(F), STL_MAX):
                    p = out / f'{tgt}_{k}_{a // STL_MAX}.stl'; write_stl(p, V, F[a:a + STL_MAX])
                    files.setdefault(tgt, []).append(p.relative_to(ROOT).as_posix())
            else:
                p = out / f'{tgt}_{k}.stl'; write_stl(p, V, F)
                files.setdefault(tgt, []).append(p.relative_to(ROOT).as_posix())
            tot += len(F)
    (out / 'files.json').write_text(json.dumps(files, indent=1))
    print(f'PANDORA CAD faces {tot0} -> {tot} ({100 * tot / tot0:.1f} %), files {sum(map(len, files.values()))}')
    return files


def existing_cad():
    return json.loads((MESH / 'pandora' / 'files.json').read_text())


# ---------------------------------------------------------------- URDF assembly
def fix_inertial(link):
    i = link.find('inertial')
    if i is None:
        i = ET.SubElement(link, 'inertial')
        ET.SubElement(i, 'origin', xyz='0 0 0', rpy='0 0 0')
        ET.SubElement(i, 'mass', value=f'{MIN_FRAME_KG:g}')
        ET.SubElement(i, 'inertia', ixx='1e-10', ixy='0', ixz='0', iyy='1e-10', iyz='0', izz='1e-10')
        return 'added'
    I = i.find('inertia'); fixed = None
    for k in ('ixx', 'iyy', 'izz'):
        if float(I.get(k)) <= 0:
            I.set(k, '1e-08'); fixed = 'diag'
    g = lambda k: float(I.get(k))
    M = np.array([[g('ixx'), g('ixy'), g('ixz')], [g('ixy'), g('iyy'), g('iyz')], [g('ixz'), g('iyz'), g('izz')]])
    e, Q = np.linalg.eigh(M)            # ascending principal moments
    e = np.maximum(e, 1e-10)
    if e[0] + e[1] < e[2] * 1.0001:      # rounded source values break A + B >= C (MuJoCo / PhysX reject)
        d = (e[2] * 1.001 - e[0] - e[1]) / 2
        e[0] += d; e[1] += d
        M = Q @ np.diag(e) @ Q.T
        for k, v in zip(('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz'),
                        (M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2])):
            I.set(k, f'{v:.6g}')
        fixed = 'triangle'
    return fixed


def subtree_mass(links, joints, root):
    kids = {}
    for j in joints:
        kids.setdefault(j.find('parent').get('link'), []).append(j.find('child').get('link'))
    m, st = 0.0, [root]
    while st:
        n = st.pop()
        i = links[n].find('inertial')
        m += float(i.find('mass').get('value')) if i is not None else 0.0
        st += kids.get(n, [])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--keep', type=float, default=0.12, help='CAD face ratio kept per part')
    ap.add_argument('--keep-big', type=float, default=0.3, help='ratio for pelvis / J1 / waist links')
    ap.add_argument('--floor', type=int, default=300, help='parts under this many faces are kept')
    ap.add_argument('--upper-kg', type=float, default=10.0)
    ap.add_argument('--skip-cad', action='store_true', help='reuse meshes/pandora/*.stl')
    a = ap.parse_args()

    cad = existing_cad() if a.skip_cad else build_cad(a.keep, a.keep_big, a.floor)

    legs = ET.parse(LEGS).getroot()
    up = ET.parse(UPPER_URDF).getroot()
    robot = ET.Element('robot', name='pandora_v1arm')
    robot.append(ET.Comment(' GENERATED by robots/pandora_v1arm/tools/build_full_urdf.py - do not edit by hand. '))
    robot.append(ET.Comment(' PANDORA S1 legs + waist (serial approximation of the knee four-bar and ankle rods) '
                            f'+ BHL v1arm upper body ({a.upper_kg:g} kg). Robot forward = -y of base_link. '))
    # MuJoCo reads this (keep visuals, keep mesh paths); ROS / Isaac ignore it
    ET.SubElement(ET.SubElement(robot, 'mujoco'), 'compiler', discardvisual='false', strippath='false', fusestatic='false')
    for mat, rgba in (('pandora_cad', PANDORA_RGBA), ('upper_body', UPPER_RGBA)):
        ET.SubElement(ET.SubElement(robot, 'material', name=mat), 'color', rgba=rgba)

    # legs / waist
    for el in legs:
        if el.tag == 'link' and el.get('name') == BOX:
            continue
        if el.tag == 'joint' and el.get('name') == BOX_JOINT:
            continue
        if el.tag == 'material':
            continue
        if el.tag == 'link':
            for v in el.findall('visual'):
                el.remove(v)
            for k, rel in enumerate(cad.get(el.get('name'), [])):
                v = ET.Element('visual', name=f"{el.get('name')}_visual_{k}")
                ET.SubElement(v, 'origin', xyz='0 0 0', rpy='0 0 0')
                ET.SubElement(ET.SubElement(v, 'geometry'), 'mesh', filename=rel)
                ET.SubElement(v, 'material', name='pandora_cad')
                el.insert(1 + k, v)
            fix_inertial(el)
        robot.append(el)

    # upper body
    mdst = MESH / 'v1arm'
    shutil.rmtree(mdst, ignore_errors=True)
    links = {l.get('name'): l for l in up.findall('link')}
    joints = up.findall('joint')
    arm_kg = sum(subtree_mass(links, joints, f'arm_{s}_shoulder_pitch') for s in ('left', 'right'))
    upper_kg0 = subtree_mass(links, joints, 'base')
    names_legs = {e.get('name') for e in robot if e.tag in ('link', 'joint')}
    fixes = {'added': [], 'diag': [], 'triangle': []}
    for el in up:
        if el.tag == 'link' and el.get('name') == 'world':
            continue
        if el.tag == 'joint' and el.find('parent').get('link') == 'world':
            continue
        if el.tag not in ('link', 'joint'):
            continue
        if el.tag == 'link':
            el.set('name', UPPER_RENAME.get(el.get('name'), el.get('name')))
            for v in el.findall('visual') + el.findall('collision'):
                m = v.find('geometry/mesh')
                if m is None:
                    continue
                src = UPPER / m.get('filename')
                if v.tag == 'visual' and el.get('name') == 'upper_torso' and src.name == 'base_visual.stl':
                    src = TORSO_NOHIP
                rel = Path('meshes/v1arm') / Path(m.get('filename')).parent / src.name.replace('-', '_')
                (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, ROOT / rel)
                m.set('filename', rel.as_posix())
                if v.tag == 'visual':
                    mat = v.find('material')
                    if mat is not None:
                        v.remove(mat)
                    ET.SubElement(v, 'material', name='upper_body')
            r = fix_inertial(el)
            if r:
                fixes[r].append(el.get('name'))
        else:
            el.set('name', UPPER_JOINT_RENAME.get(el.get('name'), el.get('name')))
            for t in ('parent', 'child'):
                n = el.find(t).get('link'); el.find(t).set('link', UPPER_RENAME.get(n, n))
            if el.get('type') == 'fixed':
                for t in ('axis', 'limit', 'joint_properties'):
                    for x in el.findall(t):
                        el.remove(x)
        assert el.get('name') not in names_legs, f"name clash: {el.get('name')}"
        robot.append(el)

    torso = next(l for l in robot.findall('link') if l.get('name') == 'upper_torso')
    ti = torso.find('inertial')
    m0 = float(ti.find('mass').get('value'))
    m1 = a.upper_kg - arm_kg
    assert m1 > 0
    ti.find('mass').set('value', f'{m1:.6g}')
    I = ti.find('inertia')
    for k in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz'):
        I.set(k, f'{float(I.get(k)) * m1 / m0:.6g}')

    mount = ET.Element('joint', name='upper_torso_mount', type='fixed')
    ET.SubElement(mount, 'parent', link='W_YAW'); ET.SubElement(mount, 'child', link='upper_torso')
    ET.SubElement(mount, 'origin', xyz=f(MOUNT_XYZ), rpy=f(MOUNT_RPY))
    idx = list(robot).index(next(j for j in robot.findall('joint') if j.get('name') == 'W_YAW_joint'))
    robot.insert(idx + 1, mount)

    # massless frames on fixed joints (imu 1e-9 kg, tip frames): PhysX solves them as bodies and a
    # 1e-9 kg link made the BHL IMU twin jitter (isaac_sim/README) -> 1 g, negligible for the total
    fixed_child = {j.find('child').get('link') for j in robot.findall('joint') if j.get('type') == 'fixed'}
    light = []
    for l in robot.findall('link'):
        mm = l.find('inertial/mass')
        if l.get('name') in fixed_child and float(mm.get('value')) < MIN_FRAME_KG:
            mm.set('value', f'{MIN_FRAME_KG:g}')
            I = l.find('inertial/inertia')
            for k, v in (('ixx', 1e-9), ('iyy', 1e-9), ('izz', 1e-9), ('ixy', 0), ('ixz', 0), ('iyz', 0)):
                I.set(k, f'{v:g}')
            light.append(l.get('name'))
    print(f'fixed-frame links raised to {MIN_FRAME_KG * 1000:g} g: {light}')

    ET.indent(robot, '  ')
    OUT_URDF.write_text('<?xml version="1.0" ?>\n' + ET.tostring(robot, encoding='unicode') + '\n')
    nj = [j.get('type') for j in robot.findall('joint')]
    print(f'upper body {upper_kg0:.3f} kg -> {a.upper_kg:.3f} kg (arms {arm_kg:.3f}, torso {m0:.3f} -> {m1:.3f})')
    print(f'inertial added (1 g): {fixes["added"]}')
    print(f'zero diagonal -> 1e-8: {len(fixes["diag"])} links, triangle inequality fixed: {fixes["triangle"]}')
    print(f'wrote {OUT_URDF}: links {len(robot.findall("link"))}, joints {len(nj)} '
          f'(revolute {nj.count("revolute")}, fixed {nj.count("fixed")}, mimic {len(robot.findall("joint/mimic"))})')


if __name__ == '__main__':
    main()
