"""Doosan A0509 / H2017 (official dsr_description2) + printed adapter + BHL right forearm/wrist/DexHand.

  python3 robots/doosan_dexhand/tools/build_urdf.py
  -> robots/doosan_dexhand/{a0509,h2017}_dexhand.urdf, meshes/{doosan,hand,adapter}/

Chain: base_link ... link_6 (flange face = link_6 origin, +z out of the flange)
       -[doosan_adapter_joint, fixed]-> doosan_adapter (cad/doosan_dexhand_adapter.stl, Ø31.3 spigot below z=0)
       -[doosan_forearm_joint, fixed, z = +12 mm cuff seat]-> arm_right_forearm -> wrist pitch/yaw -> DexHand
The forearm/wrist/hand subtree is copied unchanged from the v1arm bundle (same joints as the humanoid's
right arm: 2 wrist + 8 finger + mimic). Adapter mass assumes solid PETG (the printed part is lighter).
"""
import math
import os
import shutil
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DSR = os.path.expanduser('~/Desktop/현대모비스 챌린지/ext/doosan-robot2/dsr_description2')
UPPER = os.path.expanduser('~/Desktop/BHL_upper_body_urdf_20261130')
UPPER_URDF = os.path.join(UPPER, 'berkeley_humanoid_lite_v1arm.urdf')
ADAPTER_STL = os.path.join(ROOT, 'cad', 'doosan_dexhand_adapter.stl')
HAND_ROOT = 'arm_right_forearm'
CUFF_SEAT = 0.012                      # cad: PLATE_H + FLOOR_H
ADAPTER_KG = 0.071                     # solid PETG, printed with infill ~0.04
MIN_KG = 1e-3


def fix_inertial(link):
    """1 g + tiny inertia for frame links; zero diagonals -> 1e-8; enforce principal triangle rule."""
    ine = link.find('inertial')
    if ine is None:
        ine = ET.SubElement(link, 'inertial')
        ET.SubElement(ine, 'origin', xyz='0 0 0', rpy='0 0 0')
        ET.SubElement(ine, 'mass', value=str(MIN_KG))
        ET.SubElement(ine, 'inertia', ixx='1e-8', iyy='1e-8', izz='1e-8', ixy='0', ixz='0', iyz='0')
        return
    m = ine.find('mass')
    if float(m.get('value')) < MIN_KG:
        m.set('value', str(MIN_KG))
    I = ine.find('inertia')
    k = ['ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz']
    v = {n: float(I.get(n, 0)) for n in k}
    M = np.array([[v['ixx'], v['ixy'], v['ixz']], [v['ixy'], v['iyy'], v['iyz']], [v['ixz'], v['iyz'], v['izz']]])
    w, R = np.linalg.eigh(M)
    w = np.maximum(w, 1e-8)
    for i in range(3):
        o = [w[j] for j in range(3) if j != i]
        if o[0] + o[1] < w[i]:
            w[i] = (o[0] + o[1]) / 1.001
    M = R @ np.diag(w) @ R.T
    for n, (a, b) in zip(k, [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]):
        I.set(n, f'{M[a, b]:.10g}')


def hand_subtree():
    up = ET.parse(UPPER_URDF).getroot()
    kids = {}
    for j in up.findall('joint'):
        kids.setdefault(j.find('parent').get('link'), []).append(j)
    links, joints, todo = [], [], [HAND_ROOT]
    while todo:
        n = todo.pop()
        links.append(up.find(f"link[@name='{n}']"))
        for j in kids.get(n, []):
            joints.append(j)
            todo.append(j.find('child').get('link'))
    return links, joints


def copy_mesh(src, dst_dir, rel_root):
    os.makedirs(os.path.join(ROOT, dst_dir), exist_ok=True)
    name = os.path.basename(src).replace('-', '_')
    shutil.copy2(src, os.path.join(ROOT, dst_dir, name))
    return f'{dst_dir}/{name}'


def build(model):
    r = ET.parse(os.path.join(DSR, 'urdf', f'{model}.urdf')).getroot()
    r.set('name', f'{model}_dexhand')
    for el in r.iter('mesh'):
        fn = el.get('filename').replace('package://dsr_description2/', '')
        el.set('filename', copy_mesh(os.path.join(DSR, fn), os.path.dirname(f'meshes/doosan/{fn[len("meshes/"):]}'), ROOT))
    # adapter link
    ad = ET.SubElement(r, 'link', name='doosan_adapter')
    for tag in ('visual', 'collision'):
        e = ET.SubElement(ad, tag)
        ET.SubElement(e, 'origin', xyz='0 0 0', rpy='0 0 0')
        ET.SubElement(ET.SubElement(e, 'geometry'), 'mesh', filename=copy_mesh(ADAPTER_STL, 'meshes/adapter', ROOT),
                      scale='0.001 0.001 0.001')
        if tag == 'visual':
            ET.SubElement(e, 'material', name='adapter_print')
    ine = ET.SubElement(ad, 'inertial')
    ET.SubElement(ine, 'origin', xyz='0 0 0.010', rpy='0 0 0')
    ET.SubElement(ine, 'mass', value=str(ADAPTER_KG))
    rr, h = 0.035, 0.028           # solid-cylinder approximation
    ixx = ADAPTER_KG * (3 * rr * rr + h * h) / 12
    ET.SubElement(ine, 'inertia', ixx=f'{ixx:.3e}', iyy=f'{ixx:.3e}', izz=f'{ADAPTER_KG * rr * rr / 2:.3e}',
                  ixy='0', ixz='0', iyz='0')
    j = ET.SubElement(r, 'joint', name='doosan_adapter_joint', type='fixed')
    ET.SubElement(j, 'parent', link='link_6'); ET.SubElement(j, 'child', link='doosan_adapter')
    ET.SubElement(j, 'origin', xyz='0 0 0', rpy='0 0 0')
    links, joints = hand_subtree()
    for L in links:
        for el in L.iter('mesh'):
            el.set('filename', copy_mesh(os.path.join(UPPER, el.get('filename')), 'meshes/hand', ROOT))
        r.append(L)
    for J in joints:
        if J.get('type') == 'fixed':
            for t in ('axis', 'limit'):
                for e in J.findall(t):
                    J.remove(e)
        r.append(J)
    j = ET.SubElement(r, 'joint', name='doosan_forearm_joint', type='fixed')
    ET.SubElement(j, 'parent', link='doosan_adapter'); ET.SubElement(j, 'child', link=HAND_ROOT)
    ET.SubElement(j, 'origin', xyz=f'0 0 {CUFF_SEAT}', rpy='0 0 0')
    for L in r.findall('link'):
        if L.get('name') in ('world',):
            continue
        fix_inertial(L)
    # materials used by the hand meshes
    names = {m.get('name') for m in r.findall('material')}
    up_mats = {m.get('name'): m for m in ET.parse(UPPER_URDF).getroot().findall('material')}
    for L in links:
        for m in L.iter('material'):
            n = m.get('name')
            if n in names:
                continue
            src = m if m.find('color') is not None else up_mats.get(n)
            if src is not None:
                r.insert(0, ET.fromstring(ET.tostring(src))); names.add(n)
    if 'adapter_print' not in names:
        m = ET.Element('material', name='adapter_print'); ET.SubElement(m, 'color', rgba='0.15 0.15 0.15 1'); r.insert(0, m)
    out = os.path.join(ROOT, f'{model}_dexhand.urdf')
    ET.indent(r, space='  ')
    open(out, 'w').write('<?xml version="1.0"?>\n' + ET.tostring(r, encoding='unicode'))
    tot = sum(float(L.find('inertial/mass').get('value')) for L in r.findall('link') if L.find('inertial') is not None)
    rev = [J for J in r.findall('joint') if J.get('type') == 'revolute']
    mimic = [J for J in rev if J.find('mimic') is not None]
    tool = sum(float(L.find('inertial/mass').get('value')) for L in links) + ADAPTER_KG
    print(f'{out}: links {len(r.findall("link"))}, revolute {len(rev)} (mimic {len(mimic)}), '
          f'total {tot:.2f} kg, tool (adapter+forearm+hand) {tool:.3f} kg')


if __name__ == '__main__':
    for mdl in ('a0509', 'h2017'):
        build(mdl)
