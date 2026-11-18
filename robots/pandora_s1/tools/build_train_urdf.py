#!/usr/bin/env python3
"""PANDORA S1 원본 URDF(폐루프 6개, 메시 2457개) -> 학습용 직렬 근사 URDF + IMU 링크.

    uv run --no-project --with numpy \
        python robots/pandora_s1/tools/build_train_urdf.py

변경 내용
  1. 폐루프 제거(직렬 근사)
     - 무릎: 크랭크-링크-무릎 평행사변형(크랭크 팔 = 무릎 팔 = (-0.0215, 0.0429) m) -> 무릎각 = 크랭크각 1:1.
       knee_joint 를 구동 관절로 바꾸고 크랭크 모터(DM-J10422P) 사양을 그대로 준다.
     - 발목: 구동 A/B(크랭크 0.055 m) + 로드 -> 발목 pitch/roll 가상 구동 관절.
       중립 자세 기준 등가 토크/속도로 환산 (실물에서는 기구학으로 A/B 각도로 바꿔야 함).
     - 제거한 링크(crank, link, drive A/B, rod A/B, 볼 조인트 더미 1e-8 kg)의 질량·관성은
       평행축 정리로 부모 링크(J3 / knee)에 합친다.
  2. 시각 메시: 링크별로 하나로 합치고 면 수를 줄임 (2457개 -> 링크 수만큼).
  3. 충돌: 원본 충돌 메시(약 577만 꼭짓점, 비볼록) -> 링크 프레임 기준 상자(AABB) 하나.
  4. IMU: base_link(골반)에 imu_link 고정 관절 추가. 센서 축은 ROS 관례(x 전방, y 좌, z 위).
     이 모델은 Blender 좌표계라 전방 = -y, 좌 = +x 이므로 rpy = (0, 0, -pi/2).
"""
import argparse
import json
import math
import os
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC_DIR = os.path.join(ROOT, 'source')
SRC_URDF = os.path.join(SRC_DIR, 'pandora_s1_full_mechanism_20kg.urdf')
OUT_DIR = os.path.join(ROOT, 'train')

# 제거할 링크 -> 질량을 합칠 링크 (접두사 PEL19_{L,R}_ 생략)
LUMP = {
    'crank': 'J3', 'link': 'J3',
    'ankle_drive_A': 'knee', 'ankle_drive_B': 'knee',
    'ankle_rod_A': 'knee', 'ankle_rod_B': 'knee',
    'ankle_rod_A_spherical_dummy0': None, 'ankle_rod_A_spherical_dummy1': None,
    'ankle_rod_B_spherical_dummy0': None, 'ankle_rod_B_spherical_dummy1': None,
}

# 모터 사양 (mechanism_and_motor_parameters.json)
J10422P = dict(cont=100.0, peak=400.0, vel=12.566)   # 무릎 크랭크
J10010L = dict(cont=40.0, peak=120.0, vel=20.944)    # 발목 구동 A/B
ANKLE_CRANK_R = 0.055      # 구동 크랭크 반지름 (passive_ball_0 오프셋 y)
ANKLE_PITCH_ARM = 0.065    # 로드 끝점의 발목 축 전방(y) 거리
ANKLE_ROLL_ARM = 0.072     # 로드 끝점의 좌우(x) 거리


def vec(s, n=3, default=0.0):
    return np.array([float(x) for x in s.split()]) if s else np.full(n, default)


def fmt(v):
    return ' '.join(f'{x:.9g}' for x in v)


def inertial_of(link):
    i = link.find('inertial')
    o = i.find('origin')
    m = float(i.find('mass').get('value'))
    c = vec(o.get('xyz') if o is not None else None)
    a = i.find('inertia').attrib
    I = np.array([[float(a['ixx']), float(a['ixy']), float(a['ixz'])],
                  [float(a['ixy']), float(a['iyy']), float(a['iyz'])],
                  [float(a['ixz']), float(a['iyz']), float(a['izz'])]])
    return m, c, I


def set_inertial(link, m, c, I):
    i = link.find('inertial')
    i.find('origin').set('xyz', fmt(c))
    i.find('origin').set('rpy', '0 0 0')
    i.find('mass').set('value', f'{m:.9g}')
    e = i.find('inertia')
    for k, (r, cc) in dict(ixx=(0, 0), ixy=(0, 1), ixz=(0, 2), iyy=(1, 1), iyz=(1, 2), izz=(2, 2)).items():
        e.set(k, f'{I[r, cc]:.9g}')


def combine(parts):
    """parts: [(m, com, I_about_com)] 모두 같은 프레임·같은 방향."""
    M = sum(p[0] for p in parts)
    C = sum(p[0] * p[1] for p in parts) / M
    I = np.zeros((3, 3))
    for m, c, Ic in parts:
        d = c - C
        I += Ic + m * (d @ d * np.eye(3) - np.outer(d, d))
    return M, C, I


def read_obj(path):
    v, f = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith('v '):
                v.append(line.split()[1:4])
            elif line.startswith('f '):
                f.append([int(t.split('/')[0]) for t in line.split()[1:]])
    v = np.asarray(v, dtype=float).reshape(-1, 3)
    tris = []
    for poly in f:
        for k in range(1, len(poly) - 1):
            tris.append((poly[0], poly[k], poly[k + 1]))
    t = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    t = np.where(t > 0, t - 1, t + len(v))
    return v, t


def cluster(v, t, cell):
    """격자 크기 cell [m] 안의 꼭짓점을 평균 하나로 합치고 퇴화·중복 삼각형 제거."""
    key = np.floor(v / cell).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = inv.max() + 1
    nv = np.zeros((n, 3))
    np.add.at(nv, inv, v)
    nv /= np.bincount(inv, minlength=n)[:, None]
    nt = inv[t]
    ok = (nt[:, 0] != nt[:, 1]) & (nt[:, 1] != nt[:, 2]) & (nt[:, 0] != nt[:, 2])
    nt = nt[ok]
    _, first = np.unique(np.sort(nt, axis=1), axis=0, return_index=True)
    nt = nt[np.sort(first)]
    # 면이 참조하지 않는 꼭짓점 제거 (USD 는 이런 메시를 거부함)
    used, nt = np.unique(nt, return_inverse=True)
    return nv[used], nt.reshape(-1, 3)


def write_obj(path, v, t):
    with open(path, 'w') as fh:
        fh.write(''.join(f'v {x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in v))
        fh.write(''.join(f'f {a + 1} {b + 1} {c + 1}\n' for a, b, c in t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--imu-xyz', default='0 -0.09 0.10',
                    help='base_link 기준 IMU 위치 [m] (실물 장착 위치로 바꿀 것)')
    ap.add_argument('--imu-mass', type=float, default=0.005)
    ap.add_argument('--faces-per-link', type=int, default=30000)
    ap.add_argument('--cell', type=float, default=0.002, help='꼭짓점 병합 격자 시작 크기 [m]')
    ap.add_argument('--no-visual', action='store_true', help='시각 메시 합치기 생략(빠른 재생성)')
    a = ap.parse_args()

    tree = ET.parse(SRC_URDF)
    robot = tree.getroot()
    robot.set('name', 'pandora_s1_train')
    links = {l.get('name'): l for l in robot.findall('link')}
    joints = {j.get('name'): j for j in robot.findall('joint')}
    for j in joints.values():
        o = j.find('origin')
        assert o is None or not np.any(vec(o.get('rpy'))), f'{j.get("name")}: rpy != 0 (가정 위반)'

    # 영점 자세에서 각 링크 프레임의 위치 (모든 관절 rpy = 0 이므로 평행이동 합)
    parent_of = {j.find('child').get('link'): j for j in joints.values()}
    pos = {}

    def world(name):
        if name not in pos:
            j = parent_of.get(name)
            pos[name] = np.zeros(3) if j is None else world(j.find('parent').get('link')) + vec(j.find('origin').get('xyz'))
        return pos[name]

    # ---- 1. 질량 합치기 & 링크/관절 제거 ----
    visual_extra = {}   # target link -> [(mesh path, offset)]
    lumped = {}
    for side in ('L', 'R'):
        p = f'PEL19_{side}_'
        for target in set(t for t in LUMP.values() if t):
            tl = links[p + target]
            parts = [inertial_of(tl)]
            for rem, tgt in LUMP.items():
                if tgt != target:
                    continue
                rl = links[p + rem]
                m, c, I = inertial_of(rl)
                off = world(p + rem) - world(p + target)
                parts.append((m, c + off, I))
                for vis in rl.findall('visual'):
                    visual_extra.setdefault(p + target, []).append((vis.find('geometry/mesh').get('filename'), off))
                lumped.setdefault(p + target, []).append((p + rem, round(m, 3)))
            set_inertial(tl, *combine(parts))
        for rem in LUMP:
            robot.remove(links.pop(p + rem))
        for jn in [n for n, j in joints.items()
                   if j.find('child').get('link') not in links or j.find('parent').get('link') not in links]:
            robot.remove(joints.pop(jn))

        # ---- 구동 관절로 바꾸기 ----
        knee = joints[p + 'knee_joint'].find('limit')
        knee.set('effort', f'{J10422P["cont"]:.6g}')
        knee.set('velocity', f'{J10422P["vel"]:.6g}')
        pitch_tau = 2 * J10010L['cont'] * ANKLE_PITCH_ARM / ANKLE_CRANK_R
        roll_tau = 2 * J10010L['cont'] * ANKLE_ROLL_ARM / ANKLE_CRANK_R
        ap_l = joints[p + 'ankle_pitch_joint'].find('limit')
        ap_l.set('effort', f'{pitch_tau:.6g}')
        ap_l.set('velocity', f'{J10010L["vel"] * ANKLE_CRANK_R / ANKLE_PITCH_ARM:.6g}')
        ar_l = joints[p + 'ankle_roll_joint'].find('limit')
        ar_l.set('effort', f'{roll_tau:.6g}')
        ar_l.set('velocity', f'{J10010L["vel"] * ANKLE_CRANK_R / ANKLE_ROLL_ARM:.6g}')

    # ---- 2/3. 충돌 상자 + 시각 메시 합치기 ----
    os.makedirs(os.path.join(OUT_DIR, 'meshes'), exist_ok=True)
    summary = {}
    for name, link in links.items():
        cols = link.findall('collision')
        verts = []
        for c in cols:
            g = c.find('geometry')[0]
            if g.tag == 'mesh':
                verts.append(read_obj(os.path.join(SRC_DIR, g.get('filename')))[0])
        if verts:
            v = np.concatenate(verts)
            lo, hi = v.min(0), v.max(0)
            for c in cols:
                link.remove(c)
            col = ET.SubElement(link, 'collision', name=f'{name}_box')
            ET.SubElement(col, 'origin', xyz=fmt((lo + hi) / 2), rpy='0 0 0')
            ET.SubElement(ET.SubElement(col, 'geometry'), 'box', size=fmt(hi - lo))
            summary[name] = {'box_lo': lo.round(4).tolist(), 'box_hi': hi.round(4).tolist()}

        vis_list = [(v.find('geometry/mesh').get('filename'), np.zeros(3))
                    for v in link.findall('visual') if v.find('geometry/mesh') is not None]
        vis_list += visual_extra.get(name, [])
        if not vis_list:
            continue
        for v in link.findall('visual'):
            if v.find('geometry/mesh') is not None:
                link.remove(v)
        out_rel = f'meshes/{name}.obj'
        if not a.no_visual:
            vs, ts, n0 = [], [], 0
            for fn, off in vis_list:
                v, t = read_obj(os.path.join(SRC_DIR, fn))
                vs.append(v + off)
                ts.append(t + n0)
                n0 += len(v)
            v, t = np.concatenate(vs), np.concatenate(ts)
            nf0 = len(t)
            # 부품 수백 개가 떨어져 있어 quadric 감소로는 줄지 않음 -> 격자 꼭짓점 병합(vertex clustering)
            cell = a.cell
            while True:
                v2, t2 = cluster(v, t, cell)
                if len(t2) <= a.faces_per_link or cell > 0.05:
                    break
                cell *= 1.4
            write_obj(os.path.join(OUT_DIR, out_rel), v2, t2)
            summary.setdefault(name, {})['visual_faces'] = [nf0, len(t2), round(cell * 1000, 1)]
            print(f'{name:28s} visual {len(vis_list):4d} meshes, faces {nf0} -> {len(t2)} (cell {cell * 1000:.1f} mm)',
                  flush=True)
        vis = ET.Element('visual', name=f'{name}_visual')
        ET.SubElement(ET.SubElement(vis, 'geometry'), 'mesh', filename=out_rel, scale='1 1 1')
        link.insert(1 if link.find('inertial') is not None else 0, vis)

    # ---- 4. IMU ----
    imu = ET.SubElement(robot, 'link', name='imu_link')
    i = ET.SubElement(imu, 'inertial')
    ET.SubElement(i, 'origin', xyz='0 0 0', rpy='0 0 0')
    ET.SubElement(i, 'mass', value=f'{a.imu_mass:g}')
    s = a.imu_mass * (0.02 ** 2) / 6       # 2 cm 정육면체
    ET.SubElement(i, 'inertia', ixx=f'{s:.3g}', ixy='0', ixz='0', iyy=f'{s:.3g}', iyz='0', izz=f'{s:.3g}')
    j = ET.SubElement(robot, 'joint', name='imu_joint', type='fixed')
    ET.SubElement(j, 'origin', xyz=a.imu_xyz, rpy=f'0 0 {-math.pi / 2:.9g}')
    ET.SubElement(j, 'parent', link='base_link')
    ET.SubElement(j, 'child', link='imu_link')

    for m in robot.findall('mujoco'):
        robot.remove(m)
    ET.indent(tree, '  ')
    out = os.path.join(OUT_DIR, 'pandora_s1_train.urdf')
    tree.write(out, encoding='utf-8', xml_declaration=True)

    total = sum(inertial_of(l)[0] for l in robot.findall('link'))
    act = [jj.get('name') for jj in robot.findall('joint') if jj.get('type') != 'fixed']
    info = {'links': len(robot.findall('link')), 'joints': len(robot.findall('joint')),
            'actuated': act, 'total_mass_kg': round(total, 3), 'lumped': lumped, 'links_detail': summary}
    with open(os.path.join(OUT_DIR, 'build_info.json'), 'w') as fh:
        json.dump(info, fh, indent=1, ensure_ascii=False)
    print(f'-> {out}\n   links {info["links"]}, actuated {len(act)}, total {total:.2f} kg')


if __name__ == '__main__':
    main()
