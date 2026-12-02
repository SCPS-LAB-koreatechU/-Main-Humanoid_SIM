"""Our composed URDF FK vs the Doosan controller's own FK (DRCF /motion/fkin), N random postures.

  # emulator (or real controller) running: ~/doosan_ws/run_dsr.sh virtual
  source /opt/ros/humble/setup.bash && source ~/doosan_ws/install/setup.bash
  python3 robots/doosan_dexhand/tools/fk_vs_controller.py --robot a0509 --n 2000

fkin only computes (no motion), so it is safe on a real controller too.
Compared frame: base_link -> link_6 (tool flange), posx = (x, y, z mm, ZYZ Euler deg).
Output: position error (mm) and rotation error (deg) stats -> results/fk_vs_controller_<robot>.json
"""
import argparse
import json
import math
import os
import time
import xml.etree.ElementTree as ET

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--robot', default='a0509')
ap.add_argument('--n', type=int, default=2000)
ap.add_argument('--ns', default='dsr01')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--snap-pi2', action='store_true', help='treat rpy 1.571 as pi/2 (official URDF rounds to 3 decimals)')
a = ap.parse_args()


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_mat(ax, q):
    ax = ax / np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + math.sin(q) * K + (1 - math.cos(q)) * K @ K


r = ET.parse(os.path.join(ROOT, f'{a.robot}_dexhand.urdf')).getroot()
by_child = {j.find('child').get('link'): j for j in r.findall('joint')}
chain, l = [], 'link_6'
while l in by_child:
    chain.append(by_child[l]); l = by_child[l].find('parent').get('link')
chain = chain[::-1]
assert chain[0].find('parent').get('link') == 'base_link'
limits = {j.get('name'): (float(j.find('limit').get('lower')), float(j.find('limit').get('upper')))
          for j in chain if j.get('type') == 'revolute'}


def fk(q):  # q: dict joint -> rad
    T = np.eye(4)
    for j in chain:
        o = j.find('origin')
        A = np.eye(4); rpy = [float(v) for v in o.get('rpy', '0 0 0').split()]
        if a.snap_pi2:
            rpy = [math.copysign(math.pi / 2, v) if abs(abs(v) - math.pi / 2) < 1e-3 else v for v in rpy]
        A[:3, :3] = rpy_mat(*rpy)
        A[:3, 3] = list(map(float, o.get('xyz', '0 0 0').split()))
        T = T @ A
        if j.get('type') == 'revolute':
            R = np.eye(4); R[:3, :3] = axis_mat(np.array(list(map(float, j.find('axis').get('xyz').split()))), q[j.get('name')])
            T = T @ R
    return T


def zyz(a_, b_, c_):
    a_, b_, c_ = map(math.radians, (a_, b_, c_))
    Rz = lambda t: np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    Ry = lambda t: np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    return Rz(a_) @ Ry(b_) @ Rz(c_)


import rclpy  # noqa: E402
from dsr_msgs2.srv import Fkin  # noqa: E402

rclpy.init()
node = rclpy.create_node('fk_vs_controller')
cli = node.create_client(Fkin, f'/{a.ns}/motion/fkin')
assert cli.wait_for_service(10.0), 'fkin service not available (is the bringup running?)'
rng = np.random.default_rng(a.seed)
names = [f'joint_{k}' for k in range(1, 7)]
# sample inside URDF limits, but keep |q| <= 170 deg for the +-360 deg joints (same posture either way)
lo = np.array([max(limits[n][0], -math.radians(170)) for n in names])
hi = np.array([min(limits[n][1], math.radians(170)) for n in names])
pe, re, fails, t0 = [], [], 0, time.time()
qs = [np.zeros(6)] + [rng.uniform(lo, hi) for _ in range(a.n - 1)]
for q in qs:
    req = Fkin.Request(); req.pos = [math.degrees(x) for x in q]; req.ref = 0
    fut = cli.call_async(req); rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
    res = fut.result()
    if res is None or not res.success:
        fails += 1; continue
    x = np.array(res.conv_posx)
    T = fk(dict(zip(names, q)))
    pe.append(np.linalg.norm(T[:3, 3] * 1000 - x[:3]))
    Rd = T[:3, :3].T @ zyz(*x[3:])
    re.append(math.degrees(math.acos(max(-1, min(1, (np.trace(Rd) - 1) / 2)))))
pe, re = np.array(pe), np.array(re)
out = dict(robot=a.robot, snap_pi2=a.snap_pi2, n_ok=len(pe), n_fail=fails, seed=a.seed,
           pos_err_mm=dict(mean=pe.mean(), p95=float(np.percentile(pe, 95)), max=pe.max()),
           rot_err_deg=dict(mean=re.mean(), p95=float(np.percentile(re, 95)), max=re.max()),
           home_posx_check_mm=float(pe[0]), wall_s=time.time() - t0,
           note='URDF base_link->link_6 vs DRCF fkin (DR_BASE). Controller = emulator unless run on real.')
os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
json.dump(out, open(os.path.join(ROOT, 'results', f'fk_vs_controller_{a.robot}{"_snap" if a.snap_pi2 else ""}.json'), 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
