"""Audit of the PANDORA S1 lower body in the mjlab model vs the source parameter file."""
import json, numpy as np, mujoco
from scipy.optimize import least_squares
P = json.load(open('/home/scps-ubuntu1/Downloads/URDF_1/URDF/mechanism_and_motor_parameters.json'))
m = mujoco.MjModel.from_xml_path('pandora_s1.xml'); d = mujoco.MjData(m)
qa = lambda n: m.jnt_qposadr[m.joint(n).id]

print('== 1. loop anchors: compiled eq_data vs source point2 (mm)')
for e in range(m.neq):
    L = [l for l in P['closed_loops'] if l['name'] == m.eq(e).name][0]
    print(f"  {L['name']:24s} p1 diff {1000*np.abs(m.eq_data[e,:3]-L['point1_local_m']).max():6.2f}"
          f"  p2 diff {1000*np.abs(m.eq_data[e,3:6]-L['point2_local_m']).max():6.2f}")

def residual():
    r = []
    for e in range(m.neq):
        b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
        r.append(d.xpos[b1] + d.xmat[b1].reshape(3,3) @ m.eq_data[e,:3] - d.xpos[b2] - d.xmat[b2].reshape(3,3) @ m.eq_data[e,3:6])
    return np.concatenate(r)

d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
print('== 2. loop residual at qpos0 (mm):', np.round(1000*np.abs(residual()).reshape(-1,3).max(1), 3))

# passive dofs to solve per leg (all hinge joints except motors)
motors = [n for n in P['actuators']]
def passive(side):
    return [qa(m.joint(j).name) for j in range(m.njnt) if m.jnt_type[j] == 3 and m.joint(j).name.startswith(f'PEL19_{side}')
            and m.joint(j).name not in motors]
def close(fixed, side, q0):
    idx = passive(side)
    def f(x):
        d.qpos[:] = q0; d.qpos[idx] = x
        for k, v in fixed.items(): d.qpos[qa(k)] = v
        mujoco.mj_kinematics(m, d); return residual()
    s = least_squares(f, q0[idx], xtol=1e-12, ftol=1e-12)
    q = q0.copy(); q[idx] = s.x
    for k, v in fixed.items(): q[qa(k)] = v
    return q, np.abs(s.fun).max()

print('== 3. knee four-bar: crank -> knee (L leg)')
q = m.qpos0.copy(); rows = []
for c in np.radians(np.arange(0, 151, 10)):
    q, res = close({'PEL19_L_crank_joint': c}, 'L', q)
    rows.append((c, q[qa('PEL19_L_knee_joint')], res))
rows = np.array(rows)
for i, (c, k, r) in enumerate(rows):
    ratio = np.gradient(rows[:,1], rows[:,0])[i]
    print(f'  crank {np.degrees(c):5.0f}°  knee {np.degrees(k):7.1f}°  dknee/dcrank {ratio:5.2f}  -> crank 400 Nm gives knee {400/ratio if abs(ratio)>1e-3 else np.inf:7.0f} Nm  res {1000*r:.3f} mm')

print('== 4. ankle: drives A,B -> ankle pitch/roll (L leg, knee 0)')
q = m.qpos0.copy()
for a, b in [(0,0),(0.3,0.3),(-0.3,-0.3),(0.3,-0.3),(0.6,0.6),(-0.6,-0.6)]:
    q2, res = close({'PEL19_L_ankle_drive_A_joint': a, 'PEL19_L_ankle_drive_B_joint': b}, 'L', m.qpos0.copy())
    print(f'  A {np.degrees(a):5.0f}° B {np.degrees(b):5.0f}° -> pitch {np.degrees(q2[qa("PEL19_L_ankle_pitch_joint")]):6.1f}°'
          f' roll {np.degrees(q2[qa("PEL19_L_ankle_roll_joint")]):6.1f}°  res {1000*res:.2f} mm')
print('== 5. joint ranges (deg)')
for n in ['PEL19_L_J1_joint','PEL19_L_J2_joint','PEL19_L_J3_joint','PEL19_L_crank_joint','PEL19_L_knee_joint','PEL19_L_ankle_pitch_joint','PEL19_L_ankle_roll_joint','PEL19_L_ankle_drive_A_joint']:
    j = m.joint(n).id; print(f'  {n:30s} {np.degrees(m.jnt_range[j]).round(1)} limited={m.jnt_limited[j]}')
