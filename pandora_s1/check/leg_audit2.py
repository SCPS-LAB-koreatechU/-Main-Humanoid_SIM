import json, numpy as np, mujoco
from scipy.optimize import least_squares
exec(open('check/leg_audit.py').read().split("print('== 1.")[0])
def residual():
    r = []
    for e in range(m.neq):
        b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
        r.append(d.xpos[b1] + d.xmat[b1].reshape(3,3) @ m.eq_data[e,:3] - d.xpos[b2] - d.xmat[b2].reshape(3,3) @ m.eq_data[e,3:6])
    return np.concatenate(r)
motors = list(P['actuators'])
def passive(side):
    return [qa(m.joint(j).name) for j in range(m.njnt) if m.jnt_type[j] == 3 and m.joint(j).name.startswith(f'PEL19_{side}') and m.joint(j).name not in motors]
def close(fixed, side, q0):
    idx = passive(side)
    def f(x):
        d.qpos[:] = q0; d.qpos[idx] = x
        for k, v in fixed.items(): d.qpos[qa(k)] = v
        mujoco.mj_kinematics(m, d); return residual()
    s = least_squares(f, q0[idx], xtol=1e-12, ftol=1e-12); q = q0.copy(); q[idx] = s.x
    for k, v in fixed.items(): q[qa(k)] = v
    return q
# knee loop: transmission angle & constraint jacobian conditioning
e = [i for i in range(m.neq) if m.eq(i).name == 'L_knee_distal_pin'][0]
dl, dk = m.joint('PEL19_L_link_joint').dofadr[0], m.joint('PEL19_L_knee_joint').dofadr[0]
print('== knee loop conditioning (L): smallest sing. value of d(loop)/d(link,knee) [m/rad]; transmission angle')
q = m.qpos0.copy()
for c in np.radians([-20,-15,-10,-5,0,3,10,30,60,90,120,150]):
    q = close({'PEL19_L_crank_joint': c}, 'L', q)
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    J = np.zeros((3, m.nv))
    b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
    p = d.xpos[b1] + d.xmat[b1].reshape(3,3) @ m.eq_data[e,:3]
    J1 = np.zeros((3, m.nv)); J2 = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, J1, None, p, b1); mujoco.mj_jac(m, d, J2, None, p, b2)
    Jp = (J1 - J2)[:, [dl, dk]]
    sv = np.linalg.svd(Jp[1:], compute_uv=False)  # planar y-z
    # transmission angle: between coupler (link body z-axis) and knee rocker
    cp = d.xpos[m.body('PEL19_L_link').id]; kp = d.xpos[m.body('PEL19_L_knee').id]
    coup = p - cp; rock = p - kp
    ang = np.degrees(np.arccos(abs(coup[1:] @ rock[1:]) / np.linalg.norm(coup[1:]) / np.linalg.norm(rock[1:])))
    print(f'  crank {np.degrees(c):5.0f}°  knee {np.degrees(q[qa("PEL19_L_knee_joint")]):6.1f}°  sigma_min {sv.min():.4f}  transmission {ang:5.1f}°')
print('== geometry: crank length, coupler length, rocker length (mm)')
d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
crank_p = d.xpos[m.body('PEL19_L_crank').id]; link_p = d.xpos[m.body('PEL19_L_link').id]; knee_p = d.xpos[m.body('PEL19_L_knee').id]
p = d.xpos[m.body('PEL19_L_link').id] + d.xmat[m.body('PEL19_L_link').id].reshape(3,3) @ m.eq_data[e,:3]
f = lambda v: round(1000*np.linalg.norm(v[1:]), 1)
print('  crank', f(link_p-crank_p), ' coupler', f(p-link_p), ' rocker(knee arm)', f(p-knee_p), ' ground(crank pivot-knee pivot)', f(knee_p-crank_p))
