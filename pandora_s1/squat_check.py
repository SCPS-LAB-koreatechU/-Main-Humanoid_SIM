"""Quasi-static squat sweep on PANDORA S1.
For each knee bend: solve a pose (loops closed, both feet flat at fixed spots,
COM over the feet centre, torso as upright as possible), then hold it on the floor
with PD on the 15 motors and read the steady torque vs the continuous rating."""
import json
import numpy as np, mujoco
from scipy.optimize import least_squares
spec = mujoco.MjSpec.from_file('pandora_s1.xml')
spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, .1], name='floor')
for a in spec.actuators: a.forcerange = [-1e4, 1e4]
m = spec.compile(); d = mujoco.MjData(m)
P = json.load(open('/home/scps-ubuntu1/Downloads/URDF_1/URDF/mechanism_and_motor_parameters.json'))
rate = {n.replace('_joint', ''): a['continuous_output_Nm'] for n, a in P['actuators'].items()}
peak = {n.replace('_joint', ''): a['peak_output_Nm'] for n, a in P['actuators'].items()}
qa = lambda n: m.jnt_qposadr[m.joint(n).id]
foot = [m.geom(f'{s}_foot_collision').id for s in 'LR']
base = m.body('base_link').id; pay = m.body('upper_payload_20kg').id
lo, hi = m.jnt_range[:, 0].copy(), m.jnt_range[:, 1].copy()
idx = np.arange(m.nq); jid = np.zeros(m.nq, int)
for j in range(m.njnt):
  if m.jnt_type[j] != 0: jid[m.jnt_qposadr[j]] = j

def loops():
  r = []
  for e in range(m.neq):
    b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
    r.append(d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[e, :3]
             - d.xpos[b2] - d.xmat[b2].reshape(3, 3) @ m.eq_data[e, 3:6])
  return np.concatenate(r)

mujoco.mj_resetData(m, d); d.qpos[2] = 1.0; mujoco.mj_kinematics(m, d)
F0 = [d.geom_xpos[g].copy() for g in foot]
F0 = [f - np.array([0, 0, F0[0][2] - 0.01]) for f in F0]   # soles on z=0
print('loop residual at zero pose [mm]', round(1e3 * np.abs(loops()).max(), 4))
knees = [qa(f'PEL19_{s}_knee_joint') for s in 'LR']
def pose(knee, x0):
  def res(x):
    q = x.copy(); q[3:7] /= np.linalg.norm(q[3:7]); d.qpos[:] = q
    mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
    r = [10 * loops()]
    for g, f in zip(foot, F0):
      r.append(10 * (d.geom_xpos[g] - f)); r.append(3 * (d.geom_xmat[g].reshape(3, 3)[:, 2] - [0, 0, 1]))
    com = d.subtree_com[0]; c = (F0[0] + F0[1]) / 2
    r.append(5 * (com[:2] - c[:2]))
    r.append(3 * (q[knees] - knee))
    r.append(0.3 * (d.xmat[pay].reshape(3, 3)[:, 2] - [0, 0, 1]))   # torso upright (soft)
    r.append(0.3 * (d.xmat[base].reshape(3, 3)[:, 2] - [0, 0, 1]))
    r.append(0.05 * (q[7:] - x0[7:]))  # stay near previous
    return np.concatenate(r)
  lb = np.full(m.nq, -np.inf); ub = np.full(m.nq, np.inf)
  for i in range(7, m.nq):
    lb[i], ub[i] = lo[jid[i]], hi[jid[i]]
  x = np.clip(x0, lb + 1e-6, ub - 1e-6)
  s = least_squares(res, x, bounds=(lb, ub), xtol=1e-10, ftol=1e-10, max_nfev=400)
  q = s.x; q[3:7] /= np.linalg.norm(q[3:7]); d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
  tilt = np.degrees(np.arccos(np.clip(d.xmat[pay].reshape(3, 3)[2, 2], -1, 1)))
  return q, 1e3 * np.abs(loops()).max(), tilt

def static_tau(q):
  """Gravity torques for the motors with both feet fixed: solve
  J_act^T tau + J_loop^T f_loop + J_feet^T f_feet = g(q) (least-norm on tau)."""
  d.qpos[:] = q; d.qvel[:] = 0; d.qacc[:] = 0
  mujoco.mj_forward(m, d)
  g = d.qfrc_bias.copy()
  Js = []
  for e in range(m.neq):
    b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
    p1 = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[e, :3]
    J1 = np.zeros((3, m.nv)); J2 = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, J1, None, p1, b1); mujoco.mj_jac(m, d, J2, None, p1, b2)
    Js.append(J1 - J2)
  for gid in foot:
    b = m.geom_bodyid[gid]; Jp = np.zeros((3, m.nv)); Jr = np.zeros((3, m.nv))
    mujoco.mj_jacBody(m, d, Jp, Jr, b); Js += [Jp, Jr]
  Jc = np.concatenate(Js)
  B = np.zeros((m.nv, m.nu))
  for i in range(m.nu): B[m.jnt_dofadr[m.actuator_trnid[i, 0]], i] = 1
  A = np.concatenate([B, Jc.T], 1)
  # minimise motor torque only: weight constraint forces as free
  W = np.concatenate([np.ones(m.nu), 1e-4 * np.ones(Jc.shape[0])])
  sol = np.linalg.lstsq(A / W, g, rcond=None)[0] / W
  return sol[:m.nu], np.abs(A @ sol - g).max()

def hold(q, T=2.0, kp=400, kd=20):
  mujoco.mj_resetData(m, d); d.qpos[:] = q; mujoco.mj_forward(m, d)
  aq = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]
  av = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]
  tgt = q[aq].copy(); tau = []
  for k in range(int(T / m.opt.timestep)):
    d.ctrl[:] = kp * (tgt - d.qpos[aq]) - kd * d.qvel[av]
    mujoco.mj_step(m, d)
    if k * m.opt.timestep > T - 0.5: tau.append(d.actuator_force.copy())
  return np.mean(tau, 0), d.qpos[2] - q[2]

mujoco.mj_resetData(m, d); x = d.qpos.copy(); x[2] = 0.9
names = [m.actuator(i).name for i in range(m.nu)]
print(f"{'knee':>5} {'base_z':>7} {'drop':>6} {'tilt':>5} {'loop':>6} {'resid':>6}  worst motor (|tau| / continuous)")
z0 = None
for kd_ in [0, 15, 30, 45, 60, 75, 90, 105, 120, 135]:
  x, lr, tilt = pose(np.radians(kd_), x)
  z0 = x[2] if z0 is None else z0
  tau, sink = static_tau(x)
  ratio = {n: abs(t) / rate[n] for n, t in zip(names, tau)}
  w = sorted(ratio, key=ratio.get, reverse=True)[:3]
  ap = np.degrees([x[qa(f'PEL19_{s}_ankle_pitch_joint')] for s in 'LR'])
  print(f"{kd_:5d} {x[2]:7.3f} {z0 - x[2]:6.3f} {tilt:5.1f} {lr:6.2f} {sink:6.3f}  " +
        ", ".join(f"{n.replace('PEL19_','')} {abs(tau[names.index(n)]):.0f}Nm({ratio[n]:.2f})" for n in w) +
        f"  ankle_pitch {ap.round(0)}")
