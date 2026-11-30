"""Static motor torque demand along a PANDORA retarget clip (feet fixed, loops closed)."""
import json, sys
import numpy as np, mujoco
m = mujoco.MjModel.from_xml_path('pandora_s1.xml'); d = mujoco.MjData(m)
P = json.load(open('/home/scps-ubuntu1/Downloads/URDF_1/URDF/mechanism_and_motor_parameters.json'))
names = [m.actuator(i).name for i in range(m.nu)]
cont = np.array([P['actuators'][n + '_joint']['continuous_output_Nm'] for n in names])
peak = np.array([P['actuators'][n + '_joint']['peak_output_Nm'] for n in names])
foot = [m.body(f'PEL19_{s}_ankle_roll').id for s in 'LR']
B = np.zeros((m.nv, m.nu))
for i in range(m.nu): B[m.jnt_dofadr[m.actuator_trnid[i, 0]], i] = 1
def tau(q):
  d.qpos[:] = q; d.qvel[:] = 0; mujoco.mj_forward(m, d)
  Js = []
  for e in range(m.neq):
    b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
    p1 = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[e, :3]
    J1 = np.zeros((3, m.nv)); J2 = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, J1, None, p1, b1); mujoco.mj_jac(m, d, J2, None, p1, b2); Js.append(J1 - J2)
  for b in foot:
    Jp = np.zeros((3, m.nv)); Jr = np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, Jp, Jr, b); Js += [Jp, Jr]
  A = np.concatenate([B, np.concatenate(Js).T], 1)
  W = np.concatenate([np.ones(m.nu), 1e-4 * np.ones(A.shape[1] - m.nu)])
  return (np.linalg.lstsq(A / W, d.qfrc_bias, rcond=None)[0] / W)[:m.nu]
Q = np.load(sys.argv[1])['qpos']
T = np.abs(np.array([tau(q) for q in Q[::5]]))
r = T / cont
print(f"{'motor':22s} {'p50':>6} {'p95':>6} {'max':>6}  >cont%  >peak%")
for i in np.argsort(-r.max(0))[:8]:
  print(f"{names[i]:22s} {np.percentile(T[:,i],50):6.0f} {np.percentile(T[:,i],95):6.0f} {T[:,i].max():6.0f}  {100*np.mean(T[:,i]>cont[i]):5.1f}  {100*np.mean(T[:,i]>peak[i]):5.1f}   (cont {cont[i]:.0f}/peak {peak[i]:.0f})")
