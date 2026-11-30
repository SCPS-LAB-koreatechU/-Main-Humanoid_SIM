"""Kinematic quality of retargeted pandora_arm clips (OmniRetarget Table I metrics).

  penetration      frames with any robot-floor or self penetration deeper than --pen-tol
                   (fraction of the clip) and the max depth
  foot skating     during source stance frames: fraction where the robot sole centre moves
                   faster than --skate-tol horizontally, and the max sole speed
  contact preserv. during source stance frames: fraction where the robot sole is within
                   --contact-tol of the floor
  + joint-limit violation, closed-loop residual, joint acceleration (smoothness)

Stance comes from the human clip (retarget_omni.compute_stance) so every method is
judged against the same contact schedule.

  python3 evaluate.py --human ~/volumetric_retarget/out/take2_tri_world.npz \
      base=~/volumetric_retarget/out/take2_pandora_v1arm.npz omni=out/take2_omni.npz
"""
import argparse
import json
import os

import mujoco
import numpy as np

from retarget_omni import FOOT_HALF, Omni, compute_stance, load_model


def to_model_q(m, Z):
    q = Z['qpos']; names = [str(n) for n in Z['joint_names']]
    out = np.tile(m.qpos0, (len(q), 1)); out[:, :7] = q[:, :7]
    for i, n in enumerate(names):
        out[:, m.jnt_qposadr[m.joint(n).id]] = q[:, 7 + i]
    return out


def evaluate(m, om, Q, stance, fps, a):
    d = om.d; T = len(Q); ft = np.zeros(6)
    floor_pen, self_pen, sole_low, sole_c, loop = (np.zeros(T), np.zeros(T), np.zeros((T, 2)),
                                                    np.zeros((T, 2, 3)), np.zeros(T))
    lim_viol = np.zeros(T, bool); com_in = np.zeros(T, bool)
    from scipy.spatial import Delaunay
    all_g = om.ground_g + om.feet_g
    for t in range(T):
        om.fk(Q[t]); mujoco.mj_comPos(m, d)
        floor_pen[t] = max(0.0, -min(mujoco.mj_geomDistance(m, d, g, om.floor, 0.05, ft) for g in all_g))
        self_pen[t] = max([0.0] + [-mujoco.mj_geomDistance(m, d, g1, g2, 0.05, ft) for g1, g2 in om.pairs])
        for k in range(2):
            cs, _ = om.sole_corners(k)
            sole_low[t, k] = min(c[2] for c in cs)
            sole_c[t, k] = d.geom_xpos[om.feet_g[k]]
        pts = []
        for k in range(2):
            cs, _ = om.sole_corners(k)
            if min(c[2] for c in cs) < 0.02:
                pts += [c[:2] for c in cs]
        if len(pts) >= 3:
            com_in[t] = Delaunay(np.array(pts)).find_simplex(d.subtree_com[1][:2]) >= 0
        r = 0.0
        for e in range(m.neq):
            b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
            p1 = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[e, :3]
            p2 = d.xpos[b2] + d.xmat[b2].reshape(3, 3) @ m.eq_data[e, 3:6]
            r = max(r, np.linalg.norm(p1 - p2))
        loop[t] = r
        for dof, qa, lo, hi in om.limited:
            if Q[t, qa] < lo - np.radians(1) or Q[t, qa] > hi + np.radians(1):
                lim_viol[t] = True; break
    v = np.zeros((T, 2))
    v[1:] = np.linalg.norm(np.diff(sole_c[:, :, :2], axis=0), axis=2) * fps
    st = stance.copy(); st[0] = False
    skate = (v > a.skate_tol) & st
    contact = (sole_low < a.contact_tol) & st
    pen = np.maximum(floor_pen, self_pen) > a.pen_tol
    # smoothness on actuated-looking joints (all hinge dofs) in tangent space
    dq = np.zeros((T - 1, m.nv))
    for t in range(T - 1):
        mujoco.mj_differentiatePos(m, dq[t], 1.0 / fps, Q[t], Q[t + 1])
    acc = np.abs(np.diff(dq[:, 6:], axis=0)).mean() * fps
    return dict(
        pen_duration=float(pen.mean()), pen_max_cm=float(100 * max(floor_pen.max(), self_pen.max())),
        floor_pen_max_cm=float(100 * floor_pen.max()), self_pen_max_cm=float(100 * self_pen.max()),
        skate_duration=float(skate.sum() / max(st.sum(), 1)), skate_max_cms=float(100 * (v * st).max()),
        skate_p95_cms=float(100 * np.percentile(v[st], 95)) if st.any() else 0.0,
        contact_pres=float(contact.sum() / max(st.sum(), 1)),
        limit_viol=float(lim_viol.mean()), com_in_support=float(com_in.mean()), loop_res_max_mm=float(1000 * loop.max()),
        loop_res_p99_mm=float(1000 * np.percentile(loop, 99)), joint_acc=float(acc),
        frames=T, worst_skate_frame=int(np.argmax(v * st) // 2), worst_pen_frame=int(np.argmax(np.maximum(floor_pen, self_pen))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('clips', nargs='+', help='label=path.npz')
    ap.add_argument('--human', required=True)
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--end', type=int, default=-1)
    ap.add_argument('--pen-tol', type=float, default=0.005)
    ap.add_argument('--skate-tol', type=float, default=0.05)
    ap.add_argument('--contact-tol', type=float, default=0.02)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    H = np.load(os.path.expanduser(a.human)); fps = float(H['fps'])
    end = len(H['joints']) if a.end < 0 else a.end
    stance = compute_stance(H['joints'], fps)[a.start:end]
    m = load_model()
    cfg = argparse.Namespace(vmax=10.0, coll_margin=0.05)
    om = Omni(m, cfg)
    res = {}
    for c in a.clips:
        lab, p = c.split('=', 1)
        Q = to_model_q(m, np.load(os.path.expanduser(p), allow_pickle=True))
        n = min(len(Q), end - a.start)
        Q = Q[:n] if len(Q) == n else Q[a.start:a.start + n]
        res[lab] = evaluate(m, om, Q, stance[:n], fps, a)
    keys = list(next(iter(res.values())).keys())
    print(f'{"metric":18s}' + ''.join(f'{k:>14s}' for k in res))
    for k in keys:
        print(f'{k:18s}' + ''.join(f'{res[l][k]:14.3f}' for l in res))
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)


if __name__ == '__main__':
    main()
