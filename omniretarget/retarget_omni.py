"""OmniRetarget-style interaction-preserving retargeting (Yang et al., ICRA 2026)
of world-frame SMPL-X joints -> PANDORA S1 legs/waist + BHL v1arm upper body
(robot "pandora_arm", models/pandora_v1arm.xml exported from bhl_mjlab).

Per frame t we solve (paper eq. 3) with an SQP loop (linearise, QP via daqp):

  min_q  sum_i || L(p_i^src) - L(p_i^robot(q)) ||^2  +  w_s || q - q_{t-1} ||^2
  s.t.   self-collision / floor signed distance >= 0      (3b, linearised)
         q_min <= q <= q_max                              (3c)
         |q - q_{t-1}| <= v_max dt                        (3d)
         stance foot heel/toe points = their position at stance onset   (3e)
         PANDORA closed loops (knee four-bar, ankle rods) = 0    (robot-specific)

The interaction mesh is a Delaunay tetrahedralisation of the (scaled) human key
joints + a grid of floor points around the pelvis; L = uniform-weight Laplacian.
take2 has no reconstructed object (the basket), so only robot-terrain
interaction is modelled.

Stance (paper: source foot xy speed < 1 cm/s) is computed on 2 Hz low-passed
foot points because the triangulated take2 feet jitter ~5 cm/s while standing:
stance = speed < --stance-vel and the lower of heel/toe < --stance-h above the floor.

  python3 retarget_omni.py ~/volumetric_retarget/out/take2_tri_world.npz out/take2_omni.npz
"""
import argparse
import os
import time

import mujoco
import numpy as np
import qpsolvers
from scipy.signal import butter, filtfilt
from scipy.spatial import Delaunay

from smplx_joints import J

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, 'models/pandora_v1arm.xml')
# robot axes in the human frame (robot forward = -y, left = +x)
R0 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
SIDES = dict(L='left', R='right')
FOOT_HALF = (0.066, 0.14, 0.01)  # foot collision box half size (x lateral, y fwd(-), z)


def load_model(path=MODEL, floor=True):
    spec = mujoco.MjSpec.from_file(path)
    if floor:
        spec.worldbody.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1])
    m = spec.compile()
    # knee = crank = 0 is the toggle point of the four-bar (loop Jacobian loses rank)
    for S in 'LR':
        for n in ('knee', 'crank'):
            m.jnt_range[m.joint(f'PEL19_{S}_{n}_joint').id, 0] = np.radians(3)
    return m


def keypoints(m):
    """[(name, body, kind, local)] robot key points matched to human joints.
    kind 'body': local offset in body frame; 'geom': local offset in geom frame."""
    kp = []
    for S, sd in SIDES.items():
        hx, hy, hz = FOOT_HALF
        inner = -1 if S == 'L' else 1  # left foot inner side = -x
        kp += [(S + '_hip', f'PEL19_{S}_J3', 'body', (0, 0, 0)),
               (S + '_knee', f'PEL19_{S}_knee', 'body', (0, 0, 0)),
               (S + '_ankle', f'PEL19_{S}_ankle_roll', 'body', (0, 0, 0)),
               (S + '_heel', f'{S}_foot_collision', 'geom', (0, 0.8 * hy, -hz)),
               (S + '_bigtoe', f'{S}_foot_collision', 'geom', (inner * 0.6 * hx, -0.85 * hy, -hz)),
               (S + '_smalltoe', f'{S}_foot_collision', 'geom', (-inner * 0.6 * hx, -0.85 * hy, -hz)),
               (S + '_shoulder', f'arm_{sd}_shoulder_roll', 'body', (0, 0, 0)),
               (S + '_elbow', f'arm_{sd}_elbow_pitch', 'body', (0, 0, 0)),
               (S + '_wrist', f'arm_{sd}_wrist_lower', 'body', (0, 0, 0)),
               (S + '_hand', f'arm_{sd}_index_bulk', 'body', (0, 0, 0))]
    kp += [('pelvis', 'base_link', 'body', (0, 0, 0)),  # spine1/2 are NaN in take2
           ('spine3', 'W_YAW', 'body', (0, 0, 0)),
           ('neck', 'upper_torso', 'body', None)]  # filled below: shoulder midpoint
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    mid = (d.xpos[m.body('arm_left_shoulder_roll').id] + d.xpos[m.body('arm_right_shoulder_roll').id]) / 2
    b = m.body('upper_torso').id
    loc = d.xmat[b].reshape(3, 3).T @ (mid - d.xpos[b])
    kp[-1] = ('neck', 'upper_torso', 'body', tuple(loc))
    kp.append(('head', 'upper_torso', 'body', tuple(loc + d.xmat[b].reshape(3, 3).T @ [0, 0, 0.2])))
    return kp


def human_points(j, names):
    out = []
    for n in names:
        if n.endswith('_hand'):
            # index / pinky MCP mean (middle-finger joints are NaN in the triangulated take2)
            out.append((j[25] + j[31]) / 2 if n[0] == 'L' else (j[40] + j[46]) / 2)
        else:
            out.append(j[J[n]])
    return np.array(out)


def compute_stance(joints, fps, vel=0.10, h=0.06, cutoff=2.0, min_len=5):
    """(T, 2) bool, columns L, R."""
    b, a = butter(2, cutoff / (fps / 2))
    st = np.zeros((len(joints), 2), bool)
    floor = np.percentile(joints[:, [J['L_heel'], J['R_heel'], J['L_bigtoe'], J['R_bigtoe']], 2], 2)
    for k, S in enumerate('LR'):
        pts = filtfilt(b, a, joints[:, [J[S + '_heel'], J[S + '_bigtoe'], J[S + '_ankle']]], axis=0)
        v = np.linalg.norm(np.gradient(pts[:, 2, :2], axis=0), axis=1) * fps
        low = pts[:, :2, 2].min(1) - floor
        s = (v < vel) & (low < h)
        # remove short islands (both values)
        for val in (True, False):
            i = 0
            while i < len(s):
                if s[i] == val:
                    k2 = i
                    while k2 < len(s) and s[k2] == val:
                        k2 += 1
                    if k2 - i < min_len and i > 0 and k2 < len(s):
                        s[i:k2] = not val
                    i = k2
                else:
                    i += 1
        st[:, k] = s
    return st


def laplacian(P):
    """uniform-weight Laplacian matrix (N, N) of the Delaunay tetrahedralisation."""
    tri = Delaunay(P)
    N = len(P); A = np.zeros((N, N), bool)
    for s in tri.simplices:
        for a in s:
            A[a, s] = True
    np.fill_diagonal(A, False)
    deg = A.sum(1, keepdims=True)
    return np.eye(N) - A / np.maximum(deg, 1)


class Omni:
    def __init__(self, m, a):
        self.m, self.a = m, a
        self.d = mujoco.MjData(m)
        self.kp = keypoints(m)
        self.kp_names = [k[0] for k in self.kp]
        self._kp_id = [(m.body(b).id if kind == 'body' else m.geom(b).id, kind, np.array(loc, float))
                       for _, b, kind, loc in self.kp]
        self.nv = m.nv
        self.floor = m.geom('floor').id
        cg = [i for i in range(m.ngeom) if m.geom(i).name.endswith('_collision')
              or m.geom(i).name.endswith('_0_collision')]
        self.feet_g = [m.geom(f'{S}_foot_collision').id for S in 'LR']
        # self-collision pairs: different bodies, not parent/child, separated at home
        d = mujoco.MjData(m); d.qpos[:] = m.qpos0; d.qpos[3:7] = [1, 0, 0, 0]
        for S in 'LR':
            for n, v in (('knee', 0.35), ('crank', 0.35)):
                d.qpos[m.jnt_qposadr[m.joint(f'PEL19_{S}_{n}_joint').id]] = v
        mujoco.mj_forward(m, d)
        self.pairs = []
        ft = np.zeros(6)
        for i in range(len(cg)):
            for k in range(i + 1, len(cg)):
                g1, g2 = cg[i], cg[k]
                b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
                if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1:
                    continue
                if mujoco.mj_geomDistance(m, d, g1, g2, 1.0, ft) < 0.01:
                    continue
                self.pairs.append((g1, g2))
        self.ground_g = [g for g in cg if g not in self.feet_g]
        # dof groups
        self.limited = [(m.jnt_dofadr[j], m.jnt_qposadr[j], *m.jnt_range[j])
                        for j in range(m.njnt) if m.jnt_limited[j] and m.jnt_type[j] == 3]
        vmax = np.full(m.nv, a.vmax); vmax[:3] = 3.0; vmax[3:6] = 8.0
        self.vmax = vmax
        print(f'{len(self.kp)} key points, {len(self.pairs)} self-collision pairs, nv {m.nv}')

    # ---- kinematics helpers
    def fk(self, q):
        self.d.qpos[:] = q; mujoco.mj_kinematics(self.m, self.d); mujoco.mj_comPos(self.m, self.d)

    def point(self, i):
        idx, kind, loc = self._kp_id[i]
        if kind == 'body':
            return self.d.xpos[idx] + self.d.xmat[idx].reshape(3, 3) @ loc, idx
        return self.d.geom_xpos[idx] + self.d.geom_xmat[idx].reshape(3, 3) @ loc, self.m.geom_bodyid[idx]

    def jac(self, p, body):
        jp = np.zeros((3, self.nv))
        if body > 0:
            mujoco.mj_jac(self.m, self.d, jp, None, p, body)
        return jp

    def robot_points(self):
        P, Jm = [], []
        for i in range(len(self.kp)):
            p, b = self.point(i); P.append(p); Jm.append(self.jac(p, b))
        return np.array(P), np.array(Jm)

    def sole_corners(self, k):
        g = self.feet_g[k]; R = self.d.geom_xmat[g].reshape(3, 3); c = self.d.geom_xpos[g]
        hx, hy, hz = FOOT_HALF
        return [c + R @ np.array([sx * hx, sy * hy, -hz]) for sx in (-1, 1) for sy in (-1, 1)], \
            self.m.geom_bodyid[g]

    def _qp_slack(self, H, g, G, h, A, b, lb, ub, w):
        """min 1/2 x'Hx + g'x + w/2 |s|^2 + w s,  G dq - s <= h,  s >= 0."""
        n, k = self.nv, len(h)
        if k == 0:
            x = qpsolvers.solve_qp(H, g, None, None, A, b, lb, ub, solver='daqp')
            return x, np.zeros(0)
        HH = np.zeros((n + k, n + k)); HH[:n, :n] = H; HH[n:, n:] = w * np.eye(k)
        gg = np.concatenate([g, w * np.ones(k)])
        GG = np.hstack([G, -np.eye(k)])
        AA = np.hstack([A, np.zeros((len(A), k))])
        LB = np.concatenate([lb, np.zeros(k)]); UB = np.concatenate([ub, np.full(k, 1.0)])
        x = qpsolvers.solve_qp(HH, gg, GG, h, AA, b, LB, UB, solver='daqp')
        return (None, None) if x is None else (x[:n], x[n:])

    def com_rows(self, margin):
        """COM xy inside the convex hull of the sole corners of the feet near the floor."""
        from scipy.spatial import ConvexHull
        pts = []
        for k in range(2):
            cs, _ = self.sole_corners(k)
            if min(c[2] for c in cs) < 0.03:
                pts += [c[:2] for c in cs]
        if len(pts) < 3:
            return [], []
        pts = np.array(pts); hull = ConvexHull(pts)
        com = self.d.subtree_com[1][:2].copy()
        jc = np.zeros((3, self.nv)); mujoco.mj_jacSubtreeCom(self.m, self.d, jc, 1)
        rows, hs = [], []
        for eq in hull.equations:  # n.x + c <= 0 inside
            n, c = eq[:2], eq[2]
            rows.append(n @ jc[:2]); hs.append(-(n @ com + c) - margin)
        return rows, hs

    def pelvis_rows(self, zmin, tilt_max_deg):
        """Extension (not in the paper): pelvis (base_link) height >= zmin and tilt from
        upright <= tilt_max. PANDORA's ankle pitch (+-25 deg) and knee torque cannot hold the
        human's deep squat, and the Laplacian alone tilts the pelvis ~47 deg."""
        rows, hs = [], []
        if zmin <= 0 and tilt_max_deg >= 180:
            return rows, hs
        b = 1  # base_link
        p = self.d.xpos[b].copy()
        jp = np.zeros((3, self.nv)); jr = np.zeros((3, self.nv))
        mujoco.mj_jac(self.m, self.d, jp, jr, p, b)
        if zmin > 0:  # z + Jz dq >= zmin
            rows.append(-jp[2]); hs.append(p[2] - zmin)
        if tilt_max_deg < 180:  # e_z + (w x e)_z >= cos(tilt), e = body z axis
            e = self.d.xmat[b].reshape(3, 3)[:, 2]
            gz = e[1] * jr[0] - e[0] * jr[1]
            rows.append(-gz); hs.append(e[2] - np.cos(np.radians(tilt_max_deg)))
        return rows, hs

    def foot_yaw(self, k):
        R = self.d.geom_xmat[self.feet_g[k]].reshape(3, 3)
        f = -R[:, 1]  # foot forward = -y
        return np.arctan2(f[1], f[0])

    def stance_target(self, k):
        return (self.d.geom_xpos[self.feet_g[k]][:2].copy(), self.foot_yaw(k))

    def ground_frame(self, j):
        """floor grid points around the (scaled) pelvis."""
        c = self.s * j[J['pelvis'], :2]
        n, sp = self.a.grid_n, self.a.grid_step
        g = (np.arange(n) - (n - 1) / 2) * sp
        X, Y = np.meshgrid(g, g)
        return np.stack([X.ravel() + c[0], Y.ravel() + c[1], np.zeros(n * n)], 1)

    # ---- one SQP solve
    def solve(self, j, q_prev, stance_tgt, first=False, flat=(False, False)):
        a, m = self.a, self.m
        src_h = self.s * human_points(j, self.kp_names)
        G = self.ground_frame(j)
        Psrc = np.vstack([src_h, G])
        L = laplacian(Psrc)
        Lsrc = L @ Psrc
        Nr = len(src_h)
        q = q_prev.copy()
        iters = a.first_iters if first else a.sqp_iters
        info = dict(relaxed=0)
        for it in range(iters):
            self.fk(q)
            Pr, Jr = self.robot_points()
            X = np.vstack([Pr, G])
            r0 = (L @ X - Lsrc).ravel()                     # (3N,)
            A = np.einsum('ik,kcv->icv', L[:, :Nr], Jr).reshape(-1, self.nv)  # (3N, nv)
            H = A.T @ A
            g = A.T @ r0
            # temporal smoothness ||q - q_prev||_Q (tangent space)
            dprev = np.zeros(self.nv)
            mujoco.mj_differentiatePos(m, dprev, 1.0, q_prev, q)  # q - q_prev
            ws = 0.0 if first else a.w_smooth
            H += (ws + a.damping) * np.eye(self.nv)
            g += ws * dprev
            # bounds: trust region, joint limits, velocity limits
            tr = a.trust * (3 if first else 1)
            lb = np.full(self.nv, -tr); ub = np.full(self.nv, tr)
            for dof, qa, lo, hi in self.limited:
                lb[dof] = max(lb[dof], lo - q[qa]); ub[dof] = min(ub[dof], hi - q[qa])
            if not first:
                vm = self.vmax / a.fps
                lb = np.maximum(lb, -vm - dprev); ub = np.minimum(ub, vm - dprev)
            lb = np.minimum(lb, ub)
            # equalities: closed loops (+ stance feet)
            Aeq, beq = [], []
            for e in range(m.neq):
                b1, b2 = m.eq_obj1id[e], m.eq_obj2id[e]
                p1 = self.d.xpos[b1] + self.d.xmat[b1].reshape(3, 3) @ m.eq_data[e, :3]
                p2 = self.d.xpos[b2] + self.d.xmat[b2].reshape(3, 3) @ m.eq_data[e, 3:6]
                Aeq.append(self.jac(p1, b1) - self.jac(p2, b2)); beq.append(p2 - p1)
            stick_A, stick_b = [], []
            for k, tgt in enumerate(stance_tgt):
                if tgt is None:
                    continue
                # hard no-slip: sole-centre xy + foot yaw (3 independent rows; xy of several
                # sole points is rank deficient and daqp then reports infeasible)
                gk = self.feet_g[k]; bk = m.geom_bodyid[gk]
                c = self.d.geom_xpos[gk].copy()
                jp = np.zeros((3, self.nv)); jr = np.zeros((3, self.nv))
                mujoco.mj_jac(m, self.d, jp, jr, c, bk)
                dyaw = (tgt[1] - self.foot_yaw(k) + np.pi) % (2 * np.pi) - np.pi
                stick_A += [jp[:2], jr[2:3]]; stick_b += [tgt[0] - c[:2], np.array([dyaw])]
                cs, _ = self.sole_corners(k)  # sole on the floor (cost)
                for cc in cs:
                    Jc = self.jac(cc, bk)[2]
                    H += a.w_floor * np.outer(Jc, Jc); g += a.w_floor * Jc * cc[2]
            for k in range(2):
                # hard flat stance foot (sole normal vertical): without it the Laplacian
                # left stance feet tilted 5-13 deg (ankle roll at +-15 deg), the robot then
                # stands on a sole edge and topples even when rigid (2026-12-01)
                if not flat[k]:
                    continue
                gk = self.feet_g[k]; bk = m.geom_bodyid[gk]
                e = self.d.geom_xmat[gk].reshape(3, 3)[:, 2]
                jr = np.zeros((3, self.nv)); mujoco.mj_jac(m, self.d, None, jr, self.d.geom_xpos[gk], bk)
                stick_A += [(e[2] * jr[1] - e[1] * jr[2])[None], (e[0] * jr[2] - e[2] * jr[0])[None]]
                stick_b += [np.array([-e[0]]), np.array([-e[1]])]
            # inequalities  Gx <= h
            Gi, hi_ = [], []
            for k in range(2):  # sole corners above the floor
                cs, b = self.sole_corners(k)
                for c in cs:
                    Gi.append(-self.jac(c, b)[2]); hi_.append(c[2])
            ft = np.zeros(6)
            act = a.coll_margin
            for g1, g2 in self.pairs + [(gg, self.floor) for gg in self.ground_g]:
                dist = mujoco.mj_geomDistance(m, self.d, g1, g2, act, ft)
                if dist >= act:
                    continue
                p1, p2 = ft[:3].copy(), ft[3:].copy()
                n = p2 - p1; nn = np.linalg.norm(n)
                if nn < 1e-9:
                    continue
                n = n / nn * (1 if dist >= 0 else -1)
                J1 = self.jac(p1, m.geom_bodyid[g1]); J2 = self.jac(p2, m.geom_bodyid[g2])
                Gi.append(-(n @ (J2 - J1))); hi_.append(dist - (0.0 if g2 == self.floor else a.min_dist))
            if a.com_support:  # extension (not in the paper): static balance
                Gi_c, hc = self.com_rows(a.com_margin)
                Gi += Gi_c; hi_ += hc
            Gi_p, hp = self.pelvis_rows(a.pelvis_min, a.pelvis_tilt_max)  # extension: feasibility
            Gi += Gi_p; hi_ += hp
            Gm = np.array(Gi) if Gi else np.zeros((0, self.nv)); hv = np.array(hi_)
            Ae = np.array(Aeq).reshape(-1, self.nv); be = np.array(beq).ravel()
            if stick_A:
                Ae = np.vstack([Ae, np.vstack(stick_A)]); be = np.concatenate([be] + stick_b)
            # collision rows get slacks s >= 0 (penalty w_slack): the linearised distance
            # rows can be mutually infeasible within one step; loops + foot sticking stay hard
            dq, slack = self._qp_slack(H, g, Gm, hv, Ae, be, lb, ub, a.w_slack)
            if dq is None and stick_A:  # sticking conflicts with joint/velocity bounds -> soft
                info['relaxed'] = 1
                ns = sum(len(x) for x in stick_b); Aloop = Ae[:-ns]; bloop = be[:-ns]
                As, bs = Ae[-ns:], be[-ns:]
                dq, slack = self._qp_slack(H + 1e3 * As.T @ As, g - 1e3 * As.T @ bs,
                                           Gm, hv, Aloop, bloop, lb, ub, a.w_slack)
            if dq is None:
                info['relaxed'] = 3
                break
            info['slack'] = max(info.get('slack', 0.0), float(slack.max()) if len(slack) else 0.0)
            mujoco.mj_integratePos(m, q, dq, 1.0)
            if np.abs(dq).max() < 1e-4:
                break
        self.fk(q)
        Pr, _ = self.robot_points()
        info['E'] = float(np.sum((L @ np.vstack([Pr, G]) - Lsrc) ** 2))
        return q, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('inp'); ap.add_argument('out')
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--end', type=int, default=-1)
    ap.add_argument('--sqp-iters', type=int, default=4)
    ap.add_argument('--first-iters', type=int, default=150)
    ap.add_argument('--w-smooth', type=float, default=0.05)
    ap.add_argument('--damping', type=float, default=1e-4)
    ap.add_argument('--trust', type=float, default=0.1, help='per-iteration |dq| bound')
    ap.add_argument('--vmax', type=float, default=10.0, help='joint velocity limit [rad/s]')
    ap.add_argument('--coll-margin', type=float, default=0.05, help='activate distance rows below [m]')
    ap.add_argument('--min-dist', type=float, default=0.0)
    ap.add_argument('--grid-n', type=int, default=5); ap.add_argument('--grid-step', type=float, default=0.25)
    ap.add_argument('--stance-vel', type=float, default=0.10)
    ap.add_argument('--stance-h', type=float, default=0.06)
    ap.add_argument('--no-stick', action='store_true', help='ablation: no foot-sticking constraint')
    ap.add_argument('--com-support', action='store_true',
                    help='extension: COM xy inside the stance support polygon (slack-penalised)')
    ap.add_argument('--com-margin', type=float, default=0.02)
    ap.add_argument('--no-flat-feet', dest='flat_feet', action='store_false', help='stance soles flat only as a cost')
    ap.add_argument('--pelvis-min', type=float, default=0.0, help='base_link height lower bound [m] (0: off)')
    ap.add_argument('--pelvis-tilt-max', type=float, default=180.0, help='base_link tilt from upright [deg]')
    ap.add_argument('--w-slack', type=float, default=1e4, help='collision slack penalty')
    ap.add_argument('--w-floor', type=float, default=50.0, help='stance sole height -> 0 cost')
    ap.add_argument('--scale', choices=['height', 'leg'], default='height')
    a = ap.parse_args()

    D = np.load(os.path.expanduser(a.inp)); joints = D['joints']; a.fps = float(D['fps'])
    end = len(joints) if a.end < 0 else a.end
    joints_all = joints; joints = joints[a.start:end]
    m = load_model(); om = Omni(m, a)
    # uniform scale human -> robot (floor z = 0 kept)
    d = om.d; d.qpos[:] = m.qpos0; mujoco.mj_kinematics(m, d)
    P = lambda n: d.xpos[m.body(n).id]
    if a.scale == 'leg':  # bone lengths (triangulated take2 bones vary 0.55-0.88 -> whole-clip median)
        robot_leg = np.linalg.norm(P('PEL19_L_knee') - P('PEL19_L_J3')) + \
            np.linalg.norm(P('PEL19_L_ankle_roll') - P('PEL19_L_knee'))
        human_leg = np.median(np.linalg.norm(joints_all[:, J['L_knee']] - joints_all[:, J['L_hip']], axis=-1)
                              + np.linalg.norm(joints_all[:, J['L_ankle']] - joints_all[:, J['L_knee']], axis=-1))
        om.s = robot_leg / human_leg
    else:  # paper: height ratio = standing shoulder height (robot home vs human p95)
        foot = m.geom('L_foot_collision').id
        sole = d.geom_xpos[foot][2] - FOOT_HALF[2]
        robot_sh = (P('arm_left_shoulder_roll')[2] + P('arm_right_shoulder_roll')[2]) / 2 - sole
        human_sh = np.percentile((joints_all[:, J['L_shoulder'], 2] + joints_all[:, J['R_shoulder'], 2]) / 2, 95)
        om.s = robot_sh / human_sh
    print(f'scale human->robot {om.s:.3f}')
    stance = compute_stance(joints_all, a.fps, a.stance_vel, a.stance_h)[a.start:end]
    print('stance fraction L/R', stance.mean(0).round(3), 'both', (stance.all(1)).mean().round(3))
    om.foot_pts = [[om.kp_names.index(f'{S}_{n}') for n in ('heel', 'bigtoe', 'smalltoe')] for S in 'LR']

    # initial guess: base above the scaled pelvis, heading from the human hips
    j0 = joints[0]
    x = j0[J['L_hip']] - j0[J['R_hip']]; x[2] = 0; x /= np.linalg.norm(x)
    fwd = np.cross([0, 0, 1], x)  # human forward
    Rh = np.stack([fwd, x, [0, 0, 1]], 1); Rb = Rh @ R0
    q = m.qpos0.copy()
    quat = np.zeros(4); mujoco.mju_mat2Quat(quat, Rb.ravel())
    q[:3] = [om.s * j0[J['pelvis'], 0], om.s * j0[J['pelvis'], 1], 0.91]; q[3:7] = quat
    for S in 'LR':
        for n, v in (('knee', 0.3), ('crank', 0.3)):
            q[m.jnt_qposadr[m.joint(f'PEL19_{S}_{n}_joint').id]] = v

    Q, infos, t0 = [], [], time.time()
    tgt = [None, None]
    for t in range(len(joints)):
        # stance targets: positions at stance onset (fixed while the foot stays in stance)
        if t > 0 and not a.no_stick:
            om.fk(q)
            for k in range(2):
                if stance[t, k] and stance[t - 1, k]:
                    if tgt[k] is None:
                        tgt[k] = om.stance_target(k)
                else:
                    tgt[k] = None
        fl = tuple(bool(x) for x in stance[t]) if a.flat_feet else (False, False)
        q, info = om.solve(joints[t], q, tgt if t > 0 else [None, None], first=(t == 0), flat=fl)
        info.setdefault('slack', 0.0); Q.append(q.copy()); infos.append(info)
        if t % 250 == 0:
            print(f'{t}/{len(joints)} {time.time() - t0:.0f}s E {info["E"]:.4f} relaxed {info["relaxed"]}',
                  flush=True)
    Q = np.array(Q)
    rel = np.array([i['relaxed'] for i in infos])
    names = [m.joint(i).name for i in range(1, m.njnt)]
    np.savez_compressed(a.out, qpos=Q, fps=a.fps, joint_names=names, s_leg=om.s,
                        joints=joints, stance=stance, energy=np.array([i['E'] for i in infos]),
                        relaxed=rel, slack=np.array([i['slack'] for i in infos]), args=str(vars(a)))
    print('saved', a.out, Q.shape, f'{(time.time() - t0) / len(joints) * 1000:.0f} ms/frame',
          'relaxed frames [%]:', {k: round(100 * np.mean(rel == k), 2) for k in (1, 3)},
          'collision slack >1mm frames [%%]: %.2f' % (100 * np.mean(np.array([i['slack'] for i in infos]) > 1e-3)))


if __name__ == '__main__':
    main()
