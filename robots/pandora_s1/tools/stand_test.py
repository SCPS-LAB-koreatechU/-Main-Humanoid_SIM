"""PANDORA S1 학습용 모델 불러오기·서 있기·IMU 시험 (Isaac Lab 3.0 / Isaac Sim 6.2).

    cd ~/IsaacLab-3.0
    uv run python ~/humanoid_sim/robots/pandora_s1/tools/stand_test.py --seconds 5            # 헤드리스
    uv run python ~/humanoid_sim/robots/pandora_s1/tools/stand_test.py --viz kit              # 창 띄우기

영점 자세 PD 유지로 지면에 세워 두고, 루트 높이·기울기·IMU(가속도/각속도)를 출력한다.
"""
import argparse
import os

from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils import instantiate

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_USD = os.path.join(os.path.dirname(HERE), 'train', 'usd', 'pandora_s1_train', 'pandora_s1_train.usda')

parser = argparse.ArgumentParser()
parser.add_argument('--usd', default=DEFAULT_USD)
parser.add_argument('--seconds', type=float, default=5.0)
parser.add_argument('--num_envs', type=int, default=1)
parser.add_argument('--height', type=float, default=0.93, help='시작 루트 높이 [m] (원본 0.912)')
parser.add_argument('--ankle-kp', type=float, default=800.0)
parser.add_argument('--ankle-kd', type=float, default=20.0)
parser.add_argument('--ankle-effort', type=float, default=94.0)
parser.add_argument('--pos-iters', type=int, default=32,
                    help='PhysX 위치 반복 횟수. 몸 112 kg 대 발 2 kg 질량비 때문에 16 이하면 PD 가 덜 수렴해 넘어짐')
parser.add_argument('--dt', type=float, default=1 / 200)
parser.add_argument('--debug', action='store_true', help='관절 각도·토크 출력')
add_launcher_args(parser)
args = parser.parse_args()

import math  # noqa: E402

import torch  # noqa: E402
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.assets.articulation import ArticulationCfg  # noqa: E402
from isaaclab.scene import InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import ImuCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

PANDORA_CFG = ArticulationCfg(
    prim_path='{ENV_REGEX_NS}/Robot',
    spawn=sim_utils.UsdFileCfg(
        usd_path=args.usd,
        activate_contact_sensors=False,
        rigid_props=PhysxRigidBodyCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        articulation_props=PhysxArticulationCfg(enabled_self_collisions=False,
                                                solver_position_iteration_count=args.pos_iters,
                                                solver_velocity_iteration_count=4),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, args.height), joint_pos={'.*': 0.0}),
    # 발목 강성: 역진자 중력 강성 m*g*h ~ 112*9.81*0.88 ~ 970 Nm/rad 를 두 발목이 넘어야 선다
    actuators={
        # 연속 토크 기준 (peak 는 J1/무릎 400, J2/J3/허리yaw 120)
        'hip_pitch_knee': ImplicitActuatorCfg(joint_names_expr=['.*_J1_joint', '.*_knee_joint'],
                                              effort_limit_sim=100.0, stiffness=600.0, damping=15.0),
        'hip_roll_yaw': ImplicitActuatorCfg(joint_names_expr=['.*_J2_joint', '.*_J3_joint'],
                                            effort_limit_sim=40.0, stiffness=300.0, damping=8.0),
        'ankle': ImplicitActuatorCfg(joint_names_expr=['.*_ankle_pitch_joint', '.*_ankle_roll_joint'],
                                     effort_limit_sim=args.ankle_effort, stiffness=args.ankle_kp,
                                     damping=args.ankle_kd),
        'waist': ImplicitActuatorCfg(joint_names_expr=['W_.*_joint'],
                                     effort_limit_sim=40.0, stiffness=400.0, damping=10.0),
    },
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path='/World/ground', spawn=sim_utils.GroundPlaneCfg())
    light = AssetBaseCfg(prim_path='/World/light', spawn=sim_utils.DomeLightCfg(intensity=3000.0))
    robot = PANDORA_CFG
    imu = ImuCfg(prim_path='{ENV_REGEX_NS}/Robot/.*imu_link')


def tilt_deg(q_xyzw):
    # 몸통 z 축과 world z 축 사이 각
    x, y, z, w = q_xyzw.unbind(-1)
    zz = 1 - 2 * (x * x + y * y)
    return torch.rad2deg(torch.acos(zz.clamp(-1, 1)))


def main():
    sim_cfg = sim_utils.SimulationCfg(dt=args.dt, device=args.device)
    with launch_simulation(sim_cfg, args):
        sim = sim_utils.SimulationContext(sim_cfg)
        sim.set_camera_view([2.5, 2.5, 1.5], [0.0, 0.0, 0.6])
        scene = instantiate(SceneCfg(num_envs=args.num_envs, env_spacing=2.5))
        sim.reset()
        robot, imu = scene['robot'], scene['imu']
        print('[stand_test] joints:', robot.joint_names, flush=True)
        print('[stand_test] bodies:', robot.body_names, flush=True)
        import warp as wp
        masses = wp.to_torch(robot.root_view.get_masses())
        print(f'[stand_test] total mass {float(masses.sum()) / args.num_envs:.2f} kg', flush=True)
        dt = sim.get_physics_dt()
        target = robot.data.default_joint_pos.torch.clone()
        steps = int(args.seconds / dt)
        for k in range(steps + 1):
            robot.set_joint_position_target_index(target=target)
            scene.write_data_to_sim()
            sim.step()
            scene.update(dt)
            if k % int(0.5 / dt) == 0:
                pos = robot.data.root_pos_w.torch[0]
                quat = robot.data.root_quat_w.torch[0]
                acc = imu.data.lin_acc_b.torch[0]
                gyr = imu.data.ang_vel_b.torch[0]
                print(f'[stand_test] t={k * dt:4.1f}s z={pos[2]:.3f} m tilt={float(tilt_deg(quat)):5.1f}° '
                      f'imu acc=({acc[0]:+.2f},{acc[1]:+.2f},{acc[2]:+.2f}) |a|={float(acc.norm()):.2f} '
                      f'gyro=({gyr[0]:+.2f},{gyr[1]:+.2f},{gyr[2]:+.2f})', flush=True)
                if args.debug:
                    q = robot.data.joint_pos.torch[0]
                    tau = robot.data.applied_torque.torch[0]
                    print('    q[deg] ' + ' '.join(f'{n.replace("PEL19_", "").replace("_joint", "")}={float(v):+.1f}'
                                                 for n, v in zip(robot.joint_names, torch.rad2deg(q))), flush=True)
                    fi = [robot.body_names.index(n) for n in ('PEL19_L_ankle_roll', 'PEL19_R_ankle_roll')]
                    fq = robot.data.body_quat_w.torch[0, fi]
                    fp = robot.data.body_pos_w.torch[0, fi]
                    com = robot.data.root_com_pos_w.torch[0] if hasattr(robot.data, 'root_com_pos_w') else None
                    print(f'    foot tilt L={float(tilt_deg(fq[0])):.1f} R={float(tilt_deg(fq[1])):.1f} deg, '
                          f'foot xyz L={[round(float(x), 3) for x in fp[0]]}, base xyz={[round(float(x), 3) for x in pos]}', flush=True)
                    import warp as wp
                    m = wp.to_torch(robot.root_view.get_masses())[0].to(fp.device)
                    bc = robot.data.body_com_pos_w.torch[0]
                    c = (m[:, None] * bc).sum(0) / m.sum()
                    print(f'    COM xyz={[round(float(x), 3) for x in c]}  (ankle L y={float(fp[0, 1]):.3f})', flush=True)
                    rv = robot.root_view
                    kp = wp.to_torch(rv.get_dof_stiffnesses())[0]
                    mf = wp.to_torch(rv.get_dof_max_forces())[0]
                    pf = wp.to_torch(rv.get_dof_projected_joint_forces())[0]
                    if k == 0:
                        print('    sim kp ' + ' '.join(f'{float(v):.0f}' for v in kp), flush=True)
                        print('    sim maxF ' + ' '.join(f'{float(v):.0f}' for v in mf), flush=True)
                    print('    physx  ' + ' '.join(f'{float(v):+.0f}' for v in pf), flush=True)
                    print('    tau    ' + ' '.join(f'{float(v):+.0f}' for v in tau), flush=True)
        z = float(robot.data.root_pos_w.torch[0, 2])
        t = float(tilt_deg(robot.data.root_quat_w.torch[0]))
        print(f'[stand_test] RESULT {"STANDING" if z > 0.8 and t < 15 else "FELL"} z={z:.3f} tilt={t:.1f}', flush=True)


if __name__ == '__main__':
    main()
