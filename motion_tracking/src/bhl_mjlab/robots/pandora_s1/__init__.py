"""PANDORA S1 (legs + 3-axis waist, 20 kg payload box as the upper body), 112 kg.

Source: URDF zip (pandora_s1_full_mechanism_20kg.urdf, 2026-11-16) converted by
~/humanoid_sim/pandora_s1/build_mjcf.py:
  - visuals and the 179 CAD collision meshes (388 MB) dropped; collision is
    primitives (foot boxes, shank / thigh capsules, pelvis box, payload box)
  - the 6 closed loops (knee four-bar, two ankle rods per leg) are connect
    equalities; knee / ankle pitch / ankle roll are passive and follow the motors
  - robot forward is -y, left is +x (base_link frame)

15 motors (mechanism_and_motor_parameters.json):
  DM-J10422P  100 Nm cont / 400 Nm peak   hip J1 (pitch), knee crank, waist roll/pitch
  DM-J10010L   40 Nm cont / 120 Nm peak   hip J2 / J3, ankle drives A / B, waist yaw
Effort limit = peak (hardware capability); the eval reports the time above the
continuous rating. Gains: 10 Hz natural frequency, damping ratio 2 on an assumed
reflected inertia (not measured; the source file says friction / rotor inertia are
placeholders): ~4e-4 / 7e-4 kg m^2 rotors x 22^2 / 10^2 -> armature 0.2 / 0.075,
kp 790 / 296. (A first guess of 0.05 / 0.02 gave kp 197 and a ~30 deg static sag
of the knee under the 112 kg body.)
"""

import os
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

XML = Path(__file__).parent / "pandora_s1.xml"
# Decimated CAD visual meshes, one STL per link (~/humanoid_sim/pandora_s1/build_cad_visual.py).
# Visual only (no contact, no mass). Off by default for training; PANDORA_CAD_VISUAL=1 turns it on.
CAD_DIR = Path(__file__).parent / "meshes_cad"


def cad_visual_default() -> bool:
  return os.environ.get("PANDORA_CAD_VISUAL", "0") == "1" and CAD_DIR.is_dir()
ANCHOR = "base_link"
FEET = ("PEL19_L_ankle_roll", "PEL19_R_ankle_roll")
TORSO = "upper_payload_20kg"
BODIES = (ANCHOR, "PEL19_L_J3", "PEL19_L_knee", "PEL19_L_ankle_roll",
          "PEL19_R_J3", "PEL19_R_knee", "PEL19_R_ankle_roll", "W_YAW", TORSO)
FOOT_GEOMS = r"^[LR]_foot_collision$"

_W = 2 * 3.14159 * 10.0  # 10 Hz


def _act(names, armature, peak):
  return BuiltinPositionActuatorCfg(
    target_names_expr=names, stiffness=armature * _W**2,
    damping=2 * 2.0 * armature * _W, effort_limit=peak, armature=armature)


ACT_BIG = _act(("PEL19_.*_J1_joint", "PEL19_.*_crank_joint", "W_ROLL_joint",
                "W_PITCH_joint"), 0.2, 400.0)
ACT_SMALL = _act(("PEL19_.*_J2_joint", "PEL19_.*_J3_joint",
                  "PEL19_.*_ankle_drive_[AB]_joint", "W_YAW_joint"), 0.075, 120.0)
CONTINUOUS_NM = {"J1": 100, "crank": 100, "W_ROLL": 100, "W_PITCH": 100,
                 "J2": 40, "J3": 40, "ankle_drive": 40, "W_YAW": 40}


# Bounding boxes of the URDF visual meshes of the waist links (link frames).
_WAIST_AABB = (
  ("W_FIXED", (-0.104, -0.271, 0.189), (0.104, 0.169, 0.523)),
  ("W_ROLL", (-0.109, -0.162, -0.096), (0.181, 0.191, 0.074)),
  ("W_PITCH", (-0.119, -0.08, -0.064), (0.1, 0.08, 0.101)),
  ("W_YAW", (-0.055, -0.055, -0.039), (0.055, 0.055, 0.035)),
)


def get_spec(extra_mass: float = 0.0, cad_visual: bool | None = None) -> mujoco.MjSpec:
  if cad_visual is None:
    cad_visual = cad_visual_default()
  spec = mujoco.MjSpec.from_file(str(XML))
  if extra_mass:  # unseen-condition test: heavier upper body
    spec.body(TORSO).mass += extra_mass
  for a in list(spec.actuators):
    spec.delete(a)
  for j in spec.joints:  # passive joints: small damping (URDF has placeholders)
    if j.type == mujoco.mjtJoint.mjJNT_HINGE and not any(
        k in j.name for k in ("J1", "J2", "J3", "crank", "drive", "W_")):
      j.damping = [0.1, 0, 0]
      j.armature = 0.001
  for e in spec.equalities:  # rigid loops under ~100 Nm (default solimp lets the
    e.solref = [0.01, 1.0]    # knee four-bar stretch ~5 mm and the knee buckle)
    e.solimp = [0.99, 0.999, 0.0001, 0.5, 2.0]
  if cad_visual:
    add_cad_visuals(spec)
  for body, lo, hi in ([] if cad_visual else _WAIST_AABB):  # placeholder boxes without CAD
    c = [(a + b) / 2 for a, b in zip(lo, hi)]; h = [(b - a) / 2 for a, b in zip(lo, hi)]
    spec.body(body).add_geom(name=f"{body}_visual", type=mujoco.mjtGeom.mjGEOM_BOX,
                             pos=c, size=h, contype=0, conaffinity=0, group=1,
                             density=0, rgba=[0.45, 0.47, 0.52, 1])
  base = spec.body(ANCHOR)
  base.add_site(name="imu", pos=[0, -0.05, 0.1])
  spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO,
                  objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
  spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
                  objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
  return spec


def add_cad_visuals(spec: mujoco.MjSpec) -> None:
  """Attach the CAD mesh of every link that is in the spec; hide the collision
  primitives from rendering (group 3) so the robot looks like the CAD model."""
  for f in sorted(CAD_DIR.glob("*.msh")):
    body = spec.body(f.stem)
    if body is None:
      continue
    spec.add_mesh(name=f"cad_{f.stem}", file=str(f))
    body.add_geom(name=f"{f.stem}_cad", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"cad_{f.stem}",
                  contype=0, conaffinity=0, group=1, density=0, rgba=[0.62, 0.64, 0.68, 1])
  for g in spec.geoms:
    if g.name.endswith("_collision"):
      g.group = 3


HOME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.915),
  joint_pos={".*_knee_joint": 0.1, ".*_crank_joint": 0.1, ".*_link_joint": -0.1,
             ".*": 0.0},
  joint_vel={".*": 0.0},
)

COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  contype=1,
  conaffinity=1,
  condim={FOOT_GEOMS: 3, ".*_collision": 1},
  priority={FOOT_GEOMS: 1, ".*": 0},
  friction={FOOT_GEOMS: (0.8,)},
)


def get_pandora_robot_cfg(extra_mass: float = 0.0) -> EntityCfg:
  # cad_visual follows PANDORA_CAD_VISUAL at spec build time (eval / video only)
  return EntityCfg(
    init_state=HOME,
    collisions=(COLLISION,),
    spec_fn=lambda: get_spec(extra_mass),
    articulation=EntityArticulationInfoCfg(actuators=(ACT_BIG, ACT_SMALL),
                                           soft_joint_pos_limit_factor=0.9),
  )


def action_scale() -> dict[str, float]:
  out = {}
  for a in (ACT_BIG, ACT_SMALL):
    assert a.effort_limit is not None
    for n in a.target_names_expr:
      out[n] = 0.25 * a.effort_limit / a.stiffness
  return out
