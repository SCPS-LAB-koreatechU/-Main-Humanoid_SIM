"""PANDORA S1 URDF -> MJCF for RL (mjlab).

- visuals and the 179 CAD collision meshes (388 MB) are dropped; collision is
  primitives: foot boxes, shank/thigh capsules, pelvis box, the 20 kg payload box
- the 6 closed loops (knee four-bar, 2x ankle rods per leg) become connect equalities
- 15 motors, effort = continuous rating (mechanism_and_motor_parameters.json)
usage: python build_mjcf.py <urdf> <out.xml>
"""
import json, re, sys
from pathlib import Path
import mujoco
src = Path(sys.argv[1]); out = Path(sys.argv[2])
import xml.etree.ElementTree as ET
root = ET.parse(src).getroot()
for l in root.findall('link'):
  for tag in ('visual', 'collision'):
    for e in l.findall(tag):
      if tag == 'visual' or e.find('geometry/mesh') is not None:
        l.remove(e)
txt = ET.tostring(root, encoding='unicode')
txt = txt.replace('<mujoco />', '<mujoco><compiler discardvisual="true" fusestatic="false" balanceinertia="true"/></mujoco>')
spec = mujoco.MjSpec.from_string(txt)
P = json.load(open(src.parent / 'mechanism_and_motor_parameters.json'))
spec.body('base_link').add_freejoint(name='root')
for s in 'LR':
  spec.body(f'PEL19_{s}_ankle_roll').add_geom(name=f'{s}_foot_collision', type=mujoco.mjtGeom.mjGEOM_BOX,
      pos=[0, -0.035, -0.066], size=[0.066, 0.14, 0.01])
  spec.body(f'PEL19_{s}_knee').add_geom(name=f'{s}_shank_collision', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[0, 0, -0.05, 0, 0, -0.36], size=[0.05, 0, 0])
  spec.body(f'PEL19_{s}_J3').add_geom(name=f'{s}_thigh_collision', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
      fromto=[0, 0, -0.05, 0, 0, -0.28], size=[0.06, 0, 0])
spec.body('base_link').add_geom(name='pelvis_collision', type=mujoco.mjtGeom.mjGEOM_BOX,
    pos=[0, -0.09, 0.1], size=[0.2, 0.11, 0.1])
for g in spec.geoms:
  if g.parent.name == 'upper_payload_20kg': g.name = 'payload_collision'
for L in P['closed_loops']:
  e = spec.add_equality(type=mujoco.mjtEq.mjEQ_CONNECT, name=L['name'],
                        name1=L['link1'], name2=L['link2'], objtype=mujoco.mjtObj.mjOBJ_BODY)
  e.data[:3] = L['point1_local_m']
for n, a in P['actuators'].items():
  t = a['continuous_output_Nm']
  spec.add_actuator(name=n.replace('_joint', ''), target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                    forcelimited=True, forcerange=[-t, t])
spec.option.timestep = 0.002
m = spec.compile()
out.write_text(spec.to_xml())
print('nq', m.nq, 'nv', m.nv, 'nu', m.nu, 'neq', m.neq, 'ngeom', m.ngeom, 'mass', round(sum(m.body_mass), 2))
