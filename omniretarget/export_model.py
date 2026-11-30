"""Export the mjlab pandora_arm robot (PANDORA S1 legs/waist + BHL v1arm upper body)
to a plain MJCF so the retargeter can run outside the mjlab venv (needs mink/daqp).

  cd ~/mjlab && uv run python ~/humanoid_sim/omniretarget/export_model.py [--cad]
  --cad: also attach the PANDORA CAD visual meshes -> models/pandora_v1arm_cad.xml (rendering)
"""
import glob
import os
import re
import sys

import mujoco

from bhl_mjlab.robots.pandora_v1arm import get_spec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'models/pandora_v1arm.xml')
ROBOTS = os.path.join(HERE, '../motion_tracking/src/bhl_mjlab/robots')


def main():
    global OUT
    cad = '--cad' in sys.argv
    if cad:
        OUT = OUT.replace('.xml', '_cad.xml')
    spec = get_spec(cad_visual=cad); m0 = spec.compile()
    xml = spec.to_xml()
    idx = {}
    for p in sorted(glob.glob(ROBOTS + '/pandora_s1/meshes_cad/*.stl')) + glob.glob(ROBOTS + '/**/*.stl', recursive=True) + glob.glob(ROBOTS + '/**/*.STL', recursive=True):
        idx.setdefault(os.path.basename(p), p)
    miss = []

    def rep(mo):
        b = os.path.basename(mo.group(1))
        if b in idx:
            return 'file="%s"' % os.path.relpath(idx[b], os.path.dirname(OUT))
        miss.append(b); return mo.group(0)
    xml = re.sub(r'file="([^"]+)"', rep, xml)
    xml = re.sub(r'meshdir="[^"]*"', '', xml)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w').write(xml)
    m = mujoco.MjModel.from_xml_path(OUT)
    assert not miss, miss
    print('wrote', OUT, 'nq', m.nq, 'mass diff [kg]', abs(m.body_mass.sum() - m0.body_mass.sum()))


if __name__ == '__main__':
    main()
