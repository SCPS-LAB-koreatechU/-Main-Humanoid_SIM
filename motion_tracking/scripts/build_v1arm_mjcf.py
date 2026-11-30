"""v1arm URDF (the model used for real-robot control) -> MJCF for mjlab.

Source: ~/teleop/ros2_ws/src/berkeley_humanoid_lite_description/urdf/
berkeley_humanoid_lite_v1arm.urdf (DexHand V1 forearm + 3-axis wrist on the BHL
arm; elbow-roll zero frame as in the control PC copy). Meshes are copied next to
the output so the MJCF is self-contained.

  cd ~/mjlab && uv run python ~/humanoid_sim/motion_tracking/scripts/build_v1arm_mjcf.py
"""

import re
import shutil
from pathlib import Path

import mujoco
import numpy as np
import xml.etree.ElementTree as ET

PKG = Path("~/teleop/ros2_ws/src/berkeley_humanoid_lite_description").expanduser()
SRC = PKG / "urdf/berkeley_humanoid_lite_v1arm.urdf"
OUT = Path(__file__).resolve().parents[1] / "src/bhl_mjlab/robots/bhl_v1arm"


def fix_inertia(txt: str, floor: float = 1e-8) -> str:
  """Some finger-tip links have degenerate inertia; floor the eigenvalues."""
  root = ET.fromstring(txt)
  for ine in root.iter("inertia"):
    k = ["ixx", "ixy", "ixz", "iyy", "iyz", "izz"]
    v = {n: float(ine.get(n, 0)) for n in k}
    i = np.array([[v["ixx"], v["ixy"], v["ixz"]], [v["ixy"], v["iyy"], v["iyz"]],
                  [v["ixz"], v["iyz"], v["izz"]]])
    w, q = np.linalg.eigh(i)
    w = np.maximum(w, floor)
    # triangle inequality for a physical inertia
    for a in range(3):
      b, c = [x for x in range(3) if x != a]
      w[a] = min(w[a], w[b] + w[c]) if w[a] > w[b] + w[c] else w[a]
    i = q @ np.diag(w) @ q.T
    for n, (r, c) in zip(k, [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]):
      ine.set(n, f"{i[r, c]:.10g}")
  return ET.tostring(root, encoding="unicode")


def main() -> None:
  txt = SRC.read_text()
  mesh_dir = OUT / "meshes"
  mesh_dir.mkdir(parents=True, exist_ok=True)

  def sub(m: re.Match) -> str:
    rel = m.group(1)
    flat = rel.replace("/", "__")
    shutil.copy(PKG / rel, mesh_dir / flat)
    return f'filename="{flat}"'

  txt = re.sub(r'filename="package://berkeley_humanoid_lite_description/([^"]+)"', sub, txt)
  txt = fix_inertia(txt)
  hint = (f'<mujoco><compiler meshdir="{mesh_dir}" discardvisual="false" '
          'fusestatic="false" balanceinertia="true"/></mujoco>')
  txt = re.sub(r"(<robot[^>]*>)", r"\1" + hint, txt, count=1)
  tmp = OUT / "_v1arm.urdf"
  tmp.write_text(txt)
  m = mujoco.MjModel.from_xml_path(str(tmp))
  mujoco.mj_saveLastXML(str(OUT / "v1arm_raw.xml"), m)
  tmp.unlink()
  print(f"nbody {m.nbody} njnt {m.njnt} ngeom {m.ngeom} mass {m.body_mass.sum():.2f}")


if __name__ == "__main__":
  main()
