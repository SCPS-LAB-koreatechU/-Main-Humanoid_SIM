"""Build the mjlab-ready BHL (22 DOF, no hands) MJCF from the official asset.

- Names every collision geom (<body>_collision, feet: {left,right}_foot_collision)
- Drops the <motor> actuators (mjlab adds actuators from the robot config)
- Copies the BHL body meshes next to the XML (meshes/ is git-ignored)

Run with any Python that has mujoco:
  python3 tools/build_bhl_mjcf.py
"""

import argparse
import shutil
from pathlib import Path

import mujoco

HOME = Path.home()
DEFAULT_SRC = (
  HOME / "Berkeley-Humanoid-Lite/source/berkeley_humanoid_lite_assets/data/robots"
  "/berkeley_humanoid/berkeley_humanoid_lite/mjcf/berkeley_humanoid_lite.xml"
)
DEFAULT_MESHES = HOME / "berkeley_humanoid_lite_dexhand/meshes_slim"
OUT_DIR = Path(__file__).resolve().parents[1] / "src/bhl_mjlab/robots/bhl"


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
  ap.add_argument("--meshes", type=Path, default=DEFAULT_MESHES)
  args = ap.parse_args()

  spec = mujoco.MjSpec.from_file(str(args.src))
  spec.modelname = "bhl"

  for act in list(spec.actuators):
    spec.delete(act)

  for body in spec.bodies:
    cols = [g for g in body.geoms if g.group == 3]
    for i, g in enumerate(cols):
      if body.name.endswith("ankle_roll"):
        side = "left" if "left" in body.name else "right"
        g.name = f"{side}_foot_collision"
      else:
        g.name = f"{body.name}_collision" + (f"{i}" if i else "")

  # IMU sensors expected by the mjlab tracking task ("robot/imu_*").
  site = mujoco.mjtObj.mjOBJ_SITE
  spec.add_sensor(
    name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=site, objname="imu"
  )
  spec.add_sensor(
    name="imu_lin_vel",
    type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
    objtype=site,
    objname="imu",
  )
  spec.add_sensor(
    name="imu_lin_acc",
    type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
    objtype=site,
    objname="imu",
  )

  # Copy meshes referenced by the model.
  mesh_out = OUT_DIR / "meshes"
  mesh_out.mkdir(parents=True, exist_ok=True)
  for m in spec.meshes:
    name = Path(m.file).name
    shutil.copy2(args.meshes / name, mesh_out / name)
    m.file = name

  spec.meshdir = str(mesh_out)
  xml = spec.to_xml().replace(f'meshdir="{mesh_out}/"', 'meshdir="meshes/"')
  (OUT_DIR / "bhl.xml").write_text(xml)

  model = mujoco.MjModel.from_xml_path(str(OUT_DIR / "bhl.xml"))
  print(f"wrote {OUT_DIR / 'bhl.xml'}: nq={model.nq} nv={model.nv} nu={model.nu}")
  print("joints:", [model.joint(i).name for i in range(model.njnt)])
  print("collision geoms:", [model.geom(i).name for i in range(model.ngeom)
                             if model.geom(i).name])


if __name__ == "__main__":
  main()
