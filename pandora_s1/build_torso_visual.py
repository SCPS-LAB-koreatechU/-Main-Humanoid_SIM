"""BHL v1arm torso visual without the two hip-roll motor housings of the old BHL legs
(unused on the PANDORA legs). Drops every connected part that reaches below the torso
frame's bottom rail (z < -0.108 m in the mesh frame).
  python3 build_torso_visual.py"""
from pathlib import Path
import trimesh
R = Path(__file__).resolve().parents[1] / 'motion_tracking/src/bhl_mjlab/robots'
SRC = R / 'bhl_v1arm/meshes/meshes__base_visual.stl'
OUT = R / 'pandora_v1arm/meshes/torso_visual_nohip.stl'
parts = trimesh.load(SRC).split(only_watertight=False)
keep = trimesh.util.concatenate([p for p in parts if p.bounds[0, 2] > -0.108])
OUT.parent.mkdir(exist_ok=True); keep.export(OUT)
print('wrote', OUT, 'faces', len(keep.faces))
