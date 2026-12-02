"""Doosan tool flange (ISO 9409-1-50-4-M6) -> DexHand V1 forearm cuff adapter. CadQuery, mm.

  uv run --no-project --python 3.11 --with cadquery python make_doosan_adapter.py [out_dir]
  -> doosan_dexhand_adapter.step / .stl (+ prints mass for PLA/PETG/Al)

Robot side (bottom, z = 0 is the flange face):
  Ø63 plate, Ø31.5 centering spigot into the flange recess, 4 x M6 clearance on PCD 50 at 45°+90k
  with counterbores from the collar side (bolt heads sit inside the collar, 0.9 mm notches in the collar
  wall let the Ø10 heads pass; tightened before the cuff goes on), Ø6 dowel hole on PCD 50 at 0°.
  !! Flange numbers are ISO 9409-1-50-4-M6 nominal (Doosan training material; flange OD 63 and a
     ~Ø32 recess also measured on the official A0509/H2017 link_6 meshes). MEASURE THE REAL FLANGE
     (recess Ø and depth, dowel angle) before printing and edit the parameters below.
Hand side (top): identical to the BHL adapter that is already proven on the robot
  (~/Berkeley-Humanoid-Lite/cad/make_adapter_step.py): Ø84 end-stop floor, Ø69.2/59.2 collar into the
  cuff (ID 70.0), 4 radial Ø2.6 pilots (M3 self-tap) 6 mm above the floor at 0°+90k (BHL: 45°+90k).
The cuff seats on the floor at z = PLATE_H + FLOOR_H = 12 mm -> forearm frame = flange + 12 mm.
"""
import math
import sys
from pathlib import Path

import cadquery as cq

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent

# ---- robot side (ISO 9409-1-50-4-M6 nominal, verify on the robot) ----
PLATE_D, PLATE_H = 63.0, 8.0
SPIGOT_D, SPIGOT_H = 31.3, 4.0        # nominal Ø31.5 h7 recess; -0.2 mm print clearance, shallow
PCD, M6_CLEAR, M6_CBORE_D, M6_CBORE_DEPTH = 50.0, 6.6, 11.0, 6.5
BOLT_ANGLES = (45, 135, 225, 315)
DOWEL_D, DOWEL_ANGLE = 6.1, 0.0       # Ø6 H7 pin, +0.1 print clearance
# ---- hand side (same as BHL adapter) ----
FLOOR_D, FLOOR_H = 84.0, 4.0
COLLAR_OD, COLLAR_ID, COLLAR_H = 69.2, 59.2, 12.0
PILOT_D, PILOT_ABOVE_FLOOR, PILOT_ANGLES = 2.6, 6.0, (0, 90, 180, 270)   # BHL uses 45°+90k; moved off the bolt notches
CABLE_D = 14.0                         # centre pass-through for the hand cable / servo bus

z_floor_top = PLATE_H + FLOOR_H        # 12
z_top = z_floor_top + COLLAR_H         # 24

body = (cq.Workplane('XY').circle(PLATE_D / 2).extrude(PLATE_H)
        .faces('>Z').workplane().circle(FLOOR_D / 2).extrude(FLOOR_H)
        .faces('>Z').workplane().circle(COLLAR_OD / 2).extrude(COLLAR_H))
body = body.union(cq.Workplane('XY').workplane(offset=-SPIGOT_H).circle(SPIGOT_D / 2).extrude(SPIGOT_H))
# collar bore down to the floor top
body = body.cut(cq.Workplane('XY').workplane(offset=z_floor_top).circle(COLLAR_ID / 2).extrude(COLLAR_H + 1))
# cable pass-through
body = body.cut(cq.Workplane('XY').workplane(offset=-SPIGOT_H - 1).circle(CABLE_D / 2).extrude(z_top + SPIGOT_H + 2))
for a in BOLT_ANGLES:
    x, y = PCD / 2 * math.cos(math.radians(a)), PCD / 2 * math.sin(math.radians(a))
    body = body.cut(cq.Workplane('XY').workplane(offset=-SPIGOT_H - 1).center(x, y)
                    .circle(M6_CLEAR / 2).extrude(z_floor_top + SPIGOT_H + 2))
    # counterbore + a vertical notch through the collar wall so the Ø10 head and the hex key pass from above
    body = body.cut(cq.Workplane('XY').workplane(offset=z_floor_top - M6_CBORE_DEPTH).center(x, y)
                    .circle(M6_CBORE_D / 2).extrude(M6_CBORE_DEPTH + COLLAR_H + 1))
x, y = PCD / 2 * math.cos(math.radians(DOWEL_ANGLE)), PCD / 2 * math.sin(math.radians(DOWEL_ANGLE))
body = body.cut(cq.Workplane('XY').workplane(offset=-1).center(x, y).circle(DOWEL_D / 2).extrude(6 + 1))
for ang in PILOT_ANGLES:
    pil = (cq.Workplane('YZ').workplane(offset=COLLAR_ID / 2 - 2)
           .center(0, z_floor_top + PILOT_ABOVE_FLOOR).circle(PILOT_D / 2)
           .extrude(COLLAR_OD / 2 - COLLAR_ID / 2 + 6))
    body = body.cut(pil.rotate((0, 0, 0), (0, 0, 1), ang))

# PCD 50 + Ø11 counterbore reaches r 30.5 > collar bore r 29.6 -> the notches thin the collar wall locally
head_outer = PCD / 2 + M6_CBORE_D / 2
notch_wall = COLLAR_OD / 2 - head_outer
assert notch_wall >= 3.0, f'collar wall at the bolt notch only {notch_wall:.1f} mm'

vol_cm3 = body.val().Volume() / 1000.0
OUT.mkdir(parents=True, exist_ok=True)
cq.exporters.export(body, str(OUT / 'doosan_dexhand_adapter.step'))
cq.exporters.export(body, str(OUT / 'doosan_dexhand_adapter.stl'), tolerance=0.01, angularTolerance=0.1)
print(f'volume {vol_cm3:.1f} cm3 -> solid PLA {vol_cm3 * 1.24:.0f} g, PETG {vol_cm3 * 1.27:.0f} g, Al6061 {vol_cm3 * 2.70:.0f} g')
print(f'height {z_top + SPIGOT_H:.0f} mm (spigot {SPIGOT_H} + plate {PLATE_H} + floor {FLOOR_H} + collar {COLLAR_H}), '
      f'cuff seat at flange + {z_floor_top:.0f} mm')
print(f'collar wall at bolt notches {notch_wall:.1f} mm (elsewhere {(COLLAR_OD - COLLAR_ID) / 2:.1f}), '
      f'under-head material {z_floor_top - M6_CBORE_DEPTH:.1f} mm')
print('wrote', OUT / 'doosan_dexhand_adapter.step', OUT / 'doosan_dexhand_adapter.stl')
