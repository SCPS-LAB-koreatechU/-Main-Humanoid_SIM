"""PANDORA S1 URDF CAD visual meshes -> one MuJoCo binary .msh per link (visual only).

Each CAD part is welded (exact duplicate vertices, 10 um) and decimated on its own with
quadric edge collapse (fast_simplification) to KEEP of its faces; parts under FLOOR faces
are kept as they are. The parts of a link are then concatenated without further
decimation. Decimating a whole merged link (an earlier version: 2 % of the faces) or
capping big parts tore the plates and gears apart -> lumpy look.

  python3 build_cad_visual.py [keep=0.25] [floor=300]
Source: ~/Downloads/URDF_1/URDF (pandora_s1_full_mechanism_20kg.urdf, 2457 OBJ, 11.3 M faces).
"""
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification
import numpy as np
from scipy.spatial.transform import Rotation as Rot

U = Path('/home/scps-ubuntu1/Downloads/URDF_1/URDF')
OUT = Path(__file__).resolve().parents[1] / 'motion_tracking/src/bhl_mjlab/robots/pandora_s1/meshes_cad'
KEEP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25
FLOOR = int(sys.argv[2]) if len(sys.argv) > 2 else 300
# pelvis and waist sit at camera height and have the big round motor covers: keep more detail
KEEP_LINK = {'base_link': 0.6, 'PEL19_L_J1': 0.6, 'PEL19_R_J1': 0.6, 'W_FIXED': 0.6, 'W_ROLL': 0.6, 'W_PITCH': 0.6, 'W_YAW': 0.6}


def load_obj(p):
    V, F = [], []
    with open(p) as f:
        for line in f:
            if line.startswith('v '):
                V.append(line.split()[1:4])
            elif line.startswith('f '):
                i = [int(x.split('/')[0]) for x in line.split()[1:]]
                F += [(i[0], i[k], i[k + 1]) for k in range(1, len(i) - 1)]
    return np.asarray(V, np.float64), np.asarray(F, np.int64) - 1


def weld(V, F, tol=1e-5):
    _, first, inv = np.unique(np.round(V / tol).astype(np.int64), axis=0,
                              return_index=True, return_inverse=True)
    F = inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[first], F


def decimate(V, F, keep=KEEP):
    V, F = weld(V, F)
    if len(F) <= FLOOR:
        return V, F
    V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32),
                                          target_count=max(FLOOR, int(len(F) * keep)))
    return (V2, F2) if len(F2) else (V, F)


def write_msh(p, V, F):
    with open(p, 'wb') as f:  # MuJoCo binary mesh: nvert, nnormal, ntexcoord, nface
        f.write(struct.pack('<4i', len(V), 0, 0, len(F)))
        f.write(np.asarray(V, '<f4').tobytes()); f.write(np.asarray(F, '<i4').tobytes())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in list(OUT.glob('*.stl')) + list(OUT.glob('*.msh')):
        old.unlink()
    tot0 = tot = 0
    for L in ET.parse(U / 'pandora_s1_full_mechanism_20kg.urdf').getroot().findall('link'):
        Vs, Fs, off, n0 = [], [], 0, 0
        for v in L.findall('visual'):
            mesh = v.find('geometry/mesh')
            if mesh is None:
                continue
            o = v.find('origin')
            xyz = np.array((o.get('xyz', '0 0 0') if o is not None else '0 0 0').split(), float)
            rpy = np.array((o.get('rpy', '0 0 0') if o is not None else '0 0 0').split(), float)
            V, F = load_obj(U / mesh.get('filename')); n0 += len(F)
            V = Rot.from_euler('xyz', rpy).apply(V * np.array((mesh.get('scale') or '1 1 1').split(), float)) + xyz
            V, F = decimate(V, F, KEEP_LINK.get(L.get('name'), KEEP))
            if len(F):
                Vs.append(V); Fs.append(F + off); off += len(V)
        if not Vs:
            continue
        V, F = np.concatenate(Vs), np.concatenate(Fs)
        write_msh(OUT / f"{L.get('name')}.msh", V, F)
        tot0 += n0; tot += len(F)
        print(f"{L.get('name'):28s} faces {n0:8d} -> {len(F):7d}")
    print(f'total faces {tot0} -> {tot} ({100 * tot / tot0:.0f} %)')


if __name__ == '__main__':
    main()
