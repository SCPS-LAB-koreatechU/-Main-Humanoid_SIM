"""Merge the PANDORA S1 URDF CAD visual meshes per link and decimate them (quadric
edge collapse on the merged link mesh, fast_simplification) into one binary STL per link for
rendering (visual only, no physics).
  python3 build_cad_visual.py [max_faces_per_link=40000]"""
import struct, sys, numpy as np, xml.etree.ElementTree as ET
from pathlib import Path
from scipy.spatial.transform import Rotation as Rot
U = Path('/home/scps-ubuntu1/Downloads/URDF_1/URDF')
OUT = Path(__file__).resolve().parents[1] / 'motion_tracking/src/bhl_mjlab/robots/pandora_s1/meshes_cad'
import fast_simplification
MAX_FACES = int(sys.argv[1]) if len(sys.argv) > 1 else 40000  # per link (MuJoCo STL limit 200k)
def load_obj(p):
    V, F = [], []
    for l in open(p):
        if l.startswith('v '): V.append(l.split()[1:4])
        elif l.startswith('f '):
            i = [int(x.split('/')[0]) for x in l.split()[1:]]
            F += [[i[0], i[k], i[k + 1]] for k in range(1, len(i) - 1)]
    return np.array(V, float), np.array(F, int) - 1
def decimate(V, F, n):
    """Quadric decimation of the merged link mesh down to about n faces."""
    # weld near-coincident vertices (1 mm) so the many small CAD parts can be collapsed
    _, first, inv = np.unique(np.round(V / 0.001).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    F = inv.reshape(-1)[F]; V = V[first]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if len(F) <= n:
        return V, F
    V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_count=n)
    return (V2, F2) if len(F2) else (V, F)
def write_stl(p, V, F):
    T = V[F]; n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(F), dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])
    rec['n'] = n; rec['v'] = T
    with open(p, 'wb') as f:
        f.write(b'PANDORA CAD decimated'.ljust(80, b' ')); f.write(struct.pack('<I', len(F))); f.write(rec.tobytes())
OUT.mkdir(exist_ok=True); tot = 0
for L in ET.parse(U / 'pandora_s1_full_mechanism_20kg.urdf').getroot().findall('link'):
    Vs, Fs, off = [], [], 0
    for v in L.findall('visual'):
        mesh = v.find('geometry/mesh')
        if mesh is None: continue
        o = v.find('origin')
        xyz = np.array((o.get('xyz') if o is not None else '0 0 0').split(), float)
        rpy = np.array((o.get('rpy') if o is not None else '0 0 0').split(), float)
        V, F = load_obj(U / mesh.get('filename'))
        V = Rot.from_euler('xyz', rpy).apply(V * np.array((mesh.get('scale') or '1 1 1').split(), float)) + xyz
        if len(F): Vs.append(V); Fs.append(F + off); off += len(V)
    if not Vs: continue
    V, F = decimate(np.concatenate(Vs), np.concatenate(Fs), MAX_FACES)
    write_stl(OUT / f"{L.get('name')}.stl", V, F); tot += len(F)
    print(f"{L.get('name'):28s} faces {len(F):7d}")
print('total faces', tot)
