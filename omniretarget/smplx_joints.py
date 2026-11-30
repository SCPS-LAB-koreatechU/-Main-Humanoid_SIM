"""SMPL-X (127-joint layout) index constants + helper frame builders."""
import numpy as np
J = dict(pelvis=0, L_hip=1, R_hip=2, spine1=3, L_knee=4, R_knee=5, spine2=6, L_ankle=7, R_ankle=8, spine3=9,
         L_foot=10, R_foot=11, neck=12, L_collar=13, R_collar=14, head=15, L_shoulder=16, R_shoulder=17,
         L_elbow=18, R_elbow=19, L_wrist=20, R_wrist=21, jaw=22, L_eye=23, R_eye=24,
         nose=55, R_eye2=56, L_eye2=57, R_ear=58, L_ear=59, L_bigtoe=60, L_smalltoe=61, L_heel=62,
         R_bigtoe=63, R_smalltoe=64, R_heel=65,
         L_thumb_tip=66, L_index_tip=67, L_middle_tip=68, L_ring_tip=69, L_pinky_tip=70,
         R_thumb_tip=71, R_index_tip=72, R_middle_tip=73, R_ring_tip=74, R_pinky_tip=75)
# hand chains: [mcp, pip, dip, tip]
HAND = {
 'L': dict(index=[25,26,27,67], middle=[28,29,30,68], pinky=[31,32,33,70], ring=[34,35,36,69], thumb=[37,38,39,66], wrist=20),
 'R': dict(index=[40,41,42,72], middle=[43,44,45,73], pinky=[46,47,48,75], ring=[49,50,51,74], thumb=[52,53,54,71], wrist=21),
}

def unit(v, eps=1e-9):
    n = np.linalg.norm(v, axis=-1, keepdims=True); return v/np.maximum(n, eps)

def frame_from_axes(x, y):
    """Build rotation matrix (columns = axes) from approx x and y (x kept exact)."""
    x = unit(x); z = unit(np.cross(x, y)); y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)

def angle_between(a, b):
    a = unit(a); b = unit(b)
    return np.arccos(np.clip((a*b).sum(-1), -1, 1))
