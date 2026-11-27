"""A head made of ellipsoids, for tests that need anatomy: registration, lesion measures, tracks.

Everything is defined in RAS+ millimetres and evaluated at each voxel's centre, so a head moved
between two timepoints is drawn moved, not resampled: `head(shape, affine, move=T)` is the
scene x -> T x. Lesions are ellipsoids in millimetres too and move with the head.
"""
from __future__ import annotations

import math

import numpy as np

#: (value in FLAIR, value in T1w) of each tissue
TISSUE = {"air": (0.0, 0.0), "scalp": (45.0, 60.0), "gm": (140.0, 100.0), "wm": (100.0, 150.0),
          "csf": (15.0, 30.0), "cereb": (120.0, 120.0), "lesion": (230.0, 70.0)}


def rotation(rx, ry, rz):
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rigid(rot=(0, 0, 0), shift=(0, 0, 0), centre=(0, 0, 0)):
    """x' = R (x - c) + c + t, as a 4 x 4 matrix."""
    R = rotation(*rot)
    c = np.asarray(centre, float)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = c + np.asarray(shift, float) - R @ c
    return T


def _inside(p, centre, semi):
    """Points (3, N) inside an axis-aligned ellipsoid: its normalised radius squared."""
    q = (p - np.asarray(centre, float)[:, None]) / np.asarray(semi, float)[:, None]
    return (q * q).sum(0)


def grid_points(shape, affine):
    """World millimetres (3, N) of every voxel centre, in the file's (x, y, z) index order."""
    idx = np.indices(shape).reshape(3, -1).astype(float)
    return (affine @ np.vstack([idx, np.ones(idx.shape[1])]))[:3]


def head(shape, affine, sequence="FLAIR", move=None, lesions=(), noise=2.0, seed=0):
    """(image, lesion labels): the head drawn on a grid of `shape` (file order) and `affine`,
    moved by `move` (scene x -> move · x); `lesions` are (centre_mm, semi_axes_mm) in the head's
    own frame, labelled 1, 2, … in that order."""
    p = grid_points(shape, affine)
    if move is not None:
        Minv = np.linalg.inv(move)
        p = (Minv @ np.vstack([p, np.ones(p.shape[1])]))[:3]      # where in the head each voxel is
    k = 0 if sequence == "FLAIR" else 1
    v = np.full(p.shape[1], TISSUE["air"][k], np.float32)
    head_r = _inside(p, (0, 5, 0), (68, 84, 60))
    v[head_r <= 1.0] = TISSUE["scalp"][k]
    brain = _inside(p, (0, 5, 2), (60, 75, 52))
    v[brain <= 1.0] = TISSUE["gm"][k]
    v[brain <= 0.78] = TISSUE["wm"][k]
    nose = _inside(p, (0, 86, -18), (10, 9, 14))
    v[nose <= 1.0] = TISSUE["scalp"][k]
    cereb = _inside(p, (0, -50, -34), (36, 18, 14))
    v[cereb <= 1.0] = TISSUE["cereb"][k]
    # two ventricles, the left larger: the head is not symmetric, so a mirror image is wrong
    v[_inside(p, (-11, 6, 12), (7, 22, 9)) <= 1.0] = TISSUE["csf"][k]
    v[_inside(p, (10, 2, 10), (5, 17, 7)) <= 1.0] = TISSUE["csf"][k]
    lab = np.zeros(p.shape[1], np.uint8)
    for i, (c, semi) in enumerate(lesions):
        m = _inside(p, c, semi) <= 1.0
        lab[m] = i + 1
        v[m] = TISSUE["lesion"][k]
    if noise:
        rng = np.random.default_rng(seed)
        v = v + rng.normal(0, noise, v.shape).astype(np.float32)
        v[v < 0] = 0
    return v.reshape(shape), lab.reshape(shape)


def save(path, data, affine, dtype=None):
    import nibabel as nib
    a = data if dtype is None else data.astype(dtype)
    img = nib.Nifti1Image(a, affine)
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    nib.save(img, path)
    return path


def affine_2mm(shape=(64, 76, 56)):
    """A 2 mm grid centred on the head."""
    A = np.diag([2.0, 2.0, 2.0, 1.0])
    A[:3, 3] = -np.array([(s - 1) / 2 * 2.0 for s in shape])
    return A


#: the lesions of subject 03 at each timepoint, in the head's own frame: (name, centre, semi-axes)
LESIONS = {
    "1": [("L1", (18, 10, 14), (6, 5, 4)), ("L2", (-22, -12, 20), (5, 4, 4)), ("L3", (20, -30, 6), (3, 3, 3))],
    "2": [("L1", (18, 10, 14), (7.3, 6.08, 4.86)), ("L2", (-22, -12, 20), (5, 4, 4)),
          ("L4", (-15, 30, 8), (3, 3, 3))],
    "3": [("L1", (18, 10, 14), (7.3, 6.08, 4.86)), ("L2", (-22, -12, 20), (3.5, 2.8, 2.8)),
          ("L4", (-15, 30, 8), (4.5, 4.5, 4.5)), ("L5", (5, -20, 28), (4, 3, 3))],
}
#: where the head is at each timepoint, in scanner millimetres
MOVES = {"1": None, "2": ((4, -2, 6), (3, -5, 2)), "3": ((-3, 5, -4), (-4, 2, 5))}


def write_moved_study(root, subject="03", shape=(64, 76, 56)):
    """A BIDS study of one subject at three timepoints, the head repositioned at each (so the
    scanner's millimetres do not line up), FLAIR, T1w and a lesion mask per timepoint, with
    participants.tsv and the subject's sessions.tsv. Returns the true moves (scene matrices)."""
    import os
    A = affine_2mm(shape)
    moves = {}
    for ses, les in LESIONS.items():
        mv = MOVES[ses]
        T = rigid(*mv) if mv else None
        moves[ses] = T
        p = os.path.join(root, f"sub-{subject}", f"ses-{ses}", "anat")
        os.makedirs(p, exist_ok=True)
        lab = None
        for seq in ("FLAIR", "T1w"):
            img, lab = head(shape, A, seq, move=T, lesions=[(c, s) for _, c, s in les],
                            seed=int(ses) * 10 + (seq == "T1w"))
            save(os.path.join(p, f"sub-{subject}_ses-{ses}_{seq}.nii.gz"), img, A, np.float32)
        save(os.path.join(p, f"sub-{subject}_ses-{ses}_mask.nii.gz"), (lab > 0).astype(np.uint8), A)
    with open(os.path.join(root, "participants.tsv"), "w") as fh:
        fh.write("participant_id\tage\tsex\tgroup\tHLA_DRB1_1501\n")
        fh.write(f"sub-{subject}\t34\tF\tRRMS\t1\n")
        fh.write("sub-99\t51\tM\tcontrol\t0\n")
    with open(os.path.join(root, f"sub-{subject}", f"sub-{subject}_sessions.tsv"), "w") as fh:
        fh.write("session_id\tacq_time\ttreatment\n")
        fh.write("ses-1\t2024-01-10\tnone\nses-2\t2024-07-12\tnone\nses-3\t2025-01-15\tinterferon\n")
    return moves
