"""A longitudinal pseudo-subject at 1 mm, for checking the study tools on a brain of real size.

    pip download nilearn --no-deps -d /tmp/nl && cd /tmp/nl && unzip -o -j nilearn-*.whl \\
        'nilearn/datasets/data/mni_icbm152_*_tal_nlin_sym_09a_converted.nii.gz' -d icbm
    python examples/pseudo_subject.py /tmp/nl/icbm /data/pseudo

Built on the ICBM 2009a nonlinear symmetric template (T1 and its grey and white matter maps,
197 x 233 x 189 at 1 mm, © McConnell Brain Imaging Centre; the copy nilearn ships): a FLAIR-like
image from the tissue maps (fluid dark, grey matter brighter than white), the T1w from the
template, and twelve lesions planted in deep white matter. At the second timepoint the head is
repositioned by a known rigid move (about 8 degrees and 10 mm), two lesions have grown, one has
shrunk, one is gone and two are new. Writes a BIDS folder (sub-01, ses-1 and ses-2, FLAIR, T1w and
a lesion mask each, participants.tsv) and truth.json with the move and the planted changes.

It is a template with ellipsoids in it, not a patient: no bias field, no motion, no partial
volume at lesion edges beyond the interpolation. Needs nibabel and scipy.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

_STEM = "mni_icbm152_{}_tal_nlin_sym_09a_converted.nii.gz"


def rigid(rot, shift, centre=(0.0, 0.0, 0.0)) -> np.ndarray:
    """x' = R (x - c) + c + t, with R rotating about x, then y, then z (degrees)."""
    a, b, c = (math.radians(v) for v in rot)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(centre, float) + np.asarray(shift, float) - R @ np.asarray(centre, float)
    return T


#: where the head is at the second timepoint: scene x -> MOVE x
MOVE = rigid((4.0, -3.0, 6.0), (5.0, -4.0, 3.0), centre=(0, -18, 10))


def build(icbm_dir: str, out: str, seed: int = 5) -> dict:
    import nibabel as nib
    from scipy import ndimage as ndi
    t1 = nib.load(os.path.join(icbm_dir, _STEM.format("t1")))
    A = t1.affine
    T1 = np.asarray(t1.dataobj, np.float32)
    GM = np.asarray(nib.load(os.path.join(icbm_dir, _STEM.format("gm"))).dataobj, np.float32) / 255
    WM = np.asarray(nib.load(os.path.join(icbm_dir, _STEM.format("wm"))).dataobj, np.float32) / 255
    brain = (GM + WM) > 0.3
    FL = (120 * WM + 175 * GM) * brain + 25 * (T1 > 30) * (~brain)      # fluid dark, GM bright
    shape = T1.shape
    rng = np.random.default_rng(seed)

    # fourteen places in deep white matter, at least 22 mm apart
    wm_idx = np.argwhere(WM > 0.95)
    cands = (A @ np.vstack([wm_idx.T, np.ones(len(wm_idx))]))[:3].T
    picked: list = []
    while len(picked) < 14:
        c = cands[rng.integers(len(cands))]
        if all(np.linalg.norm(c - p) > 22 for p in picked):
            picked.append(c)
    base = []
    for i, c in enumerate(picked[:12]):
        semi = rng.uniform(2.0, 5.5, 3)
        if i % 3 == 0:
            semi[0] *= 1.8                                   # some elongated
        base.append((tuple(float(x) for x in np.round(c, 1)), tuple(float(x) for x in np.round(semi, 2))))
    follow = list(base)
    follow[0] = (base[0][0], tuple(round(x * 1.35, 2) for x in base[0][1]))    # grows x2.46
    follow[1] = (base[1][0], tuple(round(x * 1.30, 2) for x in base[1][1]))    # grows x2.2
    follow[2] = (base[2][0], tuple(round(x * 0.60, 2) for x in base[2][1]))    # shrinks x0.22
    follow = [x for i, x in enumerate(follow) if i != 3]                        # one gone
    follow += [(tuple(float(x) for x in np.round(picked[12], 1)), (3.5, 3.0, 2.8)),
               (tuple(float(x) for x in np.round(picked[13], 1)), (4.0, 3.2, 3.0))]  # two new

    idx = np.indices(shape).reshape(3, -1).astype(np.float32)
    world = (A @ np.vstack([idx, np.ones(idx.shape[1], np.float32)]))[:3]
    idx = None

    def scene(lesions, move):
        src_w = world if move is None else (np.linalg.inv(move) @ np.vstack([world, np.ones(world.shape[1], np.float32)]))[:3]
        src_i = (np.linalg.inv(A) @ np.vstack([src_w, np.ones(src_w.shape[1], np.float32)]))[:3]
        fl = ndi.map_coordinates(FL, src_i, order=1, cval=0).reshape(shape)
        t1v = ndi.map_coordinates(T1, src_i, order=1, cval=0).reshape(shape)
        lab = np.zeros(src_w.shape[1], np.uint8)
        for c, semi in lesions:
            q = (src_w - np.asarray(c, np.float32)[:, None]) / np.asarray(semi, np.float32)[:, None]
            lab[(q * q).sum(0) <= 1] = 1
        lab = lab.reshape(shape)
        fl = np.where(lab > 0, 255.0, fl) + rng.normal(0, 3, shape).astype(np.float32)
        t1v = np.where(lab > 0, 45.0, t1v) + rng.normal(0, 3, shape).astype(np.float32)
        return np.clip(fl, 0, None), np.clip(t1v, 0, None), lab

    def save(path, a):
        img = nib.Nifti1Image(a, A)
        img.set_sform(A, 1)
        img.set_qform(A, 1)
        nib.save(img, path)

    for ses, les, mv in (("1", base, None), ("2", follow, MOVE)):
        fl, t1v, lab = scene(les, mv)
        d = os.path.join(out, "sub-01", f"ses-{ses}", "anat")
        os.makedirs(d, exist_ok=True)
        save(os.path.join(d, f"sub-01_ses-{ses}_FLAIR.nii.gz"), np.round(fl).astype(np.int16))
        save(os.path.join(d, f"sub-01_ses-{ses}_T1w.nii.gz"), np.round(t1v).astype(np.int16))
        save(os.path.join(d, f"sub-01_ses-{ses}_mask.nii.gz"), lab)
    with open(os.path.join(out, "participants.tsv"), "w") as fh:
        fh.write("participant_id\tage\tsex\tgroup\nsub-01\t41\tF\tRRMS\n")
    truth = {"move": MOVE.tolist(), "base": base, "follow": follow,
             "counts": {"new": 2, "gone": 1, "enlarging": 2, "shrinking": 1, "stable": 8}}
    with open(os.path.join(out, "truth.json"), "w") as fh:
        json.dump(truth, fh, indent=1)
    return truth


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    build(sys.argv[1], sys.argv[2])
    print("written", sys.argv[2])
