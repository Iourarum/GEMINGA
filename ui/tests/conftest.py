"""Fixtures for the UI tests: tiny datasets of every family, made here, and a live server.

Nothing is downloaded and nothing touches the analyst's own ~/.geminga: the settings home,
journal, library, selection book and catalog all live in a temporary folder per session.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

_HOME = tempfile.mkdtemp(prefix="geminga-ui-test-")
os.environ["GEMINGA_UI_HOME"] = os.path.join(_HOME, "ui")
os.environ["GEMINGA_JOURNAL"] = os.path.join(_HOME, "journal.jsonl")

TOKEN = "test-token-0123456789"


# ---------------------------------------------------------------------------------- data
def write_gef(path, side=400, bins=(1, 10, 50, 100), genes=("GeneA", "GeneB", "GeneC"), n=150000, seed=3):
    """A SAW-shaped GEF: several genes, a real bin pyramid, rows grouped by gene."""
    import h5py
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        grp = f.create_group("geneExp")
        grp.attrs["resolution"] = np.uint32(500)
        for b in bins:
            recs, grows, off = [], [], 0
            for gi, gname in enumerate(genes):
                m = n // len(genes)
                # GeneA sits in the left half, the others everywhere: gene filters must change the map
                xs = rng.integers(0, side // 2 if gi == 0 else side, m)
                ys = rng.integers(0, side, m)
                if gi == 1:
                    xs[-1], ys[-1] = side - 1, side - 1          # the far corner, so the extent is full
                key = (xs // b) * b * (side + 1) + (ys // b) * b
                uniq, inv = np.unique(key, return_inverse=True)
                cnt = np.bincount(inv.ravel(), minlength=uniq.size)
                rec = np.zeros(uniq.size, [("x", "<u4"), ("y", "<u4"), ("count", "<u2")])
                rec["x"], rec["y"], rec["count"] = uniq // (side + 1), uniq % (side + 1), cnt
                recs.append(rec)
                grows.append((gname.encode(), off, uniq.size))
                off += uniq.size
            rec = np.concatenate(recs)
            gp = grp.create_group(f"bin{b}")
            d = gp.create_dataset("expression", data=rec)
            d.attrs["minX"] = d.attrs["minY"] = np.uint32(0)
            d.attrs["maxX"], d.attrs["maxY"] = np.uint32(side - 1), np.uint32(side - 1)
            gr = np.zeros(len(genes), [("gene", "S32"), ("offset", "<u4"), ("count", "<u4")])
            for i, (gname, o, c) in enumerate(grows):
                gr[i] = (gname, o, c)
            gp.create_dataset("gene", data=gr)
    return str(path)


def write_tiff(path, h=300, w=300):
    import tifffile
    yy, xx = np.mgrid[0:h, 0:w]
    img = ((np.sin(xx / 17.0) + np.cos(yy / 23.0) + 2) * 12000).astype(np.uint16)
    tifffile.imwrite(path, img, tile=(64, 64))
    return str(path)


def write_study(root, seed=7):
    """Scans in a BIDS-like layout: subject 01 at two timepoints, 02 at one; FLAIR, T1w and a
    lesion mask each. Between 01's timepoints one lesion grows, one stays, one is new."""
    import nibabel as nib
    rng = np.random.default_rng(seed)
    aff = np.diag([1.0, 1.0, 2.0, 1.0])
    shape = (32, 32, 16)                                    # the file's x, y, z

    def blob(m, c, r):
        x, y, z = np.ogrid[:shape[0], :shape[1], :shape[2]]
        m[(x - c[0]) ** 2 + (y - c[1]) ** 2 + ((z - c[2]) * 2) ** 2 <= r * r] = 1
    for sub, sessions in (("01", ("1", "2")), ("02", ("1",))):
        for ses in sessions:
            p = os.path.join(root, f"sub-{sub}", f"ses-{ses}", "anat")
            os.makedirs(p, exist_ok=True)
            mask = np.zeros(shape, np.uint8)
            blob(mask, (10, 10, 8), 4 if ses == "2" else 3)
            blob(mask, (22, 20, 6), 2)
            if ses == "2":
                blob(mask, (24, 8, 11), 2)
            for seq in ("FLAIR", "T1w"):
                img = (rng.random(shape) * 50 + 100).astype(np.float32)
                img[mask > 0] += 200 if seq == "FLAIR" else -50
                nib.save(nib.Nifti1Image(img, aff), os.path.join(p, f"sub-{sub}_ses-{ses}_{seq}.nii.gz"))
            nib.save(nib.Nifti1Image(mask, aff), os.path.join(p, f"sub-{sub}_ses-{ses}_mask.nii.gz"))
    return root


def write_visium(root, rows=14, cols=20, seed=11):
    """A Space Ranger bundle in miniature: a hexagonal grid of spots, a 10x HDF5 matrix of three
    genes (Sox2 piled up around one spot, Gfap in the left half, Actb everywhere), the positions,
    the scale factors and a PNG tissue image."""
    import json
    import h5py
    from PIL import Image
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(root, "spatial"), exist_ok=True)
    pitch, diam, off = 100.0, 55.0, 150.0                  # full-resolution pixels
    spots = []
    for r in range(rows):
        for c in range(cols):
            spots.append((f"SPOT{r:02d}{c:02d}-1", r, 2 * c + (r % 2),
                          int(off + r * pitch * 0.866), int(off + c * pitch + (r % 2) * pitch / 2)))
    n = len(spots)
    hot = (7, 5)                                            # Sox2 is densest here (row, col)
    genes = ["Sox2", "Gfap", "Actb"]
    X = np.zeros((len(genes), n), np.int32)
    for i, (_, r, c2, py, px) in enumerate(spots):
        d2 = (r - hot[0]) ** 2 + ((c2 - (r % 2)) // 2 - hot[1]) ** 2
        X[0, i] = int(200 * np.exp(-d2 / 3.0)) + int(rng.integers(0, 3))
        X[1, i] = int(rng.integers(20, 40)) if (c2 - (r % 2)) // 2 < cols // 2 else int(rng.integers(0, 3))
        X[2, i] = int(rng.integers(50, 80))
    with h5py.File(os.path.join(root, "filtered_feature_bc_matrix.h5"), "w") as f:
        m = f.create_group("matrix")
        data, indices, indptr = [], [], [0]
        for i in range(n):
            nz = np.flatnonzero(X[:, i])
            data += X[nz, i].tolist()
            indices += nz.tolist()
            indptr.append(len(data))
        m.create_dataset("data", data=np.asarray(data, np.int32))
        m.create_dataset("indices", data=np.asarray(indices, np.int64))
        m.create_dataset("indptr", data=np.asarray(indptr, np.int64))
        m.create_dataset("shape", data=np.asarray([len(genes), n], np.int32))
        m.create_dataset("barcodes", data=np.asarray([s[0].encode() for s in spots]))
        ft = m.create_group("features")
        ft.create_dataset("id", data=np.asarray([f"ENSG{i:05d}".encode() for i in range(len(genes))]))
        ft.create_dataset("name", data=np.asarray([g.encode() for g in genes]))
        ft.create_dataset("feature_type", data=np.asarray([b"Gene Expression"] * len(genes)))
        ft.create_dataset("genome", data=np.asarray([b"GRCh38"] * len(genes)))
    with open(os.path.join(root, "spatial", "tissue_positions.csv"), "w") as fh:
        fh.write("barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n")
        for bc, r, c2, py, px in spots:
            fh.write(f"{bc},1,{r},{c2},{py},{px}\n")
    with open(os.path.join(root, "spatial", "scalefactors_json.json"), "w") as fh:
        json.dump({"spot_diameter_fullres": diam, "tissue_hires_scalef": 0.25,
                   "tissue_lowres_scalef": 0.1, "fiducial_diameter_fullres": 80.0}, fh)
    w = int((off * 2 + cols * pitch) * 0.25) + 1
    hgt = int((off * 2 + rows * pitch) * 0.25) + 1
    yy, xx = np.mgrid[0:hgt, 0:w]
    img = np.stack([200 + 30 * np.sin(xx / 9.0), 150 + 40 * np.cos(yy / 7.0), 190 + 0 * xx], -1)
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(os.path.join(root, "spatial", "tissue_hires_image.png"))
    return {"root": root, "genes": genes, "X": X, "spots": spots, "hot": hot, "pitch": pitch, "diam": diam}


@pytest.fixture(scope="session")
def data_dir():
    d = os.path.join(_HOME, "data")
    os.makedirs(d, exist_ok=True)
    write_gef(os.path.join(d, "chip.gef"))
    write_tiff(os.path.join(d, "chip_ssdna.tif"), 200, 200)
    write_tiff(os.path.join(d, "tissue.tif"), 300, 400)
    # a Parquet table
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(1)
    t = pa.table({"cell": [f"c{i}" for i in range(5000)], "total": rng.poisson(900, 5000),
                  "pct_mito": rng.random(5000) * 20, "cluster": rng.choice(["a", "b", "c"], 5000)})
    pq.write_table(t, os.path.join(d, "qc.parquet"), row_group_size=500)
    # an h5ad
    import anndata as ad
    import scipy.sparse as sp
    X = sp.random(600, 80, density=0.1, format="csr", random_state=2, dtype=np.float32)
    X.data = np.round(X.data * 10) + 1
    a = ad.AnnData(X=X)
    a.obs_names = [f"cell{i}" for i in range(600)]
    a.var_names = [f"G{i}" if i % 10 else f"MT-G{i}" for i in range(80)]
    a.write_h5ad(os.path.join(d, "sc.h5ad"))
    # a FASTQ
    with open(os.path.join(d, "reads.fastq"), "w") as fh:
        for i in range(3000):
            s = "".join(rng.choice(list("ACGT"), 60))
            if i % 7 == 0:
                s = s[:20] + "AGATCGGAAGAGC" + s[33:]
            fh.write(f"@r{i}\n{s}\n+\n{'I' * 60}\n")
    # a NIfTI volume
    import nibabel as nib
    vol = (rng.random((24, 32, 28)) * 100).astype(np.float32)
    vol[8:16, 10:20, 10:18] += 300
    nib.save(nib.Nifti1Image(vol, np.diag([1.2, 1.0, 1.0, 1.0])), os.path.join(d, "brain.nii.gz"))
    # a lesion mask on the brain's grid (two labels), and the same mask written the other way
    # round along x: another grid, the same millimetres
    mask = np.zeros(vol.shape, np.uint8)
    x, y, z = np.ogrid[:vol.shape[0], :vol.shape[1], :vol.shape[2]]
    mask[(x - 6) ** 2 + (y - 8) ** 2 + (z - 7) ** 2 <= 4] = 1
    mask[(x - 16) ** 2 + (y - 22) ** 2 + (z - 20) ** 2 <= 9] = 1
    mask[(x - 18) ** 2 + (y - 8) ** 2 + (z - 20) ** 2 <= 4] = 2
    aff = np.diag([1.2, 1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(mask, aff), os.path.join(d, "brain_mask.nii.gz"))
    flip = aff.copy()
    flip[0, 0], flip[0, 3] = -1.2, 1.2 * (vol.shape[0] - 1)
    nib.save(nib.Nifti1Image(np.ascontiguousarray(mask[::-1]), flip), os.path.join(d, "brain_mask_flipped.nii.gz"))
    write_study(os.path.join(d, "study"))
    # one subject at three timepoints, the head repositioned at each (registration, tracks)
    from phantoms import write_moved_study
    write_moved_study(os.path.join(d, "moved"))
    # a file elsewhere that names that subject: what the cohort finds beside the scans
    os.makedirs(os.path.join(d, "omics"), exist_ok=True)
    with open(os.path.join(d, "omics", "sub-03_rnaseq.csv"), "w") as fh:
        fh.write("gene,count\nIL7R,12\nHLA-DRB1,40\n")
    write_visium(os.path.join(d, "slide"))
    # an inventory sheet
    with open(os.path.join(d, "wanted.csv"), "w") as fh:
        fh.write("title,assay,accession,genes\n")
        fh.write("Glioma atlas,scRNA-seq,GSE131928,SOX2;OLIG2\n")
        fh.write("Organoid screen,CRISPR screen,PRJNA000001,TP53\n")
    os.makedirs(os.path.join(d, "outside_not"), exist_ok=True)
    return d


@pytest.fixture(scope="session")
def peek_dir(data_dir):
    """Datasets of the kinds a look inside must recognise (tests/peekdata.py), and one large GEF."""
    import peekdata
    d = os.path.join(data_dir, "peek")
    if not os.path.isdir(d):
        peekdata.write_all(d)
        write_gef(os.path.join(d, "big.gef"), side=3000, n=1_500_000, seed=5)
    return d


# ---------------------------------------------------------------------------------- server
class Client:
    """A tiny HTTP client: JSON in, JSON (or a frame) out, token by header or cookie."""

    def __init__(self, base, token=TOKEN):
        self.base, self.token = base, token

    def call(self, method, path, body=None, headers=None, raw=False, auth=True):
        h = {"X-Geminga-UI": "1"}
        if auth:
            h["Authorization"] = f"Bearer {self.token}"
        if body is not None:
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                payload, status, hdrs = r.read(), r.status, dict(r.headers)
        except urllib.error.HTTPError as e:
            payload, status, hdrs = e.read(), e.code, dict(e.headers)
        if raw:
            return status, payload, hdrs
        ct = hdrs.get("Content-Type", "")
        if "json" in ct:
            if hdrs.get("Content-Encoding") == "gzip":
                import gzip
                payload = gzip.decompress(payload)
            return status, json.loads(payload or b"null")
        return status, payload

    def get(self, path, **kw):
        return self.call("GET", path, **kw)

    def post(self, path, body=None, **kw):
        return self.call("POST", path, body if body is not None else {}, **kw)

    def put(self, path, body=None, **kw):
        return self.call("PUT", path, body if body is not None else {}, **kw)

    def delete(self, path, **kw):
        return self.call("DELETE", path, **kw)

    def frame(self, path):
        from geminga_ui.frames import decode_frame
        status, body, _ = self.call("GET", path, raw=True)
        assert status == 200, body[:400]
        return decode_frame(body)

    def wait(self, job, timeout=60):
        import time
        t0 = time.time()
        while time.time() - t0 < timeout:
            s, j = self.get(f"/api/jobs/{job['id']}")
            if j["state"] in ("done", "failed", "cancelled"):
                return j
            time.sleep(0.05)
        raise TimeoutError(job)


@pytest.fixture(scope="session")
def server(data_dir):
    from geminga_ui.server import make_server
    from geminga_ui.session import Session
    from geminga_ui.settings import Settings
    s = Settings()
    s.ram = "1GB"
    s.roots = [data_dir]
    s.library = os.path.join(_HOME, "library.jsonl")
    s.selections = os.path.join(_HOME, "selections.jsonl")
    s.catalog = os.path.join(_HOME, "catalog.jsonl")
    s.point_cap = 50_000
    session = Session(s, journal=os.path.join(_HOME, "journal.jsonl"))
    srv = make_server(session, "127.0.0.1", 0, token=TOKEN)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    session.shutdown()


@pytest.fixture(scope="session")
def client(server):
    host, port = server.server_address[:2]
    return Client(f"http://127.0.0.1:{port}")


@pytest.fixture(scope="session")
def chip(client, data_dir):
    """The GEF, opened once, with its image registered."""
    s, r = client.post("/api/datasets", {"target": os.path.join(data_dir, "chip.gef"), "ram": "256MB",
                                         "image": os.path.join(data_dir, "chip_ssdna.tif"), "image_scale": 0.5})
    assert s == 200, r
    if r.get("job"):
        assert client.wait(r["job"])["state"] == "done"
    return r["dataset"]["id"]


def open_ds(client, path, ram="128MB", **kw):
    s, r = client.post("/api/datasets", {"target": path, "ram": ram, **kw})
    assert s == 200, r
    if r.get("job"):
        j = client.wait(r["job"])
        assert j["state"] == "done", j
    return r["dataset"]["id"]
