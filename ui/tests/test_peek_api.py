"""The routes behind Look inside, the inventory's sheets and look-through, and fetching by a
chosen route: through the live server."""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request

import pytest

import rangeserver
from conftest import TOKEN


@pytest.fixture(scope="module")
def pk(peek_dir):
    return peek_dir


@pytest.fixture(scope="module")
def remote(data_dir):
    srv, base = rangeserver.serve(data_dir)
    yield base
    srv.shutdown()


def upload(client, name, data):
    req = urllib.request.Request(client.base + f"/api/inventory/upload?name={urllib.request.quote(name)}", data=data, method="POST",
                                 headers={"Authorization": f"Bearer {TOKEN}", "X-Geminga-UI": "1",
                                          "Content-Type": "application/octet-stream"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


# ---------------------------------------------------------------------------------------------
# /api/peek
# ---------------------------------------------------------------------------------------------

def test_peek_a_local_file(client, data_dir):
    st, d = client.get(f"/api/peek?path={urllib.request.quote(os.path.join(data_dir, 'sc.h5ad'))}&n=4")
    assert st == 200 and d["title"].startswith("AnnData") and d["openable"] and d["open_kind"] == "h5ad"
    st, d = client.get(f"/api/peek?path={urllib.request.quote(os.path.join(data_dir, 'sc.h5ad'))}&end=tail&n=2")
    assert st == 200 and d["end"] == "tail"


@pytest.mark.parametrize("query,status", [("end=middle", 400), ("n=0", 400), ("n=5000", 400), ("", 400)])
def test_peek_refuses_what_it_cannot_do(client, data_dir, query, status):
    path = "" if query == "" else f"path={urllib.request.quote(os.path.join(data_dir, 'sc.h5ad'))}&"
    st, d = client.get(f"/api/peek?{path}{query}")
    assert st == status, d


def test_peek_outside_the_folders_is_forbidden(client):
    st, d = client.get("/api/peek?path=/etc/hostname")
    assert st == 403


def test_peek_a_url_runs_as_a_job(client, data_dir, remote):
    st, r = client.get(f"/api/peek?path={urllib.request.quote(remote + '/qc.parquet')}&end=tail&n=3")
    assert st == 200 and "job" in r
    j = client.wait(r["job"])
    assert j["state"] == "done", j
    st, full = client.get(f"/api/jobs/{r['job']['id']}")
    res = full["result"]
    assert res["remote"] and res["format"] == "Parquet table" and len(res["blocks"][0]["rows"]) == 3


def test_the_peek_route_is_listed(client):
    st, r = client.get("/api/routes")
    assert any(x["path"] == "/api/peek" for x in r["routes"])


# ---------------------------------------------------------------------------------------------
# the inventory: a sheet from the browser, paths it names, one dataset at a time
# ---------------------------------------------------------------------------------------------

def test_a_sheet_sent_from_the_browser_is_read_and_its_paths_attached(client, pk):
    client.delete("/api/inventory")
    with open(os.path.join(pk, "datasets_of_interest.xlsx"), "rb") as fh:
        st, up = upload(client, "datasets of interest.xlsx", fh.read())
    assert st == 200, up
    assert [x["name"] for x in up["sheets"]] == ["Datasets", "Later"]
    st, sh = client.get(f"/api/inventory/sheets?path={urllib.request.quote(up['path'])}")
    assert st == 200 and sh["sheets"][0]["rows"] == 7
    st, r = client.post("/api/inventory/describe", {"path": up["path"], "sheet": "Datasets"})
    j = client.wait(r["job"])
    assert j["state"] == "done", j
    st, full = client.get(f"/api/jobs/{r['job']['id']}")
    res = full["result"]
    assert res["added"] == 6
    assert {a["piece"] for a in res["attached"]} == {"PBMC_CITE-seq", "Visium_HD_colon"}
    status = {p["piece"]: p["status"] for p in res["pieces"]}
    assert status["PBMC_CITE-seq"] == "local" and status["Glioblastoma_single-cell_atlas"] == "unresolved"
    st, pc = client.get("/api/inventory/piece?id=PBMC_CITE-seq")
    assert st == 200 and pc["local"] and pc["local"][0].endswith("cite.h5ad")
    assert pc["prev"] == "Glioblastoma_single-cell_atlas" and pc["next"] == "Mouse_brain_Stereo-seq" and pc["n"] == 6
    assert pc["row"]["Genes of interest"] == "CD3E;CD19"
    st, ups = client.get("/api/inventory/uploads")
    assert any(u["name"] == "datasets of interest.xlsx" for u in ups["uploads"])
    # nothing was written to the catalog by reading the sheet
    st, cat = client.get("/api/catalog")
    assert not any(e.get("key") == "PBMC_CITE-seq" for e in cat.get("entries", []))


def test_a_sheet_can_be_read_without_attaching_paths(client, pk):
    client.delete("/api/inventory")
    with open(os.path.join(pk, "datasets_of_interest.xlsx"), "rb") as fh:
        st, up = upload(client, "again.xlsx", fh.read())
    st, r = client.post("/api/inventory/describe", {"path": up["path"], "sheet": "Datasets", "attach_paths": False})
    client.wait(r["job"])
    res = client.get(f"/api/jobs/{r['job']['id']}")[1]["result"]
    assert res["attached"] == [] and all(p["status"] == "unresolved" for p in res["pieces"])


def test_a_csv_sheet_and_bad_uploads(client, data_dir):
    client.delete("/api/inventory")
    st, up = upload(client, "wanted.csv", open(os.path.join(data_dir, "wanted.csv"), "rb").read())
    assert st == 200 and up["sheets"] == []
    st, r = client.post("/api/inventory/describe", {"path": up["path"]})
    assert client.wait(r["job"])["state"] == "done"
    st, d = upload(client, "tool.exe", b"MZ\x90")
    assert st == 400 and ".exe" in d["error"]
    st, d = upload(client, "fake.xlsx", b"not a zip")
    assert st == 400 and "not an Excel workbook" in d["error"]
    st, d = upload(client, "empty.csv", b"")
    assert st == 400
    st, d = client.get("/api/inventory/piece?id=nope")
    assert st == 404


def test_uploaded_sheets_do_not_open_other_files(client):
    st, d = client.get("/api/inventory/sheets?path=/etc/passwd")
    assert st == 403


# ---------------------------------------------------------------------------------------------
# fetching by a chosen route
# ---------------------------------------------------------------------------------------------

def _fake_plan(monkeypatch, base, data_dir, md5_wrong=False):
    import geminga.acquire as acq
    from geminga.acquire import AcquisitionPlan, Route
    files = [("SRR000001_1.fastq", "blob.fastq"), ("SRR000001_2.csv", "wanted.csv")]
    os.makedirs(os.path.join(data_dir, "mockena"), exist_ok=True)
    blob = os.path.join(data_dir, "blob.fastq")
    if not os.path.exists(blob):
        with open(blob, "wb") as fh:
            fh.write(os.urandom(4 << 20))
    routes = []
    for name, src in files:
        dst = os.path.join(data_dir, "mockena", name)
        if not os.path.exists(dst):
            os.symlink(os.path.join(data_dir, src), dst)
        n = os.path.getsize(dst)
        md5 = hashlib.md5(open(dst, "rb").read()).hexdigest()
        if md5_wrong and name.endswith(".csv"):
            md5 = "0" * 32
        routes.append(Route("ena-http", f"{base}/mockena/{name}", n, "", "free", streamable=True, md5=md5,
                            accession="SRR000001", filename=name, representation="fastq"))
        routes.append(Route("ena-aspera", f"era-fasp@fasp.sra.ebi.ac.uk:/vol1/fastq/SRR000/SRR000001/{name}", n, "ascp",
                            "free", accession="SRR000001", filename=name, representation="fastq"))
    real = acq.plan

    def plan(accession, timeout=20.0, offline=False):
        if accession == "SRR000001":
            return AcquisitionPlan(accession="SRR000001", kind="sra_run", routes=list(routes), files=2,
                                   total_bytes=sum(r.bytes for r in routes if r.kind == "ena-http"))
        return real(accession, timeout, offline)
    monkeypatch.setattr(acq, "plan", plan)


def _result(client, job):
    j = client.wait(job, timeout=120)
    return j, client.get(f"/api/jobs/{job['id']}")[1].get("result")


def test_the_files_of_a_route_and_their_commands(client, data_dir, remote, monkeypatch):
    _fake_plan(monkeypatch, remote, data_dir)
    monkeypatch.delenv("ASPERA_KEY", raising=False)
    monkeypatch.setenv("HOME", os.path.join(data_dir, "nohome"))
    st, r = client.post("/api/acquire/transfer", {"accession": "SRR000001", "kind": "ena-aspera", "dest": data_dir})
    j, spec = _result(client, r["job"])
    assert j["state"] == "done", j
    assert spec["kind"] == "ena-aspera" and spec["kinds"] == ["ena-http", "ena-aspera"]
    # Aspera's files take the MD5s ENA gives for the same files over HTTPS
    assert all(len(f["md5"]) == 32 for f in spec["files"])
    assert any("ascp is not installed" in b for b in spec["blockers"]) and any("ASPERA_KEY" in b for b in spec["blockers"])
    assert spec["commands"][0].split()[:7] == ["ascp", "-QT", "-l", "300m", "-P", "33001", "-k"]
    key = os.path.join(data_dir, "asperaweb_id_dsa.openssh")
    open(key, "w").write("not a real key\n")
    monkeypatch.setenv("ASPERA_KEY", key)
    st, r = client.post("/api/acquire/transfer", {"accession": "SRR000001", "kind": "ena-aspera", "dest": data_dir})
    j, spec = _result(client, r["job"])
    assert not any("ASPERA_KEY" in b for b in spec["blockers"]) and key in spec["commands"][0]
    st, r = client.post("/api/acquire/transfer", {"accession": "SRR000001", "kind": "aws-odp", "dest": data_dir})
    j, _ = _result(client, r["job"])
    assert j["state"] == "failed" and "no aws-odp route" in j["error"]


def test_a_transfer_moves_every_file_and_checks_its_md5(client, data_dir, remote, monkeypatch):
    import shutil
    _fake_plan(monkeypatch, remote, data_dir)
    shutil.rmtree(os.path.join(data_dir, "SRR000001"), ignore_errors=True)
    st, r = client.post("/api/acquire/transfer", {"accession": "SRR000001", "kind": "ena-http", "dest": data_dir, "confirm": True})
    assert r["job"]["kind"] == "transfer"
    j, res = _result(client, r["job"])
    assert j["state"] == "done", j
    assert [f["name"] for f in res["files"]] == ["SRR000001_1.fastq", "SRR000001_2.csv"]
    assert all(f["md5_ok"] for f in res["files"]) and res["md5_failed"] == []
    assert open(os.path.join(data_dir, "SRR000001", "SRR000001_2.csv"), "rb").read() == open(os.path.join(data_dir, "wanted.csv"), "rb").read()
    shutil.rmtree(os.path.join(data_dir, "SRR000001"))
    _fake_plan(monkeypatch, remote, data_dir, md5_wrong=True)
    st, r = client.post("/api/acquire/transfer", {"accession": "SRR000001", "kind": "ena-http", "dest": data_dir, "confirm": True})
    j, res = _result(client, r["job"])
    assert j["state"] == "done" and res["md5_failed"] == ["SRR000001_2.csv"]
    shutil.rmtree(os.path.join(data_dir, "SRR000001"))


def test_a_transfer_can_be_stopped_and_does_not_hold_up_other_work(client, data_dir, monkeypatch):
    import shutil
    slow, base = rangeserver.serve(data_dir, slow=0.05)                 # about 1.3 MB/s
    try:
        _fake_plan(monkeypatch, base, data_dir)
        shutil.rmtree(os.path.join(data_dir, "SRR000001"), ignore_errors=True)
        st, r = client.post("/api/acquire/transfer", {"accession": "SRR000001", "kind": "ena-http", "dest": data_dir, "confirm": True})
        job = r["job"]
        for _ in range(100):
            s, jj = client.get(f"/api/jobs/{job['id']}")
            if jj["state"] == "running" and "file 1 of 2" in (jj["message"] or ""):
                break
            time.sleep(0.05)
        # other background work is not queued behind a transfer
        st, r2 = client.get(f"/api/peek?path={urllib.request.quote(base + '/wanted.csv')}&n=2")
        j2 = client.wait(r2["job"], timeout=30)
        assert j2["state"] == "done"
        client.delete(f"/api/jobs/{job['id']}")
        j = client.wait(job, timeout=30)
        assert j["state"] == "cancelled" and "resumes" in j["error"]
        part = os.path.join(data_dir, "SRR000001", "SRR000001_1.fastq")
        assert os.path.exists(part) and 0 < os.path.getsize(part) < os.path.getsize(os.path.join(data_dir, "blob.fastq"))
    finally:
        slow.shutdown()
        shutil.rmtree(os.path.join(data_dir, "SRR000001"), ignore_errors=True)


def test_the_tools_and_the_aspera_key(client, data_dir, monkeypatch):
    key = os.path.join(data_dir, "asperaweb_id_dsa.openssh")
    open(key, "w").write("k\n")
    monkeypatch.setenv("ASPERA_KEY", key)
    st, t = client.get("/api/acquire/tools")
    names = {x["name"] for x in t["tools"]}
    assert {"ascp", "s5cmd", "aria2c", "prefetch"} <= names
    assert t["aspera_key"]["exists"] and t["aspera_key"]["path"] == key
