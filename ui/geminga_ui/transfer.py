"""Moving data on purpose: every file of one route to an accession, as a job you can watch and
stop — bytes so far, the rate, each file's MD5 checked against the archive's when it lands.

Any route the core can describe can be run; which one is your choice, not a default: ENA over
HTTPS (aria2c, curl or wget), ENA over FTP, ENA through IBM Aspera (`ascp`, proprietary: the
binary and the public key ship with IBM Aspera Connect or the Aspera CLI), the AWS Open Data
bucket (`s5cmd` when it is installed, else the AWS CLI, both unsigned), NCBI's `prefetch`.
Nothing here speaks FASP itself: Aspera's protocol is closed, and `ascp` is the only client.

Files land in a folder named after the accession, under the folder you choose. A transfer that
is stopped leaves what it had: aria2c, curl, wget and ascp resume from it when run again.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
from typing import Optional

__all__ = ["aspera_key", "ascp_binary", "tools", "build", "run"]

#: where the Aspera public key for anonymous downloads (asperaweb_id_dsa.openssh) is usually kept
ASPERA_KEY_PLACES = (
    "~/.aspera/cli/etc/asperaweb_id_dsa.openssh",
    "~/.aspera/connect/etc/asperaweb_id_dsa.openssh",
    "~/Applications/Aspera Connect.app/Contents/Resources/asperaweb_id_dsa.openssh",
    "/Applications/Aspera Connect.app/Contents/Resources/asperaweb_id_dsa.openssh",
    "/opt/aspera/etc/asperaweb_id_dsa.openssh",
    "/opt/aspera/connect/etc/asperaweb_id_dsa.openssh",
    "~/AppData/Local/Programs/Aspera/Aspera Connect/etc/asperaweb_id_dsa.openssh",
    "C:/Program Files/IBM/Aspera Connect/etc/asperaweb_id_dsa.openssh",
)
#: where ascp is usually installed when it is not on PATH
ASCP_PLACES = (
    "~/.aspera/connect/bin/ascp", "~/.aspera/cli/bin/ascp", "~/.aspera/sdk/ascp",
    "~/Applications/Aspera Connect.app/Contents/Resources/ascp",
    "/Applications/Aspera Connect.app/Contents/Resources/ascp",
    "/opt/aspera/bin/ascp", "/opt/aspera/connect/bin/ascp",
    "~/AppData/Local/Programs/Aspera/Aspera Connect/bin/ascp.exe",
    "C:/Program Files/IBM/Aspera Connect/bin/ascp.exe",
)
#: the transfer tools a route may need, beyond the core's list
EXTRA_TOOLS = {"s5cmd": "fast S3 client (open source); reads AWS Open Data unsigned"}


def _first(places) -> Optional[str]:
    for p in places:
        q = os.path.expanduser(p)
        if os.path.isfile(q):
            return q
    return None


def aspera_key() -> dict:
    """The Aspera key to use: $ASPERA_KEY, else the first of the usual places that exists."""
    env = os.environ.get("ASPERA_KEY")
    if env:
        q = os.path.expanduser(env)
        return {"path": q if os.path.isfile(q) else None, "from": "ASPERA_KEY", "exists": os.path.isfile(q),
                "looked": [env]}
    p = _first(ASPERA_KEY_PLACES)
    return {"path": p, "from": "found" if p else None, "exists": bool(p), "looked": list(ASPERA_KEY_PLACES)}


def ascp_binary() -> Optional[str]:
    return shutil.which("ascp") or _first(ASCP_PLACES)


def tools() -> dict:
    """Every transfer tool a route may use: installed or not, where, and what it is."""
    import geminga as g
    out = {k: {"path": v.get("path"), "installed": bool(v.get("present")), "about": v.get("what", "")}
           for k, v in g.available_tools().items()}
    a = ascp_binary()
    out["ascp"] = {"path": a, "installed": bool(a), "about": out.get("ascp", {}).get("about", "IBM Aspera FASP client")}
    for k, about in EXTRA_TOOLS.items():
        p = shutil.which(k)
        out[k] = {"path": p, "installed": bool(p), "about": about}
    return out


def _dest_name(route) -> str:
    if route.kind in ("aws-odp", "sra-prefetch", "dbgap"):
        return route.accession or route.url.rstrip("/").rsplit("/", 1)[-1]
    return route.filename or route.url.rstrip("/").rsplit("/", 1)[-1].split("?")[0] or "download"


def _command(route, folder: str, threads: int) -> list:
    """The command for one route, with the Aspera key found and s5cmd preferred where it helps."""
    from geminga.acquire import command_for
    if route.kind == "ena-aspera":
        key = aspera_key()
        host_path = route.url.split("@", 1)[-1]
        return [ascp_binary() or "ascp", "-QT", "-l", "300m", "-P", "33001", "-k", "1",
                "-i", key["path"] or "$ASPERA_KEY", f"era-fasp@{host_path}", folder]
    if route.kind == "aws-odp" and shutil.which("s5cmd"):
        return ["s5cmd", "--no-sign-request", "cp", route.url, os.path.join(folder, _dest_name(route))]
    cmd = command_for(route, folder, threads)
    if cmd and cmd[0] == "aria2c":
        cmd.insert(1, "-c")                                  # continue what a stopped run left
    return cmd


def build(plan, kind: Optional[str], dest_root: str, threads: int = 4) -> dict:
    """What moving one route kind of a priced accession takes: every file (one representation
    per run), its size and MD5 where the archive gives one, and the command for it."""
    from geminga.acquire import _one_per_run
    routes = plan.routes
    kinds = list(dict.fromkeys(r.kind for r in routes))
    if kind is None:
        best = plan.best
        kind = best.kind if best else (kinds[0] if kinds else None)
    if kind not in kinds:
        raise ValueError(f"{plan.accession} has no {kind} route; it has {', '.join(kinds) or 'none'}")
    group = _one_per_run([r for r in routes if r.kind == kind])
    from .peek.remote import check_url
    for r in group:
        if "://" in r.url and r.url.split("://", 1)[0].lower() in ("http", "https", "ftp"):
            check_url(r.url)
    md5 = {r.filename: r.md5 for r in routes if r.md5 and r.filename}
    folder = os.path.join(dest_root, plan.accession)
    files = []
    for r in group:
        name = _dest_name(r)
        files.append({"name": name, "url": r.url, "bytes": int(r.bytes or 0), "md5": r.md5 or md5.get(r.filename, ""),
                      "path": os.path.join(folder, name), "command": _command(r, folder, threads),
                      "tool": r.tool or "", "needs_auth": bool(r.needs_auth)})
    tool = group[0].tool if group else ""
    blockers = []
    if any(r.needs_auth for r in group):
        blockers.append("this route needs approved credentials: run the command yourself once they are in place")
    if kind == "ena-aspera":
        if not ascp_binary():
            blockers.append("ascp is not installed: it comes with IBM Aspera Connect or the IBM Aspera CLI "
                            "(proprietary, free to download). The same files come over HTTPS or FTP without it")
        if not aspera_key()["exists"]:
            blockers.append("no Aspera key found: set ASPERA_KEY to asperaweb_id_dsa.openssh "
                            "(installed with Aspera Connect or the CLI)")
    elif tool and files and shutil.which(files[0]["command"][0]) is None and not os.path.isfile(files[0]["command"][0]):
        blockers.append(f"{files[0]['command'][0]} is not installed")
    return {"accession": plan.accession, "kind": kind, "kinds": kinds, "folder": folder, "files": files,
            "bytes": sum(f["bytes"] for f in files), "known_sizes": all(f["bytes"] for f in files),
            "md5_known": sum(1 for f in files if f["md5"]), "blockers": blockers,
            "commands": [" ".join(_quote(x) for x in f["command"]) for f in files]}


def _quote(x: str) -> str:
    return f"'{x}'" if any(c in x for c in " $&;|<>") and not x.startswith("$") else x


def _bytes_at(path: str) -> int:
    """What has landed for a file so far: the file, or the partial file its tool writes first,
    or everything in the folder a tool fills (prefetch)."""
    if os.path.isdir(path):
        total = 0
        for dp, _, fs in os.walk(path):
            for f in fs:
                try:
                    total += os.path.getsize(os.path.join(dp, f))
                except OSError:
                    pass
        return total
    best = 0
    for cand in (path, path + ".aspx", path + ".partial", path + ".part", path + ".tmp", path + ".download"):
        try:
            best = max(best, os.path.getsize(cand))
        except OSError:
            pass
    return best


def md5_of(path: str, job=None, base: float = 0.0, span: float = 0.0) -> str:
    h = hashlib.md5()
    size = max(os.path.getsize(path), 1)
    done = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(8 << 20)
            if not b:
                break
            h.update(b)
            done += len(b)
            if job is not None and span:
                job.step(base + span * done / size, f"checking the MD5 of {os.path.basename(path)}")
    return h.hexdigest()


def run(job, spec: dict, poll: float = 0.5) -> dict:
    """Run a built transfer inside a job: one file after another, progress by bytes landed,
    stopped cleanly when the job is cancelled, each file's MD5 checked when known."""
    from .jobs import Cancelled
    folder = spec["folder"]
    os.makedirs(folder, exist_ok=True)
    total = spec["bytes"] or 0
    done_before = 0
    out = []
    log_path = os.path.join(folder, ".geminga-transfer.log")
    t0 = time.time()
    for i, f in enumerate(spec["files"]):
        cmd = [os.path.expandvars(x) for x in f["command"]]
        if cmd[0].startswith("#"):
            raise RuntimeError(f"no command can fetch {f['name']}: {' '.join(cmd)}")
        start = _bytes_at(f["path"])
        with open(log_path, "ab") as log:
            log.write(f"\n$ {' '.join(cmd)}\n".encode())
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=folder)
            last_b, last_t, rate = start, time.time(), 0.0
            try:
                while proc.poll() is None:
                    time.sleep(poll)
                    if job.cancelled:
                        proc.terminate()
                        try:
                            proc.wait(timeout=8)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        raise Cancelled(f"stopped during {f['name']}; what had landed is kept, and the "
                                        f"same transfer resumes from it")
                    now_b, now_t = _bytes_at(f["path"]), time.time()
                    if now_t > last_t:
                        rate = 0.7 * rate + 0.3 * max(0.0, (now_b - last_b) / (now_t - last_t))
                    last_b, last_t = now_b, now_t
                    frac = (done_before + now_b) / total if total else None
                    job.step(None if frac is None else min(frac, 0.999) * (0.95 if spec["md5_known"] else 1.0),
                             f"file {i + 1} of {len(spec['files'])}, {f['name']}: {_h(now_b)}"
                             + (f" of {_h(f['bytes'])}" if f["bytes"] else "") + (f" at {_h(rate)}/s" if rate else ""))
            finally:
                if proc.poll() is None:
                    proc.kill()
        if proc.returncode != 0:
            tail = _tail(log_path)
            raise RuntimeError(f"{cmd[0]} stopped with code {proc.returncode} on {f['name']}: {tail}")
        got = _bytes_at(f["path"])
        rec = {"name": f["name"], "path": f["path"], "bytes": got, "md5": None, "md5_expected": f["md5"] or None}
        if f["md5"] and os.path.isfile(f["path"]):
            base = (done_before + got) / total * 0.95 if total else None
            md5 = md5_of(f["path"], job, base or 0.0, 0.05 * got / total if total else 0.0)
            rec["md5"] = md5
            rec["md5_ok"] = md5 == f["md5"]
        out.append(rec)
        done_before += f["bytes"] or got
    bad = [r["name"] for r in out if r.get("md5_ok") is False]
    return {"folder": folder, "files": out, "seconds": round(time.time() - t0, 1), "kind": spec["kind"],
            "bytes": sum(r["bytes"] for r in out), "md5_checked": sum(1 for r in out if r.get("md5")),
            "md5_failed": bad, "log": log_path}


def _h(n) -> str:
    from .peek import human
    return human(n)


def _tail(path: str, n: int = 600) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - n))
            return fh.read().decode("utf-8", "replace").strip().replace("\n", " | ")
    except OSError:
        return ""
