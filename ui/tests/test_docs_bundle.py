"""The guides the interface ships: in step with docs/, and every link in them leads somewhere."""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
UI = os.path.dirname(HERE)
BUNDLE = os.path.join(UI, "geminga_ui", "static", "docs")


def slug(text):
    """The same rule as static/js/components/markdown.js `slug`."""
    t = re.sub(r"[^\w\s-]", "", text.lower().replace("`", ""), flags=re.UNICODE).strip()
    return re.sub(r"\s+", "-", t)


def headings(text):
    out, fence = [], False
    for line in text.split("\n"):
        if re.match(r"\s*(```|~~~)", line):
            fence = not fence
        m = None if fence else re.match(r"(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if m:
            out.append(slug(m.group(2)))
    return out


def pages():
    with open(os.path.join(BUNDLE, "index.json"), encoding="utf-8") as fh:
        ix = json.load(fh)
    return ix, {p["id"]: open(os.path.join(BUNDLE, p["id"] + ".md"), encoding="utf-8").read() for p in ix["pages"]}


def test_the_bundle_is_the_docs_folder():
    r = subprocess.run([sys.executable, os.path.join(UI, "tools", "sync_docs.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr + "\n(edit docs/, then run python ui/tools/sync_docs.py)"


def test_every_link_and_picture_in_the_guides_leads_somewhere():
    ix, text = pages()
    heads = {pid: set(headings(t)) for pid, t in text.items()}
    by_file = {p["file"]: p["id"] for p in ix["pages"]}
    bad = []
    for pid, t in text.items():
        body = re.sub(r"```.*?```", "", t, flags=re.S)
        for href in re.findall(r"(?<!\!)\[[^\]\n]*\]\(([^)\s]+)\)", body):
            if href.startswith(("http://", "https://")):
                continue
            if href.startswith("#"):
                if href[1:] not in heads[pid]:
                    bad.append((pid, href))
            elif href.startswith("_static/"):
                if not os.path.exists(os.path.join(BUNDLE, "img", href[8:])):
                    bad.append((pid, href))
            else:
                m = re.match(r"([\w-]+\.md)(?:#(.*))?$", href)
                if m and m.group(1) in by_file and m.group(2) and m.group(2) not in heads[by_file[m.group(1)]]:
                    bad.append((pid, href))
        for src in re.findall(r"!\[[^\]\n]*\]\(([^)\s]+)\)", body):
            if not os.path.exists(os.path.join(BUNDLE, "img", src.replace("_static/", "", 1))):
                bad.append((pid, src))
    assert not bad, bad


def test_help_points_at_sections_that_exist():
    """F1 shows a section of a guide for each screen; a renamed heading would leave it empty."""
    _ix, text = pages()
    js = open(os.path.join(UI, "geminga_ui", "static", "js", "components", "docs.js"), encoding="utf-8").read()
    topics = re.findall(r'"(\w+)",\s*"([\w-]*)",\s*"[^"]+"\]', js)
    assert len(topics) >= 18
    for page, anchor in topics:
        assert page in text, page
        assert not anchor or anchor in headings(text[page]), (page, anchor)


def test_the_diy_guide_has_its_fourteen_numbered_exercises():
    _ix, text = pages()
    nums = re.findall(r"^## (\d+)\. ", text["diy"], flags=re.M)
    assert nums == [str(i) for i in range(1, 15)]


def test_the_library_tools_are_offered_through_the_interface(client, data_dir):
    s, r = client.post("/api/tools/describe_file", {"path": os.path.join(data_dir, "qc.parquet")})
    assert s == 200 and r["container"] == "parquet" and r["shape"]["rows"] > 0 and r["holds"]
    s, r = client.post("/api/tools/list_datasets", {"folder": data_dir, "limit": 3})
    assert s == 200 and r["shown"] == 3 and r["not_shown"] > 0
    s, r = client.post("/api/tools/describe_file", {"path": "/etc/hostname"})
    assert s == 400 and "outside the allowed folders" in r["error"]
    s, spec = client.get("/api/openapi.json")
    assert "/api/tools/describe_file" in spec["paths"]
