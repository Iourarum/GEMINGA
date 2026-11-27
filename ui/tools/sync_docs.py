"""Copy the guides the interface shows on its Docs page from `docs/` into the package.

    python ui/tools/sync_docs.py            # write ui/geminga_ui/static/docs/
    python ui/tools/sync_docs.py --check    # exit 1 if the bundle is out of date (CI, tests)

`docs/` is the only place a guide is edited. The interface ships a copy so that Docs works with
no network and matches the version installed. Markdown is copied byte for byte; the images a
page refers to are copied beside it (screenshots halved to keep the wheel small). `index.json`
lists the pages in the order the Docs page shows them.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
DOCS = os.path.join(REPO, "docs")
OUT = os.path.join(REPO, "ui", "geminga_ui", "static", "docs")

#: (id, file in docs/, title in the list, group, one line under the title)
PAGES = [
    ("start", "start.md", "Start here", "Using GEMINGA", "The interface in ten minutes, in eight steps"),
    ("ui", "ui.md", "The interface, screen by screen", "Using GEMINGA", "Every screen and what each control does"),
    ("datasets", "datasets.md", "Managing datasets", "Using GEMINGA", "The catalog, what a file says, projects, and where you were"),
    ("llm", "llm.md", "Working with language models", "Using GEMINGA", "Tools a model can call, MCP, and the cheat sheet"),
    ("mentions", "mentions.md", "Datasets from a conversation", "Using GEMINGA", "Pick up accessions from a chat, check them, group them"),
    ("journal", "journal.md", "The journal", "Reference", "Every piece read: the record, search, replay"),
    ("workspace", "workspace.md", "Workspaces and budgets", "Reference", "Slices, cells, and the ceiling, from Python"),
    ("architecture", "architecture.md", "The maintainer's map", "Changing GEMINGA", "How it is built, at four levels of detail"),
    ("diy", "diy.md", "DIY: change it yourself", "Changing GEMINGA", "Fourteen exercises, from a facet spelling to a Rust function"),
]
MAX_WIDTH = 1500
IMG = re.compile(r"\]\((_static/[^)\s]+)\)")


def _image(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if src.lower().endswith(".png"):
        try:
            from PIL import Image
            with Image.open(src) as im:
                if im.width > MAX_WIDTH:
                    h = round(im.height * MAX_WIDTH / im.width)
                    im = im.convert("RGB").resize((MAX_WIDTH, h), Image.LANCZOS)
                    im = im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
                    im.save(dst, optimize=True)
                    return
        except ImportError:
            pass
    shutil.copyfile(src, dst)


def build(out: str) -> dict:
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)
    pages, images = [], set()
    for pid, name, title, group, summary in PAGES:
        with open(os.path.join(DOCS, name), encoding="utf-8") as fh:
            text = fh.read()
        with open(os.path.join(out, f"{pid}.md"), "w", encoding="utf-8") as fh:
            fh.write(text)
        images.update(IMG.findall(text))
        pages.append({"id": pid, "file": name, "title": title, "group": group, "summary": summary,
                      "words": len(text.split()),
                      "sha": hashlib.blake2b(text.encode(), digest_size=8).hexdigest()})
    for rel in sorted(images):
        src = os.path.join(DOCS, rel)
        if os.path.exists(src):
            _image(src, os.path.join(out, "img", rel[len("_static/"):]))
    index = {"pages": pages, "images": sorted(i[len("_static/"):] for i in images)}
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=1)
    return index


def stale() -> list:
    """The pages whose bundled copy differs from docs/ (or is missing)."""
    out = []
    try:
        with open(os.path.join(OUT, "index.json"), encoding="utf-8") as fh:
            have = {p["id"]: p for p in json.load(fh)["pages"]}
    except (OSError, ValueError):
        return [p[0] for p in PAGES]
    for pid, name, *_ in PAGES:
        with open(os.path.join(DOCS, name), encoding="utf-8") as fh:
            text = fh.read()
        try:
            with open(os.path.join(OUT, f"{pid}.md"), encoding="utf-8") as fh:
                same = fh.read() == text
        except OSError:
            same = False
        if not same or pid not in have:
            out.append(pid)
    return out + [p for p in have if p not in {x[0] for x in PAGES}]


if __name__ == "__main__":
    if "--check" in sys.argv:
        bad = stale()
        if bad:
            print("the Docs bundle is out of date for: " + ", ".join(bad) + "\nrun: python ui/tools/sync_docs.py")
            sys.exit(1)
        print("the Docs bundle matches docs/")
    else:
        ix = build(OUT)
        size = sum(os.path.getsize(os.path.join(dp, n)) for dp, _, ns in os.walk(OUT) for n in ns)
        print(f"{len(ix['pages'])} pages, {len(ix['images'])} images, {size / 1e6:.1f} MB -> {OUT}")
