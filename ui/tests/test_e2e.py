"""The page in a real browser: sign in, every screen loads without a script error, the map draws.

Skipped when Playwright or a Chromium build is not installed. Set GEMINGA_UI_CHROMIUM to a
Chromium executable to use one Playwright did not install.
"""
from __future__ import annotations

import glob
import os
import urllib.parse

import pytest

from conftest import TOKEN

pw = pytest.importorskip("playwright.sync_api")


def _chromium():
    exe = os.environ.get("GEMINGA_UI_CHROMIUM")
    if exe:
        return exe
    hits = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux/chrome"))
    return hits[-1] if hits else None


ARGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=swiftshader",
        "--use-vulkan=swiftshader", "--ignore-gpu-blocklist", "--disable-background-networking",
        "--disable-component-update"]


@pytest.fixture(scope="module")
def page(client):
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch(executable_path=_chromium(), args=ARGS)
        except Exception as e:
            pytest.skip(f"no Chromium to drive: {e}")
        pg = browser.new_page(viewport={"width": 1280, "height": 860})
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        # a failed request names its address, so a failure says which call it was
        pg.on("console", lambda m: errors.append(f"{m.text} {(m.location or {}).get('url', '')}".strip())
              if m.type == "error" else None)
        pg.goto(client.base + f"/?token={TOKEN}")
        pg.wait_for_selector(".strip-figures b", state="attached")
        pg.errors = errors
        yield pg
        browser.close()


@pytest.mark.parametrize("route", ["#/", "#/datasets", "#/workspace", "#/catalog?tab=setup", "#/docs", "#/docs/diy", "#/compare", "#/study", "#/open", "#/peek", "#/journal", "#/library",
                                   "#/catalog", "#/inventory", "#/console", "#/fetch", "#/gpu", "#/jobs", "#/settings"])
def test_screen_loads_cleanly(page, client, route):
    page.errors.clear()
    page.goto(client.base + "/" + route)
    page.wait_for_selector("main h1", timeout=15000)
    page.wait_for_timeout(400)
    assert not [e for e in page.errors if "favicon" not in e], page.errors


def test_the_map_draws(page, client, chip):
    page.errors.clear()
    page.goto(client.base + f"/#/d/{chip}/map")
    page.wait_for_selector(".map-side", timeout=30000)
    text = ""
    for _ in range(120):                      # the page's CSP forbids eval, so poll from here
        text = page.inner_text(".map-side")
        if "Bins drawn" in text or "Points drawn" in text:
            break
        page.wait_for_timeout(250)
    assert "WebGPU" in text or "WebGL2" in text
    assert not page.errors, page.errors


def test_screens_read_bit_packed_frames(page, client, chip):
    """Off loopback every integer array arrives bit-packed; screens other than the map must read
    them too (the trail's coverage map once failed on exactly this)."""
    client.put("/api/settings", {"transport": "bitpack"})
    try:
        page.errors.clear()
        page.goto(client.base + f"/#/d/{chip}/trail")
        page.wait_for_selector("canvas.heat", timeout=20000)
        page.goto(client.base + "/#/journal?tab=datasets")
        page.wait_for_timeout(500)
        assert not page.errors, page.errors
    finally:
        client.put("/api/settings", {"transport": "auto"})


# ---- getting around ---------------------------------------------------------------------------

def _leave(page, client):
    """Go Home before closing what a screen shows: a screen still on view goes on asking for its
    dataset, and the 404s land in the next test. Home's sky means the old screen is gone (with
    view transitions `main h1` can still be the old screen's)."""
    page.goto(client.base + "/#/")
    page.wait_for_selector(".sky-section", state="attached", timeout=20000)


def _poll(page, fn, tries=240, every=250):
    """The page's CSP forbids eval, so conditions are polled from here (up to a minute: a slow
    runner draws its first WebGPU frame slowly; a passing check returns at once)."""
    for _ in range(tries):
        v = fn()
        if v:
            return v
        page.wait_for_timeout(every)
    return fn()


def _settled_url(page, quiet=3, every=250, tries=120):
    """The address once it has stopped changing (screens write it a moment after they move)."""
    last, same = None, 0
    for _ in range(tries):
        u = page.url
        same = same + 1 if u == last else 0
        if same >= quiet:
            return u
        last = u
        page.wait_for_timeout(every)
    return page.url


def _window(url):
    import urllib.parse
    q = urllib.parse.parse_qs(url.split("?", 1)[1]) if "?" in url else {}
    return [float(v) for v in q["window"][0].split(",")] if "window" in q else None


def _drawn(page):
    return _poll(page, lambda: "Bins drawn" in page.inner_text(".map-side") or "Points drawn" in page.inner_text(".map-side"))


def test_the_palette_finds_a_dataset_and_goes_there(page, client, chip):
    page.errors.clear()
    page.goto(client.base + "/#/")
    page.wait_for_selector("main h1")
    page.keyboard.press("Control+k")
    page.wait_for_selector(".palette-input")
    page.keyboard.type("chip")
    assert _poll(page, lambda: "chip.gef" in page.inner_text(".palette-list"))
    first = page.inner_text(".palette-item[aria-selected=true]")
    assert "chip.gef" in first
    page.keyboard.press("Enter")
    assert _poll(page, lambda: f"/d/{chip}" in page.url)
    page.wait_for_selector(".map-side", timeout=30000)
    assert not page.errors, page.errors


def test_a_bookmark_and_back_to_where_you_were(page, client, chip):
    page.errors.clear()
    page.goto(client.base + f"/#/d/{chip}/map")
    page.wait_for_selector(".map-side .bm")
    assert _drawn(page)
    page.focus(".map-stage")
    page.keyboard.press("b")
    assert _poll(page, lambda: page.locator(".bmlist li").count() >= 1)
    assert _poll(page, lambda: "window=" in page.url)
    before = _settled_url(page)
    page.fill(".map-toolbar .goto", "40, 80, 40, 80")
    page.keyboard.press("Enter")

    def jumped_there():
        w = _window(page.url)
        # the window shown is centred on the one asked for (wider on a wide screen)
        return w is not None and abs((w[0] + w[1]) / 2 - 60) <= 5 and abs((w[2] + w[3]) / 2 - 60) <= 5
    assert _poll(page, jumped_there), page.url
    jumped = _settled_url(page)
    page.go_back()
    assert _poll(page, lambda: page.url == before), (before, jumped, page.url)
    # bookmark 1 jumps back to the bookmarked view
    page.focus(".map-stage")
    page.keyboard.press("1")
    assert _poll(page, lambda: "window=" in page.url)
    assert not page.errors, page.errors


def test_the_datasets_screen_lists_by_type(page, client, chip):
    page.errors.clear()
    page.goto(client.base + "/#/datasets?type=map")
    page.wait_for_selector(".ds-table")
    assert _poll(page, lambda: "chip.gef" in page.inner_text(".ds-table"))
    page.goto(client.base + "/#/datasets?type=volume")
    assert _poll(page, lambda: "brain.nii.gz" in page.inner_text(".ds-table"))
    assert "chip.gef" not in page.inner_text(".ds-table")
    assert not page.errors, page.errors


def test_compare_moves_two_views_together(page, client, chip, data_dir):
    from conftest import open_ds
    img = open_ds(client, os.path.join(data_dir, "chip_ssdna.tif"))
    try:
        page.errors.clear()
        page.goto(client.base + f"/#/compare?a={chip}&b={img}")
        page.wait_for_selector(".cmp-body[data-ready='1']", timeout=60000)      # both sides drawn and linked
        page.wait_for_selector(".cmp-pane .viewer")
        def info():
            return page.inner_text(".cmp-pane .viewer-info")
        _poll(page, lambda: "x 0" in info())
        start = info()
        box = page.locator(".cmp-pane .map-stage").bounding_box()
        page.mouse.move(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.3)
        # the image follows the map: its own window changes with no input of its own. On a slow
        # software GPU the map may still be settling its first view: zoom again until it shows.
        moved = False
        for _ in range(4):
            for _ in range(5):
                page.mouse.wheel(0, -120)
                page.wait_for_timeout(60)
            if _poll(page, lambda: info() != start, tries=40):
                moved = True
                break
        assert moved, (start, page.inner_text(".cmp-body")[:600])
        assert not page.errors, page.errors
    finally:
        _leave(page, client)
        client.delete(f"/api/datasets/{img}")


def test_three_linked_slices_of_a_volume(page, client, data_dir):
    from conftest import open_ds
    vol = open_ds(client, os.path.join(data_dir, "brain.nii.gz"))
    try:
        page.errors.clear()
        page.goto(client.base + f"/#/d/{vol}/volume")
        page.wait_for_selector(".vol-pane")
        assert page.locator(".vol-pane").count() == 3
        assert _poll(page, lambda: "index=" in page.url)
        before = _settled_url(page)
        box = page.locator(".vol-pane").nth(0).bounding_box()
        page.mouse.click(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.35)
        assert _poll(page, lambda: page.url != before)
        assert not page.errors, page.errors
    finally:
        _leave(page, client)
        client.delete(f"/api/datasets/{vol}")


def test_page_down_moves_through_a_table(page, client, data_dir):
    from conftest import open_ds
    rows = open_ds(client, os.path.join(data_dir, "qc.parquet"))
    try:
        page.errors.clear()
        page.goto(client.base + f"/#/d/{rows}/rows?window=0,1000")
        page.wait_for_selector(".rows-side")
        assert _poll(page, lambda: "This window" in page.inner_text("main"))
        page.locator("main h2").first.click()
        page.keyboard.press("PageDown")
        assert _poll(page, lambda: "window=1000,2000" in page.url), page.url
        assert not page.errors, page.errors
    finally:
        _leave(page, client)
        client.delete(f"/api/datasets/{rows}")


def test_a_mask_over_a_scan_and_its_lesions(page, client, data_dir):
    from conftest import open_ds
    vol = open_ds(client, os.path.join(data_dir, "brain.nii.gz"))
    mask = open_ds(client, os.path.join(data_dir, "brain_mask.nii.gz"))
    try:
        page.errors.clear()
        page.goto(client.base + f"/#/d/{vol}/volume")
        page.wait_for_selector(".vol-pane")
        sel = page.locator("select[aria-label='Mask over the scan']")
        assert _poll(page, lambda: sel.count() > 0)
        sel.select_option(label="brain_mask.nii.gz")
        assert _poll(page, lambda: "label 2" in page.inner_text(".vol-side"))      # the legend: both labels drawn
        assert _poll(page, lambda: "3 lesions" in page.inner_text(".vol-side"))
        before = _settled_url(page)
        page.locator(".vol-pane").nth(0).focus()
        page.keyboard.press("n")
        assert _poll(page, lambda: _settled_url(page) != before)
        assert not page.errors, page.errors
    finally:
        _leave(page, client)
        client.delete(f"/api/datasets/{vol}")
        client.delete(f"/api/datasets/{mask}")


def test_a_study_moves_every_scan_together(page, client, data_dir):
    import urllib.parse
    root = os.path.join(data_dir, "study")
    try:
        page.errors.clear()
        page.goto(client.base + f"/#/study?root={urllib.parse.quote(root, safe='')}&subject=01")
        page.wait_for_selector(".study-pane", timeout=60000)        # six scans open first
        assert page.locator(".study-pane").count() == 4            # two timepoints, FLAIR and T1w
        assert _poll(page, lambda: "at=" in page.url)
        page.wait_for_selector(".tour-list li", timeout=60000)     # what changed, 1 to 2
        assert "1 new" in page.inner_text(".study-side")
        before = _settled_url(page)
        page.locator(".study-pane").nth(0).focus()
        page.keyboard.press("n")                                     # the new lesion first
        assert _poll(page, lambda: _settled_url(page) != before)
        page.keyboard.press("c")
        assert _poll(page, lambda: "plane=coronal" in page.url)
        page.go_back()                                               # Back undoes the plane
        assert _poll(page, lambda: "plane=axial" in page.url)
        assert not page.errors, page.errors
    finally:
        _leave(page, client)                                        # leave before the scans close
        s, r = client.get("/api/datasets")
        for d in r["datasets"]:
            if os.sep + "study" + os.sep in d["target"]:
                client.delete(f"/api/datasets/{d['id']}")


def test_datasets_by_folder_and_a_table_converted(page, client, data_dir):
    import shutil
    src = os.path.join(data_dir, "convert_e2e", "counts.csv")
    os.makedirs(os.path.dirname(src), exist_ok=True)
    with open(src, "w") as fh:
        fh.write("gene,count\n" + "".join(f"G{i},{i}\n" for i in range(500)))
    s, j = client.post("/api/index/scan", {})
    if s == 200:
        client.wait(j["job"])
    try:
        page.errors.clear()
        page.goto(client.base + "/#/datasets?by=folder")
        page.wait_for_selector(".ds-folder")
        text = page.inner_text("main")
        assert "As a study" in text                                  # the study folder offers itself
        row = page.locator(".ds-table tr", has_text="counts.csv")
        row.locator("button", has_text="Convert").click()
        page.wait_for_selector(".dialog")
        page.locator(".dialog button", has_text="Convert").click()
        assert _poll(page, lambda: "/d/" in page.url), page.url        # opened as a dataset
        assert _poll(page, lambda: "counts.parquet" in page.inner_text(".ds-head"))
        assert not page.errors, page.errors
    finally:
        _leave(page, client)                                        # leave before it closes
        s, r = client.get("/api/datasets")
        for d in r["datasets"]:
            if "convert_e2e" in d["target"]:
                client.delete(f"/api/datasets/{d['id']}")
        shutil.rmtree(os.path.dirname(src), ignore_errors=True)


def test_a_cohort_and_a_subject_aligned_flickered_and_measured(page, client, data_dir):
    import urllib.parse
    root = os.path.join(data_dir, "moved")
    q = urllib.parse.quote(root, safe="")
    try:
        page.errors.clear()
        # the cohort: the subject beside participants.tsv, its lesions counted
        page.goto(client.base + f"/#/study?root={q}")
        page.wait_for_selector(".cohort-bar", timeout=30000)
        assert "RRMS" in page.inner_text("main")                     # joined from participants.tsv
        page.locator(".cohort-count button").click()
        page.locator(".cohort-count p", has_text="3 of 3").wait_for(timeout=60000)
        row = page.locator("main tr.clickable", has_text="03")
        assert "3 → 4" in row.inner_text()
        row.click()
        # the subject: aligned, then flickered, then its lesions measured and followed
        page.wait_for_selector(".study-pane", timeout=60000)
        assert page.locator(".study-pane").count() == 6               # three timepoints, FLAIR and T1w
        page.locator(".study-align button", has_text="Align").click()
        page.wait_for_selector(".study-align .seg", timeout=90000)
        assert "Aligned to timepoint 1" in page.inner_text(".study-align")
        page.locator(".study-pane").nth(2).focus()
        page.keyboard.press("f")
        assert _poll(page, lambda: page.locator(".study-pane.flicked").count() >= 4)
        assert "showing timepoint 1" in page.locator(".study-pane").nth(2).inner_text()
        page.keyboard.press("f")
        assert _poll(page, lambda: page.locator(".study-pane.flicked").count() == 0)
        page.locator(".study-measure button").click()
        page.wait_for_selector(".study-charts", timeout=90000)
        text = page.inner_text(".study-lesions")
        assert "Over time" in text and "Tracks" in text
        page.locator(".study-lesions .tabs button", has_text="Timepoint 3").click()
        body = page.inner_text(".study-lesions-body")
        assert "New" in body and "enlarging" in body and "shrinking" in body
        before = _settled_url(page)
        page.locator(".study-lesions-body tr.clickable").first.click()
        assert _poll(page, lambda: _settled_url(page) != before)      # every scan went to it
        # the scanner's millimetres again, and back: the address keeps the choice
        page.locator(".study-align .seg button", has_text="Scanner mm").click()
        assert _poll(page, lambda: "aligned=0" in page.url)
        assert not page.errors, page.errors
    finally:
        _leave(page, client)
        s, r = client.get("/api/datasets")
        for d in r["datasets"]:
            if os.sep + "moved" + os.sep in d["target"]:
                client.delete(f"/api/datasets/{d['id']}")


def test_the_lesions_of_a_mask_measured_on_the_volume_screen(page, client, data_dir):
    from conftest import open_ds
    flair = open_ds(client, os.path.join(data_dir, "moved", "sub-03", "ses-1", "anat", "sub-03_ses-1_FLAIR.nii.gz"))
    open_ds(client, os.path.join(data_dir, "moved", "sub-03", "ses-1", "anat", "sub-03_ses-1_mask.nii.gz"))
    try:
        page.errors.clear()
        page.goto(client.base + f"/#/d/{flair}/volume")
        page.wait_for_selector(".vol-pane")
        # this scan's mask is open already, so it is drawn over the scan straight away
        page.locator("button", has_text="Measure the lesions").click(timeout=30000)
        page.wait_for_selector(".vol-lesions table", timeout=30000)
        text = page.inner_text(".vol-lesions")
        assert "3 lesions" in text and "FLAIR ÷ ring" in text
        before = _settled_url(page)
        page.locator(".vol-lesions tr.clickable").nth(1).click()
        assert _poll(page, lambda: _settled_url(page) != before)
        # another timepoint's mask over this scan goes through the alignment of the two
        s, r = client.post("/api/study/align", {"root": os.path.join(data_dir, "moved"), "subject": "03"})
        assert client.wait(r["job"], timeout=120)["state"] == "done"
        page.reload()
        page.wait_for_selector(".vol-pane")
        page.locator("select[aria-label='Mask over the scan']").select_option(label="Timepoint 2 mask")
        page.locator(".vol-side", has_text="through the alignment").wait_for(timeout=30000)
        assert not page.errors, page.errors
    finally:
        _leave(page, client)
        s, r = client.get("/api/datasets")
        for d in r["datasets"]:
            if os.sep + "moved" + os.sep in d["target"]:
                client.delete(f"/api/datasets/{d['id']}")


# ---- 0.5: look inside, the inventory's sheet and look-through ----------------------------------

def test_look_inside_a_cite_seq_matrix_head_then_tail(page, client, peek_dir):
    import urllib.parse
    page.errors.clear()
    page.goto(client.base + "/#/peek?path=" + urllib.parse.quote(os.path.join(peek_dir, "cite_10x.h5")))
    page.wait_for_selector("article.peek table.peek-matrix", timeout=30000)
    titles = page.locator(".peek-block h3").all_inner_texts()
    assert any(t.startswith("Gene Expression: first 10 cells") for t in titles)
    assert any(t.startswith("Antibody Capture: first 10 cells") for t in titles)
    assert any(t.startswith("CRISPR Guide Capture: first 10 cells") for t in titles)
    assert page.locator("table.peek-matrix td.z").count() > 0            # zeros drawn as dots
    page.locator("main").click(position={"x": 5, "y": 5})
    page.keyboard.press("t")
    page.locator(".peek-block h3", has_text="Gene Expression: last 10 cells").wait_for(timeout=30000)
    assert "end=tail" in page.url
    page.keyboard.press("+")
    page.locator(".peek-block h3", has_text="Gene Expression: last 20 cells").wait_for(timeout=30000)
    assert not page.errors, page.errors


def test_look_inside_from_the_open_screen(page, client, data_dir):
    import urllib.parse
    page.errors.clear()
    page.goto(client.base + "/#/open?path=" + urllib.parse.quote(data_dir))
    page.wait_for_selector(".files table")
    page.locator(".files tr", has_text="qc.parquet").locator("a[aria-label^='Look inside']").click()
    page.wait_for_selector("article.peek", timeout=30000)
    assert "Parquet" in page.inner_text("article.peek h2")
    page.locator(".seg button", has_text="Tail").click()
    page.locator(".peek-block h3", has_text="Last 10 rows").wait_for(timeout=30000)
    assert not page.errors, page.errors


def test_an_excel_sheet_given_from_the_browser_and_looked_through(page, client, peek_dir):
    client.delete("/api/inventory")
    page.errors.clear()
    page.goto(client.base + "/#/inventory")
    page.wait_for_selector(".inv-drop")
    page.set_input_files("input[type=file]", os.path.join(peek_dir, "datasets_of_interest.xlsx"))
    page.locator(".inv-chosen", has_text="datasets_of_interest.xlsx").wait_for(timeout=20000)
    page.select_option("select[aria-label=Sheet]", "Datasets")
    page.click("button:has-text('Read the sheet')")
    page.locator("h2", has_text="6 datasets").wait_for(timeout=30000)
    page.locator("table.t tbody tr", has_text="PBMC CITE-seq").first.click()
    page.wait_for_selector(".inv-look article.peek", timeout=30000)
    assert "12 antibodies" in page.inner_text(".inv-look article.peek h2")
    page.locator("main").click(position={"x": 5, "y": 5})
    page.keyboard.press("j")
    page.locator(".inv-card h2", has_text="Mouse brain Stereo-seq").wait_for(timeout=30000)
    page.wait_for_selector(".inv-nolook")
    assert not page.errors, page.errors


# ---------------------------------------------------------------------------------------------
# 0.6: the sky, the gallery, regions
# ---------------------------------------------------------------------------------------------

def _scanned(client):
    import time
    st, res = client.post("/api/index/scan", {})
    if st == 200 and res.get("job"):
        client.wait(res["job"])                     # the walk itself, not a moment before it
    for _ in range(200):
        st, d = client.get("/api/index")
        if d["index"]["state"] != "scanning" and d["entries"]:
            return d
        time.sleep(0.05)
    return d


def test_home_draws_every_dataset_as_a_star_and_a_pick_shows_its_card(page, client):
    d = _scanned(client)
    want = [e for e in d["entries"] if e.get("exists") is not False and not (e.get("dir") and e["kind"] == "folder")]
    page.errors.clear()
    page.goto(client.base + "/#/")
    page.wait_for_selector(".sky-chart svg g.star", timeout=20000)
    page.wait_for_timeout(300)
    assert page.locator(".sky-chart svg g.star").count() == min(len(want), 600)
    names = page.locator(".sky .glabel .gname").all_text_contents()
    assert "Maps" in names and "Cells and tables" in names
    # pick a star by the keyboard: the brightest first, then Enter
    page.locator(".sky-chart svg").focus()
    page.keyboard.press("ArrowRight")
    page.keyboard.press("Enter")
    card = page.locator(".sky-card")
    card.wait_for(state="visible", timeout=5000)
    assert card.locator(".sky-name").inner_text().strip()
    assert card.locator("a", has_text="Look inside").count() == 1
    page.keyboard.press("Escape")
    card.wait_for(state="hidden", timeout=5000)
    # and by the pointer: a click on a star's place
    box = page.locator(".sky-chart svg").bounding_box()
    star = page.locator(".sky-chart svg g.star").first
    sb = star.bounding_box()
    page.mouse.click(sb["x"] + sb["width"] / 2, sb["y"] + sb["height"] / 2)
    card.wait_for(state="visible", timeout=5000)
    assert box["width"] > 300
    assert not page.errors, page.errors


def test_where_you_were_and_the_gallery_show_pictures(page, client, data_dir, chip):
    _scanned(client)
    page.errors.clear()
    page.goto(client.base + "/#/datasets?view=gallery")
    page.wait_for_selector(".ds-gallery figure.plate", timeout=20000)
    # pictures drawn from the data load, and plates without one show an icon
    page.wait_for_function("""() => [...document.querySelectorAll('.ds-gallery img[data-thumb]')]
        .filter((i) => i.complete && i.naturalWidth > 1).length >= 3""", timeout=60000)
    gef = page.locator("figure.plate", has_text="chip.gef")
    assert gef.count() >= 1
    gef.first.locator("button.plate-name").click()
    page.wait_for_selector(".ds-side h2", timeout=5000)
    assert "chip.gef" in page.locator(".ds-side h2").inner_text()
    assert page.locator("figure.plate.selected").count() == 1
    # the table view comes back, and is remembered
    page.locator(".ds-view button", has_text="Table").click()
    page.wait_for_selector(".ds-table table", timeout=5000)
    assert not page.errors, page.errors
    page.goto(client.base + "/#/datasets?view=gallery")
    page.wait_for_selector(".ds-gallery", timeout=10000)


def test_look_inside_a_vcf_by_region_from_the_region_box(page, client, data_dir):
    import urllib.parse
    from geminga import genomics as gg
    d = os.path.join(data_dir, "regions")
    os.makedirs(d, exist_ok=True)
    src = os.path.join(d, "calls.vcf")
    if not os.path.exists(src + ".gz"):
        with open(src, "w") as fh:
            fh.write("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
            for c in ("chr1", "chr2"):
                for i in range(2000):
                    fh.write(f"{c}\t{1000 + i * 500}\t{c}_{i}\tACGT\tT\t50\tPASS\tDP=3\n")
        gg.index_tabix(gg.bgzip(src))
    page.errors.clear()
    page.goto(client.base + "/#/peek?path=" + urllib.parse.quote(src + ".gz"))
    page.wait_for_selector("form.peek-region input", timeout=30000)
    assert page.locator(".peek-block h3", has_text="Variants per contig").count() == 1
    page.locator("form.peek-region input").fill("chr2:100,001-110,000")
    page.locator("form.peek-region button[type=submit]").click()
    page.locator(".peek-block h3", has_text="in chr2:100,001-110,000").wait_for(timeout=30000)
    ids = page.locator(".peek-table tbody tr td:nth-child(3)").all_inner_texts()
    assert ids and all(x.startswith("chr2_") for x in ids)
    assert page.locator(".peek-table .bases .b-A").count() > 0           # REF drawn in its colours
    # a contig's chip looks at the whole contig
    page.locator(".peek-contigs .chip", has_text="chr1").click()
    page.locator(".peek-block h3", has_text="in chr1").wait_for(timeout=30000)
    assert not page.errors, page.errors


def test_the_console_reads_a_chat_and_streams_an_answer(page, client):
    from fakemodels import FakeModel
    page.errors.clear()
    s, c = client.post("/api/console/conversations", {"title": "Browser"})
    page.goto(client.base + f"/#/console?c={c['id']}")
    page.wait_for_selector(".cs-compose textarea")
    page.locator(".cs-mode button", has_text="Read a chat in").click()
    page.fill(".cs-compose textarea", "Claude: Try GSE131928 (Neftel 2019, Smart-seq2, human glioblastoma, 24,000 cells).")
    page.locator(".cs-send").click()
    page.wait_for_selector('.cs-card[data-lead="GSE131928"]', timeout=15000)
    assert "Homo sapiens" in page.inner_text('.cs-card[data-lead="GSE131928"]')
    fake = FakeModel("openai", [{"text": "Also **GSE84465** (Darmanis 2017, Smart-seq2 of glioblastoma)."}])
    try:
        client.put("/api/console/model", {"preset": "custom", "protocol": "openai", "base_url": fake.base_url, "model": "fake-1"})
        page.reload()
        page.wait_for_selector(".cs-model:not(.unset)")
        page.locator(".cs-mode button", has_text="Ask the model").click()
        page.fill(".cs-compose textarea", "More like that?")
        page.keyboard.press("Enter")
        page.wait_for_selector('.cs-card[data-lead="GSE84465"]', timeout=20000)
        page.wait_for_selector(".cs-turn.model .acc", timeout=10000)          # the answer names it, as a chip
        page.locator(".cs-turn.model .acc", has_text="GSE84465").click()
        page.wait_for_selector('.cs-card.flash[data-lead="GSE84465"]', timeout=5000)
        page.locator(".cs-basket-head button", has_text="Topics").click()
        page.wait_for_selector(".cs-topic, .cs-topics p", timeout=15000)
    finally:
        fake.close()
        client.put("/api/console/model", {"preset": "", "base_url": "", "model": ""})
    assert not [e for e in page.errors if "favicon" not in e], page.errors


def test_many_open_datasets_are_managed_from_one_screen(page, client, data_dir):
    """Select a range, park it, see the rail and the list follow; a parked dataset comes back by
    being looked at; a note written from the side panel shows in the trail."""
    from conftest import open_ds
    page.errors.clear()
    ids = [open_ds(client, os.path.join(data_dir, n), ram="64MB") for n in ("qc.parquet", "tissue.tif")]
    for d in ids:
        client.post(f"/api/datasets/{d}/resume", {})
    page.goto(client.base + "/#/workspace")
    page.wait_for_selector(".ws-row")
    n_rows = page.locator(".ws-row").count()
    assert n_rows == len(client.get("/api/datasets")[1]["datasets"]) >= 2
    page.fill(".ws-filters input[type=search]", "qc.parquet")
    _poll(page, lambda: page.locator(".ws-row").count() == 1)
    page.locator(".ws-row input[type=checkbox]").first.click()
    page.locator(".ws-selbar button", has_text="Park").click()
    _poll(page, lambda: page.locator(".ws-row.parked").count() == 1)
    assert client.get("/api/datasets")[1]["datasets"] and \
        [d for d in client.get("/api/datasets")[1]["datasets"] if d["id"] == ids[0]][0]["ram_reserved"] == 0
    # the rail marks it parked too
    assert page.locator(f".nav li.ds.parked a[href='#/d/{ids[0]}']").count() == 1
    # the side panel: a note, written against the dataset
    page.locator(".ws-row").first.click()
    page.wait_for_selector(".ws-side .trail-note-box textarea")
    page.fill(".ws-side .trail-note-box textarea", "a note from the manager")
    page.locator(".ws-side .trail-note-box button", has_text="Write the note").click()
    _poll(page, lambda: "a note from the manager" in page.locator(".ws-side").inner_text())
    s, t = client.get(f"/api/journal/trail?dataset={ids[0]}")
    assert any(n["text"] == "a note from the manager" for n in t["notes"])
    # resume from the row brings it back
    page.locator(".ws-row .ws-acts button[title=Resume]").click()
    _poll(page, lambda: page.locator(".ws-row.parked").count() == 0)
    assert not [e for e in page.errors if "favicon" not in e], page.errors


def test_docs_help_and_the_tour(page, client):
    """The guides open inside the interface, search finds a section, the DIY page remembers a
    ticked exercise, F1 shows the part of the guide for the screen on show, and the tour ends."""
    page.errors.clear()
    page.goto(client.base + "/#/docs")
    page.wait_for_selector(".docs-article h1")
    assert "Start here" in page.locator(".docs-article h1").inner_text()
    assert page.locator(".docs-pages a").count() == 9
    assert "**" not in page.locator(".docs-article").inner_text()[:600]       # bold around code is drawn
    # a link to another guide's section lands on it
    page.goto(client.base + "/#/docs/datasets")
    page.wait_for_selector(".docs-article h1")
    link = page.locator(".docs-article a[href^='#/docs/ui?h=']").first
    target = link.get_attribute("href").split("h=")[1]
    link.click()
    _poll(page, lambda: page.locator(f".docs-article [id='{target}']").count() == 1)
    # every picture of the interface guide loads
    _poll(page, lambda: page.evaluate("document.querySelectorAll('.docs-article img').length") > 3)
    page.evaluate("document.querySelectorAll('.docs-article img').forEach(i => { i.loading = 'eager'; })")
    _poll(page, lambda: page.evaluate("[...document.querySelectorAll('.docs-article img')].every(i => i.complete && i.naturalWidth > 0)"))
    # search across the guides
    page.fill(".docs-side input[type=search]", "semicolon sheet")
    page.wait_for_selector(".docs-hits li")
    assert "Managing datasets" in page.locator(".docs-hits li").first.inner_text()
    page.locator(".docs-hits li a").first.click()
    _poll(page, lambda: "Managing datasets" in page.locator(".docs-article h1").inner_text())
    # the DIY page keeps count, and remembers
    page.goto(client.base + "/#/docs/diy")
    page.wait_for_selector(".diy-progress")
    assert page.locator(".diy-check input").count() == 14
    page.locator(".diy-check input").nth(2).check()
    assert "1 of 14" in page.locator(".diy-progress").inner_text()
    page.reload()
    page.wait_for_selector(".diy-progress")
    assert page.locator(".diy-check input").nth(2).is_checked() and "1 of 14" in page.locator(".diy-progress").inner_text()
    page.locator(".diy-progress button").click()
    assert "0 of 14" in page.locator(".diy-progress").inner_text()
    # F1: the guide for the screen on show
    page.goto(client.base + "/#/catalog")
    page.wait_for_selector(".screen-head h1")
    page.keyboard.press("F1")
    page.wait_for_selector(".help-drawer .md")
    assert page.locator(".help-drawer h2").first.inner_text() == "The catalog"
    assert "Scan a folder" in page.locator(".help-body").inner_text()
    page.locator(".help-drawer footer a", has_text="Open in Docs").click()
    _poll(page, lambda: page.locator(".help-drawer").count() == 0 and "/docs/ui" in page.url)
    # the rail's button does the same, and Escape closes it
    page.locator(".rail-help").click()
    page.wait_for_selector(".help-drawer")
    page.keyboard.press("Escape")
    _poll(page, lambda: page.locator(".help-drawer").count() == 0)
    # the tour: offered once on Home, six stops, then gone for good
    page.evaluate("localStorage.removeItem('geminga.tour.seen')")
    page.goto(client.base + "/#/")
    page.wait_for_selector(".home-welcome button")
    assert page.locator(".tasks .task").count() == 7
    page.locator(".home-welcome button").first.click()
    page.wait_for_selector(".guide-card")
    seen = []
    for _ in range(6):
        seen.append(page.locator(".guide-card h2").inner_text())
        page.locator(".guide-card .btn.primary").click()
    assert len(set(seen)) == 6 and page.locator(".guide-tour").count() == 0
    page.reload()
    page.wait_for_selector(".tasks .task")
    assert page.locator(".home-welcome").count() == 0
    assert not [e for e in page.errors if "favicon" not in e], page.errors


def test_a_first_visit_asks_for_one_folder(page, client):
    """With no folder named, Home and Open ask for one in place, say plainly when a path is not
    a folder on the server, and go on to the datasets when it is."""
    roots = client.get("/api/files/roots")[1]["roots"]
    assert roots
    try:
        for r in roots:
            client.delete("/api/files/roots?path=" + urllib.parse.quote(r, safe=""))
        page.goto(client.base + "/#/open")
        page.wait_for_selector(".first-folder input")
        assert "no folder" in page.locator(".first h3").inner_text().lower()
        page.goto(client.base + "/#/")
        page.wait_for_selector(".sky-empty .first-folder input")
        assert page.locator(".first h3").inner_text() == "Where is your data?"
        page.fill(".first-folder input", "/no/such/folder/anywhere")
        page.locator(".first-folder button").click()
        _poll(page, lambda: "is not a folder on" in page.locator(".first-say").inner_text())
        page.errors.clear()                                     # that 404 was the point
        page.fill(".first-folder input", roots[0])
        page.locator(".first-folder button").click()
        _poll(page, lambda: page.locator(".first-folder").count() == 0)
        assert roots[0] in client.get("/api/files/roots")[1]["roots"]
    finally:
        have = client.get("/api/files/roots")[1]["roots"]
        for r in roots:
            if r not in have:
                client.post("/api/files/roots", {"path": r})
    assert not [e for e in page.errors if "favicon" not in e], page.errors
