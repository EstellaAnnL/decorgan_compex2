"""Procedural candidates, result indexing and input bundles."""

import json
import os


from . import config as C
from .caseformat import Case
from .dataset import load_index
from .grid import Vox, write_u8_gz
from .ingest import RUN_FORMAT, ingest
from .transform import STANDARD, case_to_model, full_spec
from .viewer import write_index


def write_run(out_dir, case, occ_case_vox, method, label, style_assignment, checkpoint_id="",
              transform=STANDARD, notes=""):
    """Write a candidate exactly as a model host would: model frame + run.json."""
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    spec = full_spec(transform, case.shape)
    model_bytes = case_to_model(occ_case_vox.to_bytes(), case.shape, spec)
    write_u8_gz(os.path.join(out_dir, "occupancy.u8.gz"), model_bytes)
    run = {
        "format": RUN_FORMAT, "method": method, "run_label": label, "case_id": case.id,
        "checkpoint_id": checkpoint_id, "style_assignment": style_assignment,
        "grid": {"file": "occupancy.u8.gz", "shape": spec["model_shape"], "dtype": "uint8",
                 "encoding": "binary", "threshold": 0.4, "transform": spec,
                 "voxel_size_m": C.VOXEL_M, "case_grid_origin_m": case.m["grid_origin_m"],
                 "source_sha256": case.m["files"]["flat"]["sha256"]},
        "notes": notes,
    }
    p = os.path.join(out_dir, "run.json")
    with open(p, "w") as f:
        json.dump(run, f, indent=1)
    return p


def perturbed(case):
    """Procedural target plus deliberate defects: spill outside the mask, a floating
    blob inside the mask and a removed protected cell. Used to prove the checks fire."""
    t = case.vox("target")
    L = case.L
    S = case.shape
    spill = Vox.box(S, L["gx0"] + 2, L["gx0"] + 6, L["fy"], L["fy"] + 3, 2, 6)          # ground storey, protected
    x0, x1 = L["inter"]["A"]
    zf = L["floors"][1]
    blob = Vox.box(S, x0 + 2, x0 + 5, L["fy"] + 16, L["fy"] + 19, zf + 10, zf + 13)    # inside zone A edit box, detached
    hole = Vox.box(S, L["gx0"] + 1, L["gx0"] + 2, L["fy"] - 1, L["fy"], 1, 2)           # protected solid cell removed
    return ((t | spill | blob) - hole)


def run_procedural(build_dir, splits=("dev", "acceptance"), log=print):
    cases_dir = os.path.join(build_dir, "cases")
    idx = load_index(cases_dir)
    staging = os.path.join(build_dir, "returned")
    results = os.path.join(build_dir, "results")
    entries = []
    for c in idx["cases"]:
        if c["split"] not in splits or c["variant"] == "flat":
            continue
        case = Case(os.path.join(cases_dir, c["case_id"]))
        sa = {k: "procedural:%s" % v for k, v in case.m["intervention"]["assignment"].items()}
        runp = write_run(os.path.join(staging, "procedural", c["case_id"], "target"), case,
                         case.vox("target"), "procedural", "target", sa,
                         notes="procedural target routed through the model ingestion path")
        out = os.path.join(results, "procedural", c["case_id"], "target")
        ingest(case.dir, runp, out)
        entries.append(_entry(results, out, case, "procedural", sa))
        log("ingested procedural %s" % c["case_id"])
    # deliberate-defect candidate on one development case
    dev = sorted(i["case_id"] for i in idx["cases"] if i["split"] == "dev" and i["variant"] == "mixAB")[0]
    case = Case(os.path.join(cases_dir, dev))
    runp = write_run(os.path.join(staging, "procedural_defects", dev, "perturbed"), case, perturbed(case),
                     "procedural_defects", "perturbed", {"A": "procedural:balcony", "B": "procedural:loggia"},
                     notes="target + spill outside mask + detached blob inside mask + removed protected cell")
    out = os.path.join(results, "procedural_defects", dev, "perturbed")
    ingest(case.dir, runp, out)
    entries.append(_entry(results, out, case, "procedural_defects", {"A": "balcony", "B": "loggia"}))
    log("ingested deliberate-defect candidate %s" % dev)
    return entries


def _entry(results, out, case, method, sa):
    with open(os.path.join(out, "metrics.json")) as f:
        m = json.load(f)
    z = m["composite"]["geometry"]["zones"]
    return {"href": os.path.relpath(os.path.join(out, "viewer.html"), results), "case_id": case.id,
            "method": method, "split": case.m["split"],
            "assignment": ", ".join("%s: %s" % (k, v) for k, v in sorted(sa.items())),
            "summary": "A %s, B %s" % (z["A"]["detected"], z["B"]["detected"])}


def rebuild_index(build_dir):
    results = os.path.join(build_dir, "results")
    entries = []
    for root, _, files in os.walk(results):
        if "ingest.json" in files and "viewer.html" in files:
            with open(os.path.join(root, "ingest.json")) as f:
                info = json.load(f)
            case = Case(os.path.join(build_dir, "cases", info["case_id"]))
            entries.append(_entry(results, root, case, info["method"], info.get("style_assignment", {})))
    entries.sort(key=lambda e: (e["method"], e["case_id"], e["href"]))
    write_index(os.path.join(results, "index.html"), entries)
    from .performance import write_page
    write_page(results)                    # results/performance.html: sun and space, before vs target vs model
    return entries


def record_browser_check(build, results_path, browser=""):
    """Store an interactive browser check (tools/browser_check.js output per viewer) with
    the sha256 of each viewer file so later validation can detect stale records."""
    import datetime
    import hashlib
    with open(results_path) as f:
        results = json.load(f)
    hashes = {}
    for rel in results:
        p = os.path.join(build, rel)
        with open(p, "rb") as fh:
            hashes[rel] = hashlib.sha256(fh.read()).hexdigest()
    rec = {"recorded_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "browser": browser, "method": "viewer pages served from the build folder over 127.0.0.1 and opened in a browser; "
                                         "tools/browser_check.js run in each page (camera presets, section buttons, clip toggle, "
                                         "pixel-level section check against the embedded grids, WebGL draw check)",
           "pass": all(r.get("pass") for r in results.values()),
           "viewer_sha256": hashes, "results": results}
    vdir = os.path.join(build, "validation")
    if not os.path.isdir(vdir):
        os.makedirs(vdir)
    out = os.path.join(vdir, "browser_check.json")
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    return out
