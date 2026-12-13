"""Repeatable validation: shared checks, then this repository's model path (config.METHOD).
Non-zero exit on any failure."""

import base64
import datetime
import glob
import gzip
import json
import os

import subprocess
import sys

from . import config as C
from .caseformat import Case
from .dataset import load_index
from .grid import Vox, read_u8_gz, size, write_u8_gz
from .ingest import IngestError, ingest
from .metrics import evaluate
from .solar import ray_blocked, sun_enu, sun_samples
from .transform import STANDARD, case_to_model, crop_spec, determinant, full_spec, model_to_case

# facade/toolkit/compex2/validate.py -> the repository root (decorgan_compex2/ or decollage_compex2/)
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
UPSTREAM = {
    "decorgan": os.environ.get("DECORGAN_UPSTREAM", os.path.expanduser("~/Documents/GitHub/DECOR-GAN")),
    "decollage": os.environ.get("DECOLLAGE_UPSTREAM", os.path.expanduser("~/Documents/GitHub/DECOLLAGE")),
}
# original files changed for the facade task (each change is marked "# FACADE:")
CHANGED = {
    "decorgan": ["main.py", "modelAE.py"],
    "decollage": ["main.py", "modelAEPM.py"],
}
# original files kept under another name (README.md is this project's README)
RENAMED = {"README.md": "README_original.md"}


# ---------------------------------------------------------------- criteria

def write_criteria(build):
    cases_dir = os.path.join(build, "cases")
    idx = load_index(cases_dir)
    with open(os.path.join(cases_dir, "feature_sizes.json")) as f:
        feats = json.load(f)
    acc = idx["splits"]["acceptance"]
    crit = {
        "written_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "written_before_model_outputs": not glob.glob(os.path.join(build, "results", "decorgan", "*")) and
                                        not glob.glob(os.path.join(build, "results", "decollage", "*")),
        "development_buildings": idx["splits"]["dev"],
        "acceptance_buildings": acc,
        "acceptance_policy": "acceptance buildings are never used for tuning; if one is, replace it with a fresh comparable building (new seed) and record why",
        "decorgan_acceptance": [{"case": "%s_%s" % (b, v), "exemplar_intervention": v,
                                 "expected": {"A": v, "B": v}} for b in acc for v in ("balcony", "loggia")],
        "decollage_acceptance": [{"case": "%s_%s" % (b, v), "expected": e}
                                 for b in acc for v, e in (("mixAB", {"A": "balcony", "B": "loggia"}),
                                                           ("mixBA", {"A": "loggia", "B": "balcony"}))],
        "minimum_resolvable": feats,
        "tolerances": {
            "alignment_cells": 0,
            "procedural_depth_m": 0.0,
            "model_depth_m": 0.4,
            "model_depth_fine_voxels": 4,
            "model_depth_basis": "one DECOR-GAN coarse cell (0.4 m); half a DECOLLAGE coarse cell",
            "protected_cells_after_composite": 0,
            "composite_floating_components_max": 0,
            "composite_detached_added_components_max": 0,
            "zone_classification": "the class detected in each zone of the composite must equal the expected intervention",
            "raw_spill": "measured and reported for every raw output; not a pass/fail gate",
            "decollage_z_field_min_fraction": 0.75,
        },
        "solar_settings": C.SOLAR,
    }
    vdir = os.path.join(build, "validation")
    if not os.path.isdir(vdir):
        os.makedirs(vdir)
    p = os.path.join(vdir, "criteria.json")
    if os.path.exists(p):
        with open(p) as f:
            old = json.load(f)
        # keep the original timestamp/flag so criteria stay fixed once model outputs exist
        crit["written_at"] = old.get("written_at", crit["written_at"])
        crit["written_before_model_outputs"] = old.get("written_before_model_outputs", crit["written_before_model_outputs"])
    with open(p, "w") as f:
        json.dump(crit, f, indent=1)
    return p


# ---------------------------------------------------------------- helpers

class Report(object):
    def __init__(self):
        self.rows = []

    def add(self, stage, name, ok, observed=None, expected=None, evidence=None, case=None, ids=None):
        status = "PASS" if ok is True else ("FAIL" if ok is False else "NOT RUN")
        self.rows.append({"stage": stage, "check": name, "status": status, "case": case, "ids": ids or {},
                          "observed": observed, "expected": expected, "evidence": evidence})
        return ok is True


def _load(path):
    with open(path) as f:
        return json.load(f)


def asymmetric_fixture():
    S = (7, 5, 3)
    v = Vox(S)
    for (x, y, z) in [(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1), (6, 4, 2), (5, 4, 2), (3, 2, 1)]:
        v = v | Vox.box(S, x, x + 1, y, y + 1, z, z + 1)
    return v


def mirror(v, axis):
    nx, ny, nz = v.shape
    out = Vox(v.shape)
    for i in v.positions():
        x, y, z = v.coords(i)
        c = [x, y, z]
        c[axis] = v.shape[axis] - 1 - c[axis]
        out = out | Vox.box(v.shape, c[0], c[0] + 1, c[1], c[1] + 1, c[2], c[2] + 1)
    return out


def decode_scene(html_path):
    with open(html_path) as f:
        page = f.read()
    a = page.index('<script id="scene" type="application/json">') + len('<script id="scene" type="application/json">')
    b = page.index("</script>", a)
    return json.loads(page[a:b].replace("<\\/", "</"))


def bits_from_b64gz(s, shape):
    raw = gzip.decompress(base64.b64decode(s))
    return Vox(shape, int.from_bytes(raw, "little"))


# ---------------------------------------------------------------- shared checks

def check_fixture(rep, tmp):
    st = "1 fixture"
    v = asymmetric_fixture()
    rep.add(st, "fixture_is_asymmetric_on_every_axis",
            all(mirror(v, a) != v for a in range(3)), observed="mirror differs on x,y,z", expected="all differ")
    p = os.path.join(tmp, "fixture.u8.gz")
    write_u8_gz(p, v.to_bytes())
    back = Vox.from_bytes(v.shape, read_u8_gz(p, v.n))
    rep.add(st, "export_import_roundtrip", back == v, observed=back.count(), expected=v.count())
    spec = full_spec(STANDARD, v.shape)
    m = case_to_model(v.to_bytes(), v.shape, spec)
    c, _ = model_to_case(m, v.shape, spec)
    rep.add(st, "model_frame_roundtrip", Vox.from_bytes(v.shape, c) == v, expected="identical")
    # spot-check the axis mapping on a known cell: case (6,4,2) -> model (x, z, NY-1-y) = (6,2,0)
    ms = spec["model_shape"]
    rep.add(st, "model_frame_axis_mapping", m[(6 * ms[1] + 2) * ms[2] + 0] == 1 and m[(0 * ms[1] + 0) * ms[2] + 4] == 1,
            observed="case(6,4,2)->model(6,2,0); case(0,0,0)->model(0,0,4)", expected="occupied")
    rep.add(st, "standard_transform_is_rotation", determinant(spec) == 1, observed=determinant(spec), expected=1)
    cs = crop_spec(spec, v.shape, [1, -1, 1], [5, 4, 3])
    cm = case_to_model(v.to_bytes(), v.shape, cs)
    cc, cover = model_to_case(cm, v.shape, cs)
    cov = Vox.from_bytes(v.shape, cover)
    rep.add(st, "crop_window_recovery", Vox.from_bytes(v.shape, cc) == (v & cov) and cov.count() > 0,
            observed="%d covered cells" % cov.count(), expected="window contents recovered exactly")
    bad = dict(full_spec(STANDARD, v.shape))
    bad["flip"] = [True, False, True]
    reflected = Vox.from_bytes(v.shape, model_to_case(case_to_model(v.to_bytes(), v.shape, bad), v.shape, spec)[0])
    rep.add(st, "reflection_detected", determinant(bad) == -1 and reflected != v,
            observed="det %d, mismatch %s" % (determinant(bad), reflected != v), expected="det -1 and mismatch")


def check_physical(rep, cases_dir, ids):
    st = "1 fixture"
    for cid in ids:
        case = Case(os.path.join(cases_dir, cid))
        ok = True
        for cell in [(0, 0, 0), (17, 93, 41), (127, 127, 127)]:
            ok &= case.m_to_cell(*case.cell_center_m(*cell)) == cell
        L = case.L
        facade_y_m = case.m["grid_origin_m"][1] + L["fy"] * C.VOXEL_M
        rep.add(st, "physical_coordinates_roundtrip", ok and abs(facade_y_m) < 1e-9, case=cid,
                observed="facade plane at y=%.6f m" % facade_y_m, expected="cell->m->cell identity, facade at y=0")


def check_procedural(rep, cases_dir, idx, buildings):
    st = "2 procedural"
    for bid in buildings:
        b = [x for x in idx["buildings"] if x["id"] == bid][0]
        P, R = b["balcony_depth_m"], b["loggia_depth_m"]
        for variant in ("balcony", "loggia", "mixAB", "mixBA"):
            case = Case(os.path.join(cases_dir, "%s_%s" % (bid, variant)))
            m = evaluate(case, case.vox("target"), "target")
            g = m["geometry"]
            exp = case.m["intervention"]["assignment"]
            n_up = b["storeys"] - 1
            for zn in ("A", "B"):
                z = g["zones"][zn]
                ok = z["detected"] == exp[zn]
                if exp[zn] == "balcony":
                    ok &= z["projection"]["median_m"] == P and z["projection"]["max_m"] == P
                    w = (case.L["inter"][zn][1] - case.L["inter"][zn][0]) * C.VOXEL_M
                    ok &= abs(z["added_volume_m3"] - n_up * w * P * C.SLAB_T_M) < 1e-6
                    obs = "%s, proj %.2f/%.2f m, %.3f m3" % (z["detected"], z["projection"]["median_m"], z["projection"]["max_m"], z["added_volume_m3"])
                    expd = "balcony, proj %.2f m, %.3f m3" % (P, n_up * w * P * C.SLAB_T_M)
                else:
                    ok &= z["recess"]["median_m"] == R and z["recess"]["max_m"] == R
                    obs = "%s, recess %.2f/%.2f m" % (z["detected"], z["recess"]["median_m"], z["recess"]["max_m"])
                    expd = "loggia, recess %.2f m" % R
                rep.add(st, "zone_%s_dimensions" % zn, ok, observed=obs, expected=expd, case=case.id)
            rep.add(st, "edits_inside_edit_mask", g["changed_cells_outside_edit_mask"] == 0, case=case.id,
                    observed=g["changed_cells_outside_edit_mask"], expected=0)
            rep.add(st, "added_volumes_attached", g["detached_added_components"] == 0 and g["floating_components"] == 0,
                    case=case.id, observed="%d detached, %d floating" % (g["detached_added_components"], g["floating_components"]),
                    expected="0, 0")
            rep.add(st, "loggia_keeps_floor", g["removed_below_storey_floor_cells"] == 0, case=case.id,
                    observed=g["removed_below_storey_floor_cells"], expected=0)
            if variant == "balcony":
                rep.add(st, "balcony_adds_cells", g["added_cells"] > 0 and g["removed_cells"] == 0, case=case.id,
                        observed="+%d / -%d" % (g["added_cells"], g["removed_cells"]), expected="+n / -0")
            if variant == "loggia":        # the roof feature may add cells; the facade zones must only lose cells
                za = sum(g["zones"][z]["added_volume_m3"] for z in ("A", "B"))
                rep.add(st, "loggia_removes_cells", g["removed_cells"] > 0 and za == 0, case=case.id,
                        observed="zones +%.3f m3 / -%d cells" % (za, g["removed_cells"]), expected="+0 / -n")
            roof = case.m["semantics"]["roof"]
            added_roof = (case.vox("target") - case.vox("flat")) & case.zone_vox("roof")
            rep.add(st, "roof_feature_matches_record", added_roof.count() == roof["cells"] and
                    (roof["cells"] > 0) == (roof["kind"] != "none"), case=case.id,
                    observed="%s, %d cells" % (roof["kind"], added_roof.count()), expected="%s, %d cells" % (roof["kind"], roof["cells"]))
            sp = m["spatial"]["storeys"]
            ok = all(abs(r["enclosed_area_m2_proxy"] - r["enclosed_area_m2_semantic"]) < 1e-6 and
                     abs(r["outdoor_floor_area_m2_proxy"] - r["outdoor_floor_area_m2_semantic"]) < 1e-6 for r in sp)
            rep.add(st, "area_proxy_matches_semantic_record", ok, case=case.id,
                    observed=[(r["enclosed_area_m2_proxy"], r["outdoor_floor_area_m2_proxy"]) for r in sp],
                    expected=[(r["enclosed_area_m2_semantic"], r["outdoor_floor_area_m2_semantic"]) for r in sp])


def check_metric_fixtures(rep, cases_dir, ids):
    st = "4 metrics"
    for cid in ids:
        case = Case(os.path.join(cases_dir, cid))
        m = evaluate(case, case.vox("flat"), "flat")
        W, D = case.m["building"]["width_m"], case.m["building"]["depth_m"]
        ok = all(abs(r["enclosed_area_m2_proxy"] - W * D) < 1e-6 and r["outdoor_floor_area_m2_proxy"] == 0
                 for r in m["spatial"]["storeys"])
        rep.add(st, "box_area_known_answer", ok, case=cid, observed=[r["enclosed_area_m2_proxy"] for r in m["spatial"]["storeys"]],
                expected="%.2f m2 per storey (%.1f x %.1f)" % (W * D, W, D))
    S = (20, 20, 20)
    roof = Vox.box(S, 5, 15, 5, 15, 10, 12)
    up = (0.0, 0.0, 1.0)
    rep.add(st, "solar_clear_ray", not ray_blocked(roof, (2.5, 2.5, 1.5), up), observed="unblocked", expected="unblocked")
    rep.add(st, "solar_blocked_ray", ray_blocked(roof, (10.5, 10.5, 1.5), up), observed="blocked by roof", expected="blocked")
    diag = (0.0, 0.6, 0.8)
    rep.add(st, "solar_oblique_ray", ray_blocked(roof, (10.5, 2.5, 1.5), diag) and not ray_blocked(roof, (10.5, 17.5, 1.5), diag),
            observed="oblique ray blocked under the roof edge, clear beyond it", expected="blocked / clear")
    e, n, u = sun_enu(40.0, 80, 12)
    import math
    alt = math.degrees(math.asin(u))
    rep.add(st, "sun_position_equinox_noon", abs(alt - 50.0) < 1.0 and n < 0 and abs(e) < 1e-9,
            observed="altitude %.2f deg, north component %.3f" % (alt, n), expected="~50 deg, due south")
    samples = sun_samples(C.SOLAR, 180)
    noon = [s for s in samples if s["day"] == 172 and s["hour"] == 12][0]["dir_grid"]
    rep.add(st, "south_facade_faces_noon_sun", noon[1] > 0, observed="grid +y component %.3f" % noon[1], expected="> 0")


def check_ingestion(rep, build, idx):
    st = "3 ingestion"
    results = os.path.join(build, "results")
    hashes = set()
    for p in sorted(glob.glob(os.path.join(results, "procedural", "*", "*", "ingest.json"))):
        info = _load(p)
        d = os.path.dirname(p)
        case = Case(os.path.join(build, "cases", info["case_id"]))
        comp = Vox.from_bytes(case.shape, read_u8_gz(os.path.join(d, "composite.u8.gz"), size(case.shape)))
        m = _load(os.path.join(d, "metrics.json"))
        hashes.update(m[r]["solar"]["settings_hash"] for r in m)
        rep.add(st, "ingest_checks_pass", all(c["pass"] for c in info["checks"]), case=info["case_id"],
                observed=[c["check"] for c in info["checks"] if c["pass"]], expected="all")
        rep.add(st, "procedural_candidate_equals_target", comp == case.vox("target"), case=info["case_id"],
                observed=info["composite_sha256"][:12], expected=case.vox("target").sha256()[:12])
        rep.add(st, "protected_cells_exact", info["protected_cells_differing_after_composite"] == 0 and
                ((comp ^ case.vox("flat")) - case.vox("edit_mask")).count() == 0, case=info["case_id"],
                observed=info["protected_cells_differing_after_composite"], expected=0)
    for p in glob.glob(os.path.join(results, "procedural_defects", "*", "*", "ingest.json")):
        info = _load(p)
        m = _load(os.path.join(os.path.dirname(p), "metrics.json"))
        rep.add(st, "defects_raw_spill_detected", info["raw_spill_cells_outside_edit_mask"] == 49, case=info["case_id"],
                observed=info["raw_spill_cells_outside_edit_mask"], expected="49 (48 spill + 1 removed protected cell)")
        rep.add(st, "defects_protected_restored", info["protected_cells_differing_after_composite"] == 0,
                case=info["case_id"], observed=info["protected_cells_differing_after_composite"], expected=0)
        g = m["composite"]["geometry"]
        rep.add(st, "defects_floating_blob_flagged", g["floating_components"] >= 1 and g["detached_added_components"] >= 1,
                case=info["case_id"], observed="%d floating, %d detached" % (g["floating_components"], g["detached_added_components"]),
                expected=">= 1 each")
    # a reflected or misaligned candidate must be rejected
    cid = sorted(c["case_id"] for c in idx["cases"] if c["split"] == "dev" and c["variant"] == "balcony")[0]
    case = Case(os.path.join(build, "cases", cid))
    tmp = os.path.join(build, "validation", "tmp_reject")
    from .pipeline import write_run
    bad = dict(STANDARD)
    bad["flip"] = [True, False, True]
    rp = write_run(tmp, case, case.vox("target"), "probe", "reflected", {}, transform=bad)
    try:
        ingest(case.dir, rp, os.path.join(tmp, "out"), write_viewer=False)
        rejected = False
    except IngestError:
        rejected = True
    rep.add(st, "reflected_candidate_rejected", rejected, case=cid, observed="rejected" if rejected else "accepted", expected="rejected")
    rp = write_run(tmp, case, case.vox("target"), "probe", "shifted", {})
    run = _load(rp)
    run["grid"]["case_grid_origin_m"][0] += C.VOXEL_M
    with open(rp, "w") as f:
        json.dump(run, f)
    try:
        ingest(case.dir, rp, os.path.join(tmp, "out"), write_viewer=False)
        rejected = False
    except IngestError:
        rejected = True
    rep.add(st, "misaligned_candidate_rejected", rejected, case=cid, observed="rejected" if rejected else "accepted", expected="rejected")
    rep.add("4 metrics", "identical_solar_sampling_across_results", len(hashes) == 1, observed=sorted(hashes), expected="one settings hash")


def check_splits(rep, cases_dir, idx):
    st = "5 splits"
    sp = idx["splits"]
    sets = {k: set(v) for k, v in sp.items()}
    rep.add(st, "building_splits_disjoint", not (sets["train"] & sets["acceptance"]) and not (sets["train"] & sets["dev"])
            and not (sets["dev"] & sets["acceptance"]), observed={k: sorted(v) for k, v in sets.items()}, expected="disjoint")
    ok = all(c["split"] in sp and c["building"] in sets[c["split"]] for c in idx["cases"])
    rep.add(st, "every_case_inherits_its_building_split", ok, observed=len(idx["cases"]), expected="all cases")
    rep.add(st, "acceptance_set_nonempty", len(sets["acceptance"]) >= 2, observed=sorted(sets["acceptance"]), expected=">= 2 buildings")
    flats = set()
    for c in idx["cases"]:
        if c["variant"] == "flat":
            flats.add(Case(os.path.join(cases_dir, c["case_id"])).m["files"]["flat"]["sha256"])
    rep.add(st, "one_mass_for_all_buildings", len(flats) == 1, observed="%d distinct flat masses" % len(flats),
            expected="1 (buildings differ only in facade and roof)")


def check_resolution(rep, cases_dir):
    st = "5 resolution"
    fs = _load(os.path.join(cases_dir, "feature_sizes.json"))["features"]
    rep.add(st, "fine_resolves_all_features", all(v["fine_cells"] >= 2 for v in fs.values()),
            observed={k: v["fine_cells"] for k, v in fs.items()}, expected=">= 2 fine cells each")
    rep.add(st, "x4_resolves_depths", fs["min_balcony_projection_m"]["coarse_x4_cells"] >= 2 and fs["min_loggia_recess_m"]["coarse_x4_cells"] >= 2,
            observed=(fs["min_balcony_projection_m"]["coarse_x4_cells"], fs["min_loggia_recess_m"]["coarse_x4_cells"]), expected=">= 2")
    rep.add(st, "x8_resolves_zones", fs["min_zone_width_m"]["coarse_x8_cells"] >= 3,
            observed=fs["min_zone_width_m"]["coarse_x8_cells"], expected=">= 3 coarse cells")


def check_honesty(rep, build):
    st = "4 metrics"
    ok, seen = True, 0
    for p in glob.glob(os.path.join(build, "results", "*", "*", "*", "metrics.json")):
        m = _load(p)
        for role in ("raw", "composite"):
            s = m[role]["spatial"]["status"]
            ok &= s["enclosed_area"] == "proxy" and s["outdoor_floor_area"] == "proxy"
            ok &= s["interior_daylight"] == "unavailable" and s["thermal_comfort"] == "unavailable"
            ok &= "solar access only" in m[role]["solar"]["measure"]
            seen += 1
    rep.add(st, "generated_outputs_label_proxies_and_unavailable_metrics", ok and seen > 0, observed="%d grids checked" % seen,
            expected="area = proxy; daylight/thermal = unavailable; solar = solar access only")


def check_viewers(rep, build):
    st = "6 viewer"
    checked = []
    for p in sorted(glob.glob(os.path.join(build, "results", "*", "*", "*", "viewer.html"))):
        d = os.path.dirname(p)
        info = _load(os.path.join(d, "ingest.json"))
        case = Case(os.path.join(build, "cases", info["case_id"]))
        sc = decode_scene(p)
        roles = [x["role"] for x in sc["panels"]]
        files = {"flat": case.vox("flat"), "target": case.vox("target"),
                 "raw": Vox.from_bytes(case.shape, read_u8_gz(os.path.join(d, "raw_case_frame.u8.gz"), size(case.shape))),
                 "composite": Vox.from_bytes(case.shape, read_u8_gz(os.path.join(d, "composite.u8.gz"), size(case.shape)))}
        ok = roles == ["flat", "target", "raw", "composite"]
        for x in sc["panels"]:
            ok &= bits_from_b64gz(x["bits"], case.shape) == files[x["role"]]
        ok &= bits_from_b64gz(sc["edit"], case.shape) == case.vox("edit_mask")
        page = open(p).read()
        ok &= "http://" not in page.replace("http://www.w3.org", "") and "https://" not in page and "<link" not in page
        checked.append(os.path.relpath(p, build))
        rep.add(st, "viewer_data_matches_files_and_is_offline", ok, case=info["case_id"], evidence=os.path.relpath(p, build),
                observed=roles, expected="4 panels whose embedded grids equal the result files; no external assets")
    rec = os.path.join(build, "validation", "browser_check.json")
    if not os.path.exists(rec):
        rep.add(st, "browser_check_recorded", None, observed="validation/browser_check.json missing",
                expected="a recorded interactive browser check of the current viewer files")
    else:
        r = _load(rec)
        import hashlib
        rec_h = r.get("viewer_sha256", {})
        stale = [v for v, h in rec_h.items()
                 if not os.path.exists(os.path.join(build, v)) or hashlib.sha256(open(os.path.join(build, v), "rb").read()).hexdigest() != h]
        uncovered = [v for v in checked if v not in rec_h]
        failed = [v for v, res in r.get("results", {}).items() if not res.get("pass")]
        rep.add(st, "browser_check_recorded", bool(rec_h) and not stale and not uncovered and not failed,
                observed="%d viewers recorded, %d stale, %d not covered, %d failed" % (len(rec_h), len(stale), len(uncovered), len(failed)),
                expected="every current result viewer checked in a browser and passing", evidence="validation/browser_check.json")
    return checked


def check_traces(rep, build, crit):
    st = "7 model traces"
    from . import trace
    dg, dc = trace.run(build, log=lambda *a: None)
    if C.METHOD != "decorgan":
        dg = []
    if C.METHOD != "decollage":
        dc = []
    for r in dg:
        ok = r["project_mask_covers_added"] == r["added_cells"] and r["project_mask_covers_removed"] == r["removed_cells"]
        rep.add(st, "decorgan_project_mask_covers_target_edits", ok, case=r["case"],
                observed="added %d/%d, removed %d/%d (stock: added %d)" % (r["project_mask_covers_added"], r["added_cells"],
                                                                         r["project_mask_covers_removed"], r["removed_cells"], r["stock_mask_covers_added"]),
                expected="all target edits inside the generator mask")
    for r in dc:
        for zn, v in r["parts"].items():
            ok = v["present_after_downsampling"] and v["z_field_fraction"] >= crit["tolerances"]["decollage_z_field_min_fraction"]
            rep.add(st, "decollage_zone_%s_conditioning" % zn, ok, case=r["case"],
                    observed="present %s, z-field %.2f, seg-channel %.2f" % (v["present_after_downsampling"], v["z_field_fraction"], v["seg_channel_fraction_occupancy"]),
                    expected="present, z-field >= %.2f" % crit["tolerances"]["decollage_z_field_min_fraction"])


def check_integration(rep):
    """The repository is the original one plus marked changes and the facade/ folder."""
    st = "7 model traces"
    method = C.METHOD
    bad = []
    for root, _, files in os.walk(os.path.join(REPO, "facade")):
        for fn in files:
            if fn.endswith(".py"):
                p = os.path.join(root, fn)
                try:
                    with open(p) as f:
                        compile(f.read(), p, "exec")
                    ok = True
                except SyntaxError:
                    ok = False
                if not ok:
                    bad.append(os.path.relpath(p, REPO))
    rep.add(st, "facade_code_compiles", not bad, observed=bad or "all compile", evidence="facade/")
    for rel in CHANGED[method]:
        p = os.path.join(REPO, rel)
        src = open(p).read() if os.path.exists(p) else ""
        try:
            compile(src, rel, "exec")
            ok = "# FACADE:" in src
        except SyntaxError:
            ok = False
        rep.add(st, "changed_original_file_compiles_and_marks_changes", ok, evidence=rel,
                observed="%d FACADE markers" % src.count("# FACADE:"), expected="compiles; every change marked # FACADE:")
    rep.add(st, "original_license_kept", os.path.exists(os.path.join(REPO, "LICENSE")) and
            "MIT License" in open(os.path.join(REPO, "LICENSE")).read(), evidence="LICENSE")
    root = UPSTREAM[method]
    try:
        out = subprocess.run(["git", "-C", root, "ls-files"], capture_output=True, text=True, timeout=20)
        tracked = [x for x in out.stdout.splitlines() if x] if out.returncode == 0 else []
    except Exception:
        tracked = []
    if not tracked:
        rep.add(st, "other_original_files_unchanged", None, observed="upstream checkout not found at %s" % root,
                expected="set %s_UPSTREAM to the original git checkout" % method.upper())
        return
    import hashlib
    differ = []
    for rel in tracked:
        if rel in CHANGED[method]:
            continue
        a_, b_ = os.path.join(root, rel), os.path.join(REPO, RENAMED.get(rel, rel))
        if not os.path.exists(b_) or hashlib.sha256(open(a_, "rb").read()).digest() != hashlib.sha256(open(b_, "rb").read()).digest():
            differ.append(rel)
    rep.add(st, "other_original_files_unchanged", not differ, observed=differ or "%d files identical" % (len(tracked) - len(CHANGED[method])),
            expected="byte-identical to the original checkout", evidence=root)
    try:
        out = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True, timeout=20)
        clean = out.returncode == 0 and out.stdout.strip() == ""
        obs = "clean" if clean else (out.stdout.strip()[:300] or out.stderr.strip()[:300])
    except Exception as e:
        clean, obs = None, str(e)
    rep.add(st, "original_checkout_unmodified", clean, observed=obs, expected="clean", evidence=root)


# ---------------------------------------------------------------- model checks

def model_env():
    """Can this interpreter run the model paths?"""
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
        return True, "torch %s" % torch.__version__
    except Exception as e:
        return False, "%s: %s (python %s at %s)" % (type(e).__name__, e, sys.version.split()[0], sys.executable)


def _model_runs(build, method, case_id):
    out = []
    for p in glob.glob(os.path.join(build, "results", method, case_id, "*", "ingest.json")):
        d = os.path.dirname(p)
        out.append((d, _load(p), _load(os.path.join(d, "run.json")), _load(os.path.join(d, "metrics.json"))))
    return out


def _judge_model(rep, st, method, d, info, run, m, expected, crit, train_buildings):
    tol = crit["tolerances"]
    case = info["case_id"]
    ids = {"case": case, "checkpoint": run.get("checkpoint_id"), "run": run.get("run_label"), "dir": d}
    g = m["composite"]["geometry"]
    graw = m["raw"]["geometry"]
    ok = all(c["pass"] for c in info["checks"])
    rep.add(st, "ingest_checks_pass", ok, case=case, ids=ids)
    rep.add(st, "protected_cells_exact", info["protected_cells_differing_after_composite"] == 0, case=case, ids=ids,
            observed=info["protected_cells_differing_after_composite"], expected=tol["protected_cells_after_composite"])
    ex_text = json.dumps(run.get("style_assignment", {}))
    held_out = all(b not in ex_text for b in crit["acceptance_buildings"] + crit["development_buildings"])
    from_train = any(b in ex_text for b in train_buildings)
    rep.add(st, "exemplars_from_training_buildings_only", held_out and from_train, case=case, ids=ids,
            observed=run.get("style_assignment"), expected="exemplar names from training buildings")
    lay = Case(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(d)))), "cases", case))
    b = lay.m["building"]
    for zn in ("A", "B"):
        z = g["zones"][zn]
        want = expected[zn]
        okz = z["detected"] == want
        if want == "balcony":
            okz &= abs(z["projection"]["median_m"] - b["balcony_depth_m"]) <= tol["model_depth_m"] + 1e-9
            obs = "%s proj median %.2f m" % (z["detected"], z["projection"]["median_m"])
            expd = "balcony, %.2f +/- %.2f m" % (b["balcony_depth_m"], tol["model_depth_m"])
        else:
            okz &= abs(z["recess"]["median_m"] - b["loggia_depth_m"]) <= tol["model_depth_m"] + 1e-9
            obs = "%s recess median %.2f m" % (z["detected"], z["recess"]["median_m"])
            expd = "loggia, %.2f +/- %.2f m" % (b["loggia_depth_m"], tol["model_depth_m"])
        rep.add(st, "zone_%s_intervention_and_depth" % zn, okz, case=case, ids=ids, observed=obs, expected=expd)
    rep.add(st, "added_volumes_attached_after_composite",
            g["floating_components"] <= tol["composite_floating_components_max"] and
            g["detached_added_components"] <= tol["composite_detached_added_components_max"], case=case, ids=ids,
            observed="%d floating, %d detached" % (g["floating_components"], g["detached_added_components"]), expected="0, 0")
    rep.add(st, "loggia_keeps_floor", g["removed_below_storey_floor_cells"] == 0, case=case, ids=ids,
            observed=g["removed_below_storey_floor_cells"], expected=0)
    rep.add(st, "raw_spill_reported", True, case=case, ids=ids,
            observed={"raw_spill_cells": info["raw_spill_cells_outside_edit_mask"], "raw_floating": graw["floating_components"],
                      "raw_detached_added": graw["detached_added_components"]}, expected="reported (not gated)")


def check_models(rep, build, crit, idx):
    ok_env, env = model_env()
    train_b = idx["splits"]["train"]
    for method, key in (("decorgan", "decorgan_acceptance"), ("decollage", "decollage_acceptance")):
        if method != C.METHOD:
            continue
        st = "8 %s" % method
        rep.add(st, "model_stack_available_to_this_interpreter", ok_env if ok_env else False, observed=env,
                expected="python with numpy + PyTorch (model host)")
        for item in crit[key]:
            runs = _model_runs(build, method, item["case"])
            if method == "decorgan":
                runs = [r for r in runs if r[2].get("extra", {}).get("expected_intervention") == item["exemplar_intervention"]]
            else:
                runs = [r for r in runs if all(r[2].get("extra", {}).get("expected", {}).get(z) == v for z, v in item["expected"].items())]
            if not runs:
                rep.add(st, "held_out_inference_present", False, case=item["case"],
                        observed="no ingested %s result under results/%s/%s/" % (method, method, item["case"]),
                        expected="ingested held-out inference from a facade-trained checkpoint (expected %s)" % item["expected"])
                continue
            for (d, info, run, m) in runs:
                _judge_model(rep, st, method, d, info, run, m, item["expected"], crit, train_b)
        if method == "decollage":
            for b in crit["acceptance_buildings"]:
                ab = _model_runs(build, method, "%s_mixAB" % b)
                ba = _model_runs(build, method, "%s_mixBA" % b)
                # compare runs made from the same test input (flat, or the coarse mixAB / mixBA shape)
                pairs = [(x, y) for x in ab for y in ba
                         if x[2].get("extra", {}).get("content") == y[2].get("extra", {}).get("content")]
                for x, y in pairs:
                    za = x[3]["composite"]["geometry"]["zones"]
                    zb = y[3]["composite"]["geometry"]["zones"]
                    swapped = za["A"]["detected"] == zb["B"]["detected"] and za["B"]["detected"] == zb["A"]["detected"] \
                        and za["A"]["detected"] != za["B"]["detected"]
                    rep.add(st, "interventions_follow_swapped_assignment", swapped, case=b,
                            ids={"input": x[2].get("extra", {}).get("content")},
                            observed={"AB": (za["A"]["detected"], za["B"]["detected"]), "BA": (zb["A"]["detected"], zb["B"]["detected"])},
                            expected="AB=(balcony,loggia), BA=(loggia,balcony)")
                if not pairs:
                    rep.add(st, "interventions_follow_swapped_assignment", False, case=b,
                            observed="AB and BA results not both present", expected="both")


# ---------------------------------------------------------------- driver

def run(build):
    cases_dir = os.path.join(build, "cases")
    idx = load_index(cases_dir)
    crit_p = os.path.join(build, "validation", "criteria.json")
    if not os.path.exists(crit_p):
        write_criteria(build)
    crit = _load(crit_p)
    tmp = os.path.join(build, "validation", "tmp")
    if not os.path.isdir(tmp):
        os.makedirs(tmp)
    rep = Report()
    dev_acc = crit["development_buildings"] + crit["acceptance_buildings"]
    check_fixture(rep, tmp)
    check_physical(rep, cases_dir, ["%s_mixAB" % b for b in dev_acc])
    check_procedural(rep, cases_dir, idx, dev_acc)
    check_ingestion(rep, build, idx)
    check_metric_fixtures(rep, cases_dir, ["%s_flat" % b for b in dev_acc])
    check_splits(rep, cases_dir, idx)
    check_resolution(rep, cases_dir)
    check_honesty(rep, build)
    check_viewers(rep, build)
    check_traces(rep, build, crit)
    check_integration(rep)
    check_models(rep, build, crit, idx)

    counts = {k: sum(1 for r in rep.rows if r["status"] == k) for k in ("PASS", "FAIL", "NOT RUN")}
    stages = {}
    for r in rep.rows:
        s = stages.setdefault(r["stage"], {"PASS": 0, "FAIL": 0, "NOT RUN": 0})
        s[r["status"]] += 1
    out = {"generated_at": datetime.datetime.now().isoformat(timespec="seconds"), "build": os.path.abspath(build),
           "criteria": "validation/criteria.json", "counts": counts, "stages": stages,
           "overall": "PASS" if counts["FAIL"] == 0 and counts["NOT RUN"] == 0 else "FAIL", "rows": rep.rows}
    vdir = os.path.join(build, "validation")
    with open(os.path.join(vdir, "report.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    lines = ["# CompEx2 validation report: %s" % C.METHOD, "", "Generated %s for `%s`." % (out["generated_at"], out["build"]), "",
             "**Overall: %s** - %d pass, %d fail, %d not run." % (out["overall"], counts["PASS"], counts["FAIL"], counts["NOT RUN"]), "",
             "| Stage | Pass | Fail | Not run |", "|---|---|---|---|"]
    for s in sorted(stages):
        lines.append("| %s | %d | %d | %d |" % (s, stages[s]["PASS"], stages[s]["FAIL"], stages[s]["NOT RUN"]))
    lines += ["", "## Failing or not-run checks", ""]
    bad = [r for r in rep.rows if r["status"] != "PASS"]
    if not bad:
        lines.append("None.")
    for r in bad:
        lines.append("- **%s** `%s` %s: observed `%s`; expected `%s`" % (r["status"], r["check"], r["case"] or "",
                                                                      json.dumps(r["observed"], default=str)[:300],
                                                                      json.dumps(r["expected"], default=str)[:200]))
    lines += ["", "## All checks", "", "| Stage | Check | Case | Status | Observed | Expected |", "|---|---|---|---|---|---|"]
    for r in rep.rows:
        lines.append("| %s | %s | %s | %s | %s | %s |" % (r["stage"], r["check"], r["case"] or "", r["status"],
                                                        json.dumps(r["observed"], default=str)[:120].replace("|", "/"),
                                                        json.dumps(r["expected"], default=str)[:80].replace("|", "/")))
    with open(os.path.join(vdir, "report.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("validation: %s (%d pass, %d fail, %d not run) -> %s" % (out["overall"], counts["PASS"], counts["FAIL"],
                                                                  counts["NOT RUN"], os.path.join(vdir, "report.md")))
    for r in bad:
        print("  %-8s %-14s %-45s %s" % (r["status"], r["stage"], r["check"], r["case"] or ""))
    return 0 if out["overall"] == "PASS" else 1
