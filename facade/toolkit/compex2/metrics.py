"""Shared geometry, spatial and solar measurements for any grid aligned to a case."""

import statistics

from . import config as C
from .grid import Vox, components, coord_range_mask, touches
from .solar import point_visibility, settings_hash, sun_samples

MIN_INTERVENTION_M3 = 0.1      # below this a zone is treated as unchanged


def _columns(vox, fy, outward):
    """Per (x,z) column depth relative to the facade plane, in cells."""
    shape = vox.shape
    _, ny, nz = shape
    best = {}
    for i in vox.positions():
        z = i % nz
        t = i // nz
        y = t % ny
        x = t // ny
        if outward and y >= fy:
            d = y - fy + 1
        elif not outward and y < fy:
            d = fy - y
        else:
            continue
        k = (x, z)
        if d > best.get(k, 0):
            best[k] = d
    return list(best.values())


def _depth_stats(depths):
    if not depths:
        return {"columns": 0, "median_m": 0.0, "max_m": 0.0}
    return {"columns": len(depths),
            "median_m": round(statistics.median(depths) * C.VOXEL_M, 4),
            "max_m": round(max(depths) * C.VOXEL_M, 4)}


def classify(added_m3, removed_m3):
    a, r = added_m3 >= MIN_INTERVENTION_M3, removed_m3 >= MIN_INTERVENTION_M3
    if a and not r:
        return "balcony"
    if r and not a:
        return "loggia"
    if not a and not r:
        return "none"
    return "balcony" if added_m3 > 4 * removed_m3 else ("loggia" if removed_m3 > 4 * added_m3 else "mixed")


def geometry(case, cand):
    src = case.vox("flat")
    E = case.vox("edit_mask")
    L = case.L
    fy = L["fy"]
    v3 = C.VOXEL_M ** 3
    added, removed = cand - src, src - cand
    retained = src & cand
    out = {
        "added_cells": added.count(), "removed_cells": removed.count(),
        "added_volume_m3": round(added.count() * v3, 4),
        "removed_volume_m3": round(removed.count() * v3, 4),
        "changed_volume_m3": round((added.count() + removed.count()) * v3, 4),
        "changed_cells_outside_edit_mask": ((cand ^ src) - E).count(),
        "projection": _depth_stats(_columns(added, fy, True)),
        "recess": _depth_stats(_columns(removed, fy, False)),
        "zones": {},
    }
    for zn in ("A", "B"):
        zv = case.zone_vox(zn)
        a, r = added & zv, removed & zv
        am, rm = a.count() * v3, r.count() * v3
        out["zones"][zn] = {
            "added_volume_m3": round(am, 4), "removed_volume_m3": round(rm, 4),
            "projection": _depth_stats(_columns(a, fy, True)),
            "recess": _depth_stats(_columns(r, fy, False)),
            "detected": classify(am, rm),
        }
    comps = components(cand)
    out["candidate_components"] = len(comps)
    out["floating_components"] = len(comps) - 1 if comps else 0
    out["floating_volume_m3"] = round(sum(c.count() for c in comps[1:]) * v3, 4)
    added_comps = components(added) if added.bits else []
    detached = [c for c in added_comps if not touches(c, retained)]
    out["added_components"] = len(added_comps)
    out["detached_added_components"] = len(detached)
    out["detached_added_volume_m3"] = round(sum(c.count() for c in detached) * v3, 4)
    return out


def removed_below_floor(case, cand):
    """Cells removed below their storey floor (a loggia must keep its floor)."""
    src = case.vox("flat")
    removed = src - cand
    L = case.L
    bad = 0
    for zn in ("A", "B"):
        r = removed & case.zone_vox(zn)
        if not r.bits:
            continue
        for s in range(1, L["n"]):
            z0 = L["floors"][s]
            band = r.slab(2, z0 - L["t"], z0)       # the slab under storey s
            bad += band.count()
    return bad


def spatial(case, cand, role):
    L = case.L
    a2 = C.VOXEL_M ** 2
    head = C.m2c(C.HEADROOM_M)
    shape = cand.shape
    sem = case.m["semantics"]
    storeys = []
    for s in range(L["n"]):
        zs = L["floors"][s]
        zmid = zs + C.m2c(C.GLAZING_POINT_Z_M)
        enclosed = (cand.slab(2, zmid, zmid + 1)).count() * a2
        row = {"storey": s, "floor_level_m": round(zs * C.VOXEL_M, 3),
               "enclosed_area_m2_proxy": round(enclosed, 3)}
        if s >= 1:
            below = Vox(shape, cand.bits & coord_range_mask(shape, 2, zs - 1, zs))
            # move "below" up one cell so it lines up with the floor-level cells
            sup = Vox(shape, (below.bits << 1) & coord_range_mask(shape, 2, zs, zs + 1))
            clear = ~cand
            ok = sup.bits
            for k in range(head):
                layer = clear.bits & coord_range_mask(shape, 2, zs + k, zs + k + 1)
                ok &= layer >> k
            row["outdoor_floor_area_m2_proxy"] = round(Vox(shape, ok).count() * a2, 3)
        else:
            row["outdoor_floor_area_m2_proxy"] = 0.0
        storeys.append(row)
    out = {"storeys": storeys,
           "method": {
               "enclosed_area_m2_proxy": "geometric proxy: occupied cells in the horizontal slice %.1f m above each storey floor x cell area" % C.GLAZING_POINT_Z_M,
               "outdoor_floor_area_m2_proxy": "geometric proxy: cells at a storey floor level with solid directly below and >= %.1f m clear air above" % C.HEADROOM_M,
               "assumption": "the voxel mass is solid conditioned volume; storey floor levels come from the case manifest",
           },
           "status": {"enclosed_area": "proxy", "outdoor_floor_area": "proxy",
                      "interior_daylight": "unavailable", "thermal_comfort": "unavailable"}}
    if role in ("flat", "target"):
        W, D = L["W"] * C.VOXEL_M, L["D"] * C.VOXEL_M
        for row in storeys:
            s = row["storey"]
            if role == "flat":
                enc, outd = W * D, 0.0
            else:
                outd = sum(o["area_m2"] for o in sem["outdoor_floors"] if o["storey"] == s)
                enc = W * D - sum(o["area_m2"] for o in sem["outdoor_floors"]
                                  if o["storey"] == s and o["kind"] == "loggia")
            row["enclosed_area_m2_semantic"] = round(enc, 3)
            row["outdoor_floor_area_m2_semantic"] = round(outd, 3)
        out["status"]["enclosed_area"] = "measured (semantic record) + proxy"
        out["status"]["outdoor_floor_area"] = "measured (semantic record) + proxy"
    return out


def solar_points(case):
    """Fixed sample points shared by every grid evaluated against this case."""
    L, sem = case.L, case.m["semantics"]
    o = case.m["grid_origin_m"]
    pts = []
    for zn in ("A", "B"):
        ix0, ix1 = L["inter"][zn]
        xm = o[0] + (ix0 + ix1) / 2.0 * C.VOXEL_M
        for s in range(L["n"]):
            zm = L["floors"][s] * C.VOXEL_M + C.GLAZING_POINT_Z_M
            pts.append({"id": "glz_%s%d" % (zn, s), "kind": "glazing_fixed", "zone": zn, "storey": s,
                        "p_m": [round(xm, 4), C.SAMPLE_OFFSET_M, round(zm, 4)], "normal": [0, 1, 0]})
    for f in sem["outdoor_floors"]:
        x0, x1, y0, y1 = f["rect_m"]
        pts.append({"id": "out_%s%d" % (f["zone"], f["storey"]), "kind": "outdoor_fixed",
                    "zone": f["zone"], "storey": f["storey"], "design": f["kind"],
                    "p_m": [round((x0 + x1) / 2, 4), round((y0 + y1) / 2, 4),
                            round(f["z_m"] + C.OUTDOOR_POINT_Z_M, 4)], "normal": None})
    return pts


def candidate_glazing_point(case, cand, p_m):
    """Move a fixed glazing point inward (-y) to the first enclosure surface of this grid."""
    o, vs = case.m["grid_origin_m"], C.VOXEL_M
    x, y, z = case.m_to_cell(*p_m)
    if cand.get(x, y, z):
        return None
    while y - 1 >= 0 and not cand.get(x, y - 1, z):
        y -= 1
    return [p_m[0], round(o[1] + y * vs + C.SAMPLE_OFFSET_M, 4), p_m[2]]


def solar(case, cand, settings=None):
    settings = settings or C.SOLAR
    samples = sun_samples(settings, case.m["north"]["facade_azimuth_deg"])
    o = case.m["grid_origin_m"]
    rows = []
    for p in solar_points(case):
        v = point_visibility(cand, o, C.VOXEL_M, p["p_m"], samples, p["normal"])
        row = dict(p)
        row["visibility"] = v
        row["status"] = "measured" if v is not None else "unavailable: point inside solid"
        rows.append(row)
        if p["kind"] == "glazing_fixed":
            q = candidate_glazing_point(case, cand, p["p_m"])
            r = {"id": p["id"].replace("glz", "glzc"), "kind": "glazing_candidate", "zone": p["zone"],
                 "storey": p["storey"], "p_m": q, "normal": [0, 1, 0],
                 "method": "fixed point moved along -y to the first solid face of this grid (geometric proxy for moved glazing)"}
            r["visibility"] = point_visibility(cand, o, C.VOXEL_M, q, samples, [0, 1, 0]) if q else None
            r["status"] = "measured" if r["visibility"] is not None else "unavailable"
            rows.append(r)
    return {"settings": settings, "settings_hash": settings_hash(settings),
            "n_samples": len(samples),
            "daylight_samples": sum(1 for s in samples if s["dir_grid"][2] > 0),
            "facade_azimuth_deg": case.m["north"]["facade_azimuth_deg"],
            "measure": "direct-sun visibility fraction of sampled daylight hours (solar access only; not daylight or thermal comfort)",
            "points": rows}


def summarize_solar(sol):
    def mean(kind, zone=None):
        vals = [p["visibility"]["fraction"] for p in sol["points"]
                if p["kind"] == kind and p["visibility"] is not None and (zone is None or p["zone"] == zone)]
        return round(sum(vals) / len(vals), 4) if vals else None
    return {"glazing_fixed_mean": mean("glazing_fixed"),
            "glazing_candidate_mean": mean("glazing_candidate"),
            "outdoor_fixed_mean": mean("outdoor_fixed"),
            "by_zone": {z: {"glazing_fixed_mean": mean("glazing_fixed", z),
                            "glazing_candidate_mean": mean("glazing_candidate", z),
                            "outdoor_fixed_mean": mean("outdoor_fixed", z)} for z in ("A", "B")}}


def evaluate(case, cand, role, settings=None):
    g = geometry(case, cand)
    g["removed_below_storey_floor_cells"] = removed_below_floor(case, cand)
    sp = spatial(case, cand, role)
    so = solar(case, cand, settings)
    return {"case_id": case.id, "role": role, "voxel_m": C.VOXEL_M,
            "grid_shape": list(cand.shape), "geometry": g, "spatial": sp,
            "solar": so, "solar_summary": summarize_solar(so),
            "material_proxy": {"added_solid_volume_m3": g["added_volume_m3"],
                               "net_solid_volume_change_m3": round(g["added_volume_m3"] - g["removed_volume_m3"], 4),
                               "status": "proxy: solid voxel volume, no material assignment"}}
