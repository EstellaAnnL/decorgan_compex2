"""Deterministic procedural generator: rectangular mass, balconies, loggias and a roof feature.

Grid frame (fine level, 0.1 m cells): x along the facade, y outward through
the facade (exterior air at large y), z up. The frame is right handed
(x = y cross z). The building's local metric frame has its origin at the
facade's x-min edge, on the facade plane, at ground level, so the facade plane
is y = 0 m and the building occupies y in [-depth, 0].
"""

from . import config as C
from .grid import Vox, labels_from_vox, maxpool

VARIANTS = {
    "flat": {"A": "none", "B": "none"},
    "balcony": {"A": "balcony", "B": "balcony"},
    "loggia": {"A": "loggia", "B": "loggia"},
    "mixAB": {"A": "balcony", "B": "loggia"},
    "mixBA": {"A": "loggia", "B": "balcony"},
}


def layout(b):
    """Cell-level layout of a building parameter dict."""
    nx, ny, nz = C.GRID_SHAPE
    W, D = C.m2c(b["width_m"]), C.m2c(b["depth_m"])
    hf, n = C.m2c(b["floor_height_m"]), int(b["storeys"])
    H, t = n * hf, C.m2c(C.SLAB_T_M)
    gx0 = (nx - W) // 2
    fy = ny - C.m2c(C.FRONT_AIR_M)               # first exterior cell in y
    gy0 = fy - D
    if gx0 < 4 or gy0 < 4 or H + C.m2c(C.ROOF_EDIT_M) > nz - C.MODEL_HEADROOM_CELLS:
        raise ValueError("building %s does not fit the %s grid" % (b["id"], C.GRID_SHAPE))
    edge, gap, inset = C.m2c(C.ZONE_EDGE_M), C.m2c(C.ZONE_GAP_M), C.m2c(C.INSET_M)
    half = W // 2
    zones = {
        "A": (gx0 + edge, gx0 + half - gap // 2),
        "B": (gx0 + half + (gap - gap // 2), gx0 + W - edge),
    }
    inter = {k: (a + inset, z - inset) for k, (a, z) in zones.items()}
    floors = [s * hf for s in range(n)]
    edit_y = (fy - C.m2c(C.R_MAX_M + C.EDIT_MARGIN_M), fy + C.m2c(C.P_MAX_M + C.EDIT_MARGIN_M))
    edit_z = (floors[1] - t - C.m2c(C.EDIT_MARGIN_M), H - t)
    # roof zone: the band above the roof, over the whole footprint and out over the facade (canopy)
    roof_box = (gx0, gx0 + W, gy0, fy + C.m2c(C.P_MAX_M + C.EDIT_MARGIN_M), H, H + C.m2c(C.ROOF_EDIT_M))
    return {
        "W": W, "D": D, "hf": hf, "n": n, "H": H, "t": t,
        "gx0": gx0, "gy0": gy0, "fy": fy,
        "zones": zones, "inter": inter, "floors": floors,
        "edit_y": edit_y, "edit_z": edit_z, "roof_box": roof_box,
        "origin_m": [-gx0 * C.VOXEL_M, -fy * C.VOXEL_M, 0.0],
    }


def to_local_m(L, axis, c):
    """Cell boundary index -> local metres."""
    return round(L["origin_m"][axis] + c * C.VOXEL_M, 6)


def box_m(L, x0, x1, y0, y1, z0, z1):
    return [to_local_m(L, 0, x0), to_local_m(L, 0, x1), to_local_m(L, 1, y0),
            to_local_m(L, 1, y1), to_local_m(L, 2, z0), to_local_m(L, 2, z1)]


def build_case(b, variant):
    """Return (grids, record) for one building and one variant."""
    S = C.GRID_SHAPE
    L = layout(b)
    assign = VARIANTS[variant]
    P, R = C.m2c(b["balcony_depth_m"]), C.m2c(b["loggia_depth_m"])
    fy, t = L["fy"], L["t"]

    mass = Vox.box(S, L["gx0"], L["gx0"] + L["W"], L["gy0"], fy, 0, L["H"])
    removed = Vox(S)
    slabs = Vox(S)
    edit = Vox(S)
    zone_vox = {}
    sem = {"enclosure": {"mass_box_m": box_m(L, L["gx0"], L["gx0"] + L["W"], L["gy0"], fy, 0, L["H"]),
                         "subtract_boxes_m": []},
           "slabs": [], "outdoor_floors": [], "glazing": [],
           "storey_floor_levels_m": [to_local_m(L, 2, z) for z in L["floors"]]}

    for zname in ("A", "B"):
        zx0, zx1 = L["zones"][zname]
        ix0, ix1 = L["inter"][zname]
        zbox = Vox.box(S, zx0, zx1, L["edit_y"][0], L["edit_y"][1], L["edit_z"][0], L["edit_z"][1])
        zone_vox[zname] = zbox
        edit = edit | zbox
        kind = assign[zname]
        for s in range(L["n"]):
            zs = L["floors"][s]
            moved = False
            if s >= 1 and kind == "balcony":
                slab = Vox.box(S, ix0, ix1, fy, fy + P, zs - t, zs)
                slabs = slabs | slab
                sem["slabs"].append({"zone": zname, "storey": s, "kind": "balcony",
                                     "box_m": box_m(L, ix0, ix1, fy, fy + P, zs - t, zs)})
                sem["outdoor_floors"].append({"zone": zname, "storey": s, "kind": "balcony",
                                              "rect_m": box_m(L, ix0, ix1, fy, fy + P, zs, zs)[:4],
                                              "z_m": to_local_m(L, 2, zs),
                                              "area_m2": round((ix1 - ix0) * P * C.VOXEL_M ** 2, 6)})
            elif s >= 1 and kind == "loggia":
                top = zs + L["hf"] - t
                cut = Vox.box(S, ix0, ix1, fy - R, fy, zs, top)
                removed = removed | cut
                moved = True
                sem["enclosure"]["subtract_boxes_m"].append(box_m(L, ix0, ix1, fy - R, fy, zs, top))
                sem["outdoor_floors"].append({"zone": zname, "storey": s, "kind": "loggia",
                                              "rect_m": box_m(L, ix0, ix1, fy - R, fy, zs, zs)[:4],
                                              "z_m": to_local_m(L, 2, zs),
                                              "area_m2": round((ix1 - ix0) * R * C.VOXEL_M ** 2, 6)})
            plane = fy - R if moved else fy
            sem["glazing"].append({"zone": zname, "storey": s, "moved_to_recess": moved,
                                   "plane_y_m": to_local_m(L, 1, plane),
                                   "x_m": [to_local_m(L, 0, ix0), to_local_m(L, 0, ix1)],
                                   "z_m": [to_local_m(L, 2, zs + C.m2c(C.SILL_M)),
                                           to_local_m(L, 2, zs + C.m2c(C.HEAD_M))],
                                   "outward_normal": [0, 1, 0]})

    # roof: an editable zone of its own; the feature belongs to the building's style (none on the flat input)
    zone_vox["roof"] = Vox.box(S, *L["roof_box"])
    edit = edit | zone_vox["roof"]
    roof_kind = b.get("roof", "none") if variant != "flat" else "none"
    roof = Vox(S)
    x0, x1, H = L["gx0"], L["gx0"] + L["W"], L["H"]
    if roof_kind == "parapet":
        ph, pt = C.m2c(C.PARAPET_H_M), C.m2c(C.PARAPET_T_M)
        outer = Vox.box(S, x0, x1, L["gy0"], fy, H, H + ph)
        inner = Vox.box(S, x0 + pt, x1 - pt, L["gy0"] + pt, fy - pt, H, H + ph)
        roof = outer - inner
    elif roof_kind == "canopy":
        ct = C.m2c(C.CANOPY_T_M)
        roof = Vox.box(S, x0, x1, fy - C.m2c(C.CANOPY_BACK_M), fy + P, H, H + ct)
    sem["roof"] = {"kind": roof_kind, "cells": roof.count(),
                   "parapet_height_m": C.PARAPET_H_M if roof_kind == "parapet" else 0.0,
                   "canopy_projection_m": b["balcony_depth_m"] if roof_kind == "canopy" else 0.0}

    conditioned = mass - removed
    target = conditioned | slabs | roof
    semantic = labels_from_vox([(C.SEM_CONDITIONED, conditioned), (C.SEM_BALCONY_SLAB, slabs), (C.SEM_ROOF, roof)], S)
    zones = labels_from_vox([(C.ZONE_IDS[k], v) for k, v in zone_vox.items()], S)

    grids = {
        "flat": mass,
        "target": target,
        "edit_mask": edit,
        "zones": zones,
        "semantic": semantic,
    }
    for f in C.COARSE_FACTORS:
        grids["flat_coarse_x%d" % f] = maxpool(mass, f)
        grids["target_coarse_x%d" % f] = maxpool(target, f)

    record = {
        "layout_cells": {k: L[k] for k in ("W", "D", "hf", "n", "H", "t", "gx0", "gy0", "fy",
                                            "zones", "inter", "floors", "edit_y", "edit_z", "roof_box")},
        "grid_origin_m": L["origin_m"],
        "assignment": assign,
        "semantics": sem,
    }
    return grids, record


def feature_sizes(buildings):
    """Minimum meaningful feature sizes in cells at each level."""
    def mins(key):
        return min(b[key] for b in buildings)
    feats = {
        "slab_thickness_m": C.SLAB_T_M,
        "min_balcony_projection_m": mins("balcony_depth_m"),
        "min_loggia_recess_m": mins("loggia_depth_m"),
        "zone_gap_pier_m": C.ZONE_GAP_M,
        "min_zone_width_m": min(b["width_m"] / 2.0 - C.ZONE_EDGE_M - C.ZONE_GAP_M / 2.0 for b in buildings),
        "min_intervention_width_m": min(b["width_m"] / 2.0 - C.ZONE_EDGE_M - C.ZONE_GAP_M / 2.0
                                        - 2 * C.INSET_M for b in buildings),
        "headroom_m": C.HEADROOM_M,
    }
    levels = {"fine": C.VOXEL_M}
    for f in C.COARSE_FACTORS:
        levels["coarse_x%d" % f] = C.VOXEL_M * f
    table = {}
    for name, m in feats.items():
        table[name] = {"metres": round(m, 4)}
        for lv, vs in levels.items():
            table[name][lv + "_cells"] = round(m / vs, 3)
    return {"levels_voxel_m": levels, "features": table,
            "decision": ("Fine grid 0.1 m resolves every feature with >= 2 cells (slab = 2 cells). "
                         "Coarse x4 (0.4 m, DECOR-GAN 32->128) resolves projections/recesses with >= 3 cells "
                         "but not slab thickness (0.5 cell): the slab is a detail the model must synthesise. "
                         "Coarse x8 (0.8 m, the DECOLLAGE 16->256 input cell) resolves zones with >= 4 cells and depths with "
                         ">= 1.5 cells; the 0.8 m pier between zones is a single coarse cell. The whole building "
                         "fits a 128^3 crop at 0.1 m, so no smaller facade crop is needed.")}
