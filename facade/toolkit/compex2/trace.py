"""Local (stdlib) traces of how each upstream model's masks and conditioning meet the edit region.

DECOR-GAN: the stock generator mask is the coarse (x4) occupancy dilated by one coarse
cell in a 3x3x3 box, upsampled x4 (modelAE.get_voxel_input_Dmask_mask, mask branch);
the generator multiplies its output by it, so nothing can be created outside it.

DECOLLAGE: the part labels are downsampled x8 by block-count argmax
(get_downsampled_segmentation_voxel), empty coarse cells take the nearest occupied
cell's label (KDTree fill); the style field z = codes @ Smask is dense, while the
segmentation input channel is Smask * occupancy.
"""

import json
import os

from . import config as C
from .caseformat import Case
from .dataset import load_index
from .grid import Vox, maxpool, neighbor, upsample
from .metrics import evaluate
from .viewer import write_scene


def box_dilate(v):
    b = v.bits
    for axis in range(3):
        b = b | neighbor(b, v.shape, axis, 1) | neighbor(b, v.shape, axis, -1)
    return Vox(v.shape, b)


def decorgan_masks(case):
    flat, edit = case.vox("flat"), case.vox("edit_mask")
    stock_c = box_dilate(maxpool(flat, 4))
    project_c = box_dilate(maxpool(flat | edit, 4))
    return upsample(stock_c, 4), upsample(project_c, 4)


def downsample_labels(labels, shape, f, n_labels):
    """Block label counts + argmax (lowest label wins ties), 0 where the block has no label."""
    nx, ny, nz = shape
    cnx, cny, cnz = nx // f, ny // f, nz // f
    out = bytearray(cnx * cny * cnz)
    for cx in range(cnx):
        for cy in range(cny):
            for cz in range(cnz):
                counts = [0] * (n_labels + 1)
                for x in range(cx * f, cx * f + f):
                    for y in range(cy * f, cy * f + f):
                        base = (x * ny + y) * nz + cz * f
                        for v in labels[base:base + f]:
                            counts[v] += 1
                best, lab = 0, 0
                for k in range(1, n_labels + 1):
                    if counts[k] > best:
                        best, lab = counts[k], k
                out[(cx * cny + cy) * cnz + cz] = lab
    return bytes(out)


def nn_fill(labels, occ, shape):
    """Nearest occupied cell's label for empty cells (brute force; ties -> first in C order)."""
    nx, ny, nz = shape
    lab_pts = []
    for i, v in enumerate(labels):
        if v and occ[i]:
            z = i % nz
            t = i // nz
            lab_pts.append((t // ny, t % ny, z, v))
    out = bytearray(labels)
    for i in range(len(labels)):
        if occ[i]:
            continue
        z = i % nz
        t = i // nz
        x, y = t // ny, t % ny
        best, lab = None, 0
        for (px, py, pz, v) in lab_pts:
            d = (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2
            if best is None or d < best:
                best, lab = d, v
        out[i] = lab
    return bytes(out)


def decollage_conditioning(case):
    S = case.shape
    flat = case.vox("flat")
    zones = case.labels("zones")
    occ = flat.to_bytes()
    # part labels on solid cells: 1 zone A, 2 zone B, 3 rest
    seg = bytes((z if z else 3) if o else 0 for z, o in zip(zones, occ))
    f = 8
    cshape = tuple(s // f for s in S)
    raw = downsample_labels(seg, S, f, 3)
    cocc = maxpool(flat, f).to_bytes()
    filled = nn_fill(raw, cocc, cshape)
    out = {"case": case.id, "coarse_factor": f, "coarse_shape": list(cshape), "parts": {}}
    for p, name in ((1, "A"), (2, "B")):
        zc = maxpool(case.zone_vox(name), f).to_bytes()
        zone_cells = sum(1 for v in zc if v)
        reach = sum(1 for a, b in zip(filled, zc) if a == p and b)
        seg_reach = sum(1 for a, b, o in zip(filled, zc, cocc) if a == p and b and o)
        out["parts"][name] = {
            "label": p,
            "present_after_downsampling": p in raw,
            "coarse_cells_labelled_on_solid": sum(1 for v in raw if v == p),
            "zone_edit_coarse_cells": zone_cells,
            "z_field_reaches_zone_cells": reach,
            "seg_channel_reaches_zone_cells_occupancy": seg_reach,
            "z_field_fraction": round(reach / float(zone_cells), 4) if zone_cells else None,
            "seg_channel_fraction_occupancy": round(seg_reach / float(zone_cells), 4) if zone_cells else None,
        }
    return out


def run(build, log=print):
    cases_dir = os.path.join(build, "cases")
    idx = load_index(cases_dir)
    tdir = os.path.join(build, "traces")
    if not os.path.isdir(tdir):
        os.makedirs(tdir)
    dg = []
    for c in idx["cases"]:
        if c["split"] not in ("dev", "acceptance") or c["variant"] not in ("balcony", "loggia", "mixAB"):
            continue
        case = Case(os.path.join(cases_dir, c["case_id"]))
        stock, project = decorgan_masks(case)
        flat, tgt = case.vox("flat"), case.vox("target")
        added, removed = tgt - flat, flat - tgt
        row = {"case": case.id, "added_cells": added.count(), "removed_cells": removed.count(),
               "stock_mask_covers_added": (added & stock).count(),
               "stock_mask_covers_removed": (removed & stock).count(),
               "project_mask_covers_added": (added & project).count(),
               "project_mask_covers_removed": (removed & project).count(),
               "stock_mask_reach_beyond_facade_m": round((C.m2c(0.4) + (4 - case.L["fy"] % 4) % 4) * C.VOXEL_M, 2)}
        dg.append(row)
        if c["variant"] == "mixAB" and c["split"] == "acceptance":
            metrics = {"flat": evaluate(case, flat, "flat"), "target": evaluate(case, tgt, "target")}
            write_scene(os.path.join(tdir, "decorgan_mask_%s.html" % case.id), case,
                        {"flat": flat, "target": tgt, "raw": stock, "composite": project},
                        {"method": "DECOR-GAN generator mask trace",
                         "style_assignment_text": "n/a (mask only)"}, metrics,
                        titles={"raw": "Stock generator mask (where output may be nonzero)",
                                "composite": "Project generator mask (stock + coarse edit region)"})
        log("decorgan mask trace %s: stock covers %d/%d added, %d/%d removed"
            % (case.id, row["stock_mask_covers_added"], row["added_cells"], row["stock_mask_covers_removed"], row["removed_cells"]))
    dc = []
    for c in idx["cases"]:
        if c["split"] in ("dev", "acceptance") and c["variant"] == "mixAB":
            r = decollage_conditioning(Case(os.path.join(cases_dir, c["case_id"])))
            dc.append(r)
            log("decollage conditioning %s: %s" % (r["case"], {k: (v["z_field_fraction"], v["seg_channel_fraction_occupancy"], v["present_after_downsampling"]) for k, v in r["parts"].items()}))
    with open(os.path.join(tdir, "decorgan_mask_trace.json"), "w") as f:
        json.dump({"note": __doc__, "rows": dg}, f, indent=1)
    with open(os.path.join(tdir, "decollage_conditioning_trace.json"), "w") as f:
        json.dump({"note": __doc__, "rows": dc,
                   "tie_break": "brute-force nearest neighbour, first label in C order on ties; sklearn KDTree may break exact ties differently"}, f, indent=1)
    return dg, dc
