"""Façade cases <-> the original repository's data layout (needs numpy; DECOLLAGE also h5py).

export:   facade/cases/<case>/  ->  data/facade/<shape>/model_depth_fusion.binvox (+ files below)
                                    splits/*.txt
          DECOR-GAN  shapes are named like the cases (B000_balcony); flat content shapes also get
                     edit_region.binvox (read by the FACADE change in modelAE.py).
          DECOLLAGE  shapes are named facade_<case> (the original reads the category from the name
                     prefix) and get segmentation_voxel.hdf5 (256^3, 1 = zone A, 2 = zone B, 3 = rest,
                     on solid cells only). Test shapes go to data/facade_test/, where --test looks.

evaluate: the original outputs  ->  facade/returned/<method>/<case>/<label>/run.json  ->  ingest
          (composite, metrics, 3D viewer) in facade/results/<method>/<case>/<label>/.

Frame. Every case grid (128^3, 0.1 m, x along the façade, y outward, z up) is turned into the
original "y is up" frame with the STANDARD transform (model axes x, up, -outward; a rotation, no
mirror), moved up by SHIFT cells, and written at 512^3 (each 0.1 m cell = 4x4x4). The original
DECOR-GAN loader (32->128) turns that into the 128 grid centred in a 256 array; the original
DECOLLAGE loader (16->256) turns it into 256^3 (each 0.1 m cell = 2x2x2, 0.05 m).
The SHIFT keeps coarse index 0 empty: the original get_voxel_bbox() treats index 0 as "unset"
and would crop away the ground-floor row of a building standing on the grid floor. 8 cells
keep both coarse grids aligned with the cases' stored coarse grids.
"""

import gzip
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import binvox_np as B  # noqa: E402
from compex2.transform import STANDARD, crop_spec, full_spec  # noqa: E402

SHIFT = (0, 8, 0)           # model-frame cells (x, up, -outward)
EXPORT_DIM = 512
PER_CELL = 4                # 512 / 128
EXPORT_FORMAT = "compex2-export/1"

# ---------------------------------------------------------------- case access


def load_case(case_dir):
    with open(os.path.join(case_dir, "case.json")) as f:
        return json.load(f)


def load_grid(case_dir, m, name):
    spec = m["files"][name]
    with gzip.open(os.path.join(case_dir, spec["file"]), "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError("%s/%s checksum mismatch" % (m["case_id"], name))
    return np.frombuffer(raw, np.uint8).reshape(spec["shape"]).copy()


def to_model(arr, spec):
    """Case-frame array -> model-frame array (zeros outside the case)."""
    spec = full_spec(spec, arr.shape)
    idx, valid = [None, None, None], np.ones(spec["model_shape"], bool)
    for k in range(3):
        a = spec["permute"][k]
        n = spec["model_shape"][k]
        mm = np.arange(n)
        t = (n - 1 - mm) if spec["flip"][k] else mm
        c = t + spec["offset"][a]
        v = (c >= 0) & (c < arr.shape[a])
        shp = [1, 1, 1]
        shp[k] = -1
        idx[a] = np.clip(c, 0, arr.shape[a] - 1).reshape(shp)
        valid &= v.reshape(shp)
    return np.where(valid, arr[idx[0], idx[1], idx[2]], 0).astype(arr.dtype)


def standard_window(case_shape, lo_model, size_model):
    """Transform spec for the window [lo, lo+size) of the (unshifted) STANDARD model frame."""
    return crop_spec(full_spec(STANDARD, case_shape), case_shape, [int(v) for v in lo_model], [int(v) for v in size_model])


def maxpool(a, f):
    nx, ny, nz = a.shape
    return a.reshape(nx // f, f, ny // f, f, nz // f, f).max(axis=(1, 3, 5))


def shifted_model(case_dir, m, name):
    """Case grid -> model frame, moved up by SHIFT (raises if anything would leave the grid)."""
    a = to_model(load_grid(case_dir, m, name), STANDARD)
    out = np.zeros_like(a)
    sx, sy, sz = SHIFT
    n = a.shape
    if a[n[0] - sx:, :, :].any() or a[:, n[1] - sy:, :].any() or a[:, :, n[2] - sz:].any():
        raise ValueError("%s/%s: occupied cells within %s of the grid edge; cannot shift" % (m["case_id"], name, SHIFT))
    out[sx:, sy:, sz:] = a[:n[0] - sx, :n[1] - sy, :n[2] - sz]
    return out


def write_run(out_dir, m, occ_window, spec, method, label, style_assignment, checkpoint_id, extra=None):
    """compex2-run/1 metadata + binary occupancy for ingestion."""
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    occ_window = np.ascontiguousarray(occ_window.astype(np.uint8))
    with gzip.open(os.path.join(out_dir, "occupancy.u8.gz"), "wb") as f:
        f.write(occ_window.tobytes(order="C"))
    run = {"format": "compex2-run/1", "method": method, "run_label": label, "case_id": m["case_id"],
           "checkpoint_id": checkpoint_id, "style_assignment": style_assignment,
           "grid": {"file": "occupancy.u8.gz", "shape": list(occ_window.shape), "dtype": "uint8",
                    "encoding": "binary", "threshold": 0.4, "transform": spec,
                    "voxel_size_m": m["levels"]["fine"]["voxel_size_m"],
                    "case_grid_origin_m": m["grid_origin_m"],
                    "source_sha256": m["files"]["flat"]["sha256"]},
           "extra": extra or {}}
    p = os.path.join(out_dir, "run.json")
    with open(p, "w") as f:
        json.dump(run, f, indent=1)
    return p


# ---------------------------------------------------------------- export

def _index(facade_dir):
    with open(os.path.join(facade_dir, "cases", "index.json")) as f:
        return json.load(f)


def _write_split(repo, name, items):
    with open(os.path.join(repo, "splits", name + ".txt"), "w") as f:
        f.write("\n".join(items) + "\n")
    return "splits/%s.txt (%d)" % (name, len(items))


def _write_shape(folder, geo, seg=None, region=None):
    os.makedirs(folder, exist_ok=True)
    B.write_fixed(os.path.join(folder, "model_depth_fusion.binvox"), B.upsample(geo, PER_CELL))
    if region is not None:
        B.write_fixed(os.path.join(folder, "edit_region.binvox"), B.upsample(region, PER_CELL))
    if seg is not None:
        import h5py
        with h5py.File(os.path.join(folder, "segmentation_voxel.hdf5"), "w") as f:
            f.create_dataset("segmentation", data=B.upsample(seg, 2).astype(np.uint8), compression="gzip")


def _segmentation(case_dir, m, geo):
    """Part labels on solid cells (shifted model frame): 1 zone A, 2 zone B, 3 everything else."""
    zones = shifted_model(case_dir, m, "zones")
    seg = np.zeros_like(geo)
    solid = geo > 0
    seg[solid] = 3
    seg[solid & (zones == 1)] = 1
    seg[solid & (zones == 2)] = 2
    return seg


def export(method, repo, facade_dir, log=print):
    cases = os.path.join(facade_dir, "cases")
    idx = _index(facade_dir)
    train, dev, acc = idx["splits"]["train"], idx["splits"]["dev"], idx["splits"]["acceptance"]
    shapes, splits = {}, []

    def shape(name, case_id, root, kind):
        d = os.path.join(cases, case_id)
        m = load_case(d)
        geo = shifted_model(d, m, "target")
        rec = {"case_id": case_id, "grid": "target", "folder": os.path.relpath(os.path.join(root, name), repo),
               "source_sha256": m["files"]["target"]["sha256"], "role": kind}
        seg = region = None
        if method == "decollage":
            seg = _segmentation(d, m, geo)
            rec["segmentation"] = {"1": "zone A", "2": "zone B", "3": "rest (protected)"}
        elif kind.startswith("content"):
            region = shifted_model(d, m, "edit_mask")
            rec["edit_region"] = "edit_region.binvox (the case's edit_mask)"
        _write_shape(os.path.join(root, name), geo, seg, region)
        shapes[name] = rec
        log("  %-28s <- %s" % (rec["folder"], case_id))

    data = os.path.join(repo, "data", "facade")
    for d in (data, data + "_test"):
        if os.path.isdir(d):
            shutil.rmtree(d)
    os.makedirs(data)

    if method == "decorgan":
        styles = ["%s_%s" % (b, v) for b in train for v in ("balcony", "loggia")]
        for n in styles:
            shape(n, n, data, "style")
        for b in train + dev + acc:
            shape("%s_flat" % b, "%s_flat" % b, data, "content " + ("train" if b in train else "dev" if b in dev else "test"))
        splits.append(_write_split(repo, "style_facade_%d" % len(styles), styles))
        splits.append(_write_split(repo, "content_facade_train", ["%s_flat" % b for b in train]))
        splits.append(_write_split(repo, "content_facade_dev", ["%s_flat" % b for b in dev]))
        splits.append(_write_split(repo, "content_facade_test", ["%s_flat" % b for b in acc]))
        splits.append(_write_split(repo, "style_facade_check", styles[:4]))
        splits.append(_write_split(repo, "content_facade_check", ["%s_flat" % b for b in train[:2]]))
        # --ui lists 8 content names at a time, so it needs more than 8: held-out buildings first, then dev, train
        splits.append(_write_split(repo, "content_facade_ui", ["%s_flat" % b for b in acc + dev + train]))
    else:
        styles = ["facade_%s_%s" % (b, v) for b in train for v in ("flat", "balcony", "loggia")]
        for n in styles:
            shape(n, n[len("facade_"):], data, "style")
        test_root = data + "_test"
        os.makedirs(test_root)
        for b in acc:
            for v in ("flat", "mixAB", "mixBA"):
                shape("facade_%s_%s" % (b, v), "%s_%s" % (b, v), test_root, "test content")
        splits.append(_write_split(repo, "style_seg_facade_%d" % len(styles), styles))
        splits.append(_write_split(repo, "style_seg_facade_check", styles[:3]))

    meta = {"format": EXPORT_FORMAT, "method": method, "transform": STANDARD, "shift_model_cells": list(SHIFT),
            "binvox_dim": EXPORT_DIM, "binvox_cells_per_case_cell": PER_CELL,
            "case_voxel_m": 0.1, "dataset_index_sha256": hashlib.sha256(
                open(os.path.join(cases, "index.json"), "rb").read()).hexdigest(),
            "splits": {"train": train, "dev": dev, "acceptance": acc}, "shapes": shapes}
    with open(os.path.join(data, "export.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log("wrote %d shapes and %s" % (len(shapes), ", ".join(splits)))
    return meta


def check_export(repo, name, original_reader=None):
    """Round trip: the original reader (or ours) gives back exactly the exported grid."""
    with open(os.path.join(repo, "data", "facade", "export.json")) as f:
        meta = json.load(f)
    rec = meta["shapes"][name]
    path = os.path.join(repo, rec["folder"], "model_depth_fusion.binvox")
    a = original_reader(path) if original_reader else B.read_fixed(path)
    return a


# ---------------------------------------------------------------- evaluate

def _variant(style_name):
    return style_name.rsplit("_", 1)[-1]


def _target_variant(a, b):
    if a == b:
        return a
    return {("balcony", "loggia"): "mixAB", ("loggia", "balcony"): "mixBA"}.get((a, b))


def _checkpoint_id(repo, path):
    return os.path.relpath(path, repo) if path else ""


def _ingest(facade_dir, method, case_id, label, run_dir):
    from compex2.ingest import ingest
    out = os.path.join(facade_dir, "results", method, case_id, label)
    info, _ = ingest(os.path.join(facade_dir, "cases", case_id), os.path.join(run_dir, "run.json"), out)
    return info, out


def evaluate_decorgan(repo, facade_dir, data_style, data_content, log=print):
    """Ingest output_for_eval/output_content_<i>_style_<j>.binvox written by --prepvox."""
    styles = [s.strip() for s in open(os.path.join(repo, "splits", data_style + ".txt")) if s.strip()]
    contents = [s.strip() for s in open(os.path.join(repo, "splits", data_content + ".txt")) if s.strip()]
    ck_txt = os.path.join(repo, "checkpoint", data_style + "_ae", "checkpoint")
    ck = open(ck_txt).readline().strip() if os.path.exists(ck_txt) else ""
    out_dir = os.path.join(repo, "output_for_eval")
    done = []
    for i, cname in enumerate(contents[:20]):           # the original evaluates at most 20 contents
        building = cname.rsplit("_", 1)[0]
        d = os.path.join(facade_dir, "cases", cname)
        m = load_case(d)
        union = np.maximum(shifted_model(d, m, "target"), shifted_model(d, m, "edit_mask"))
        nz = np.argwhere(maxpool(union, 4) > 0)        # = the FACADE bbox in modelAE.py (128 grid sits at +64 in 256)
        lo = nz.min(0) * 4 - 8 - np.array(SHIFT)         # mask_margin 8, back to the unshifted model frame
        for j, sname in enumerate(styles[:16]):          # the original evaluates at most 16 styles
            f = os.path.join(out_dir, "output_content_%d_style_%d.binvox" % (i, j))
            if not os.path.exists(f):
                continue
            occ = B.read_raw(f)
            v = _variant(sname)
            case_id = "%s_%s" % (building, v)
            tm = load_case(os.path.join(facade_dir, "cases", case_id))
            spec = standard_window(tuple(tm["levels"]["fine"]["shape"]), lo, occ.shape)
            label = "style%02d_%s" % (j, sname)
            run_dir = os.path.join(facade_dir, "returned", "decorgan", case_id, label)
            write_run(run_dir, tm, occ, spec, "decorgan", label, {"A": sname, "B": sname}, _checkpoint_id(repo, ck),
                      extra={"expected_intervention": v, "content": cname, "style_index": j,
                             "source": "output_for_eval/" + os.path.basename(f)})
            info, out = _ingest(facade_dir, "decorgan", case_id, label, run_dir)
            done.append(out)
            log("  %s + %s -> %s (spill %d)" % (cname, sname, os.path.relpath(out, facade_dir),
                                                info["raw_spill_cells_outside_edit_mask"]))
    return done


def evaluate_decollage(repo, facade_dir, sample_dir, log=print):
    """Ingest <sample_dir>/<content>/<assignment>.npz written by the FACADE --assign test."""
    done = []
    root = os.path.join(repo, sample_dir)
    for content in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        cdir = os.path.join(root, content)
        if not content.startswith("facade_") or not os.path.isdir(cdir):
            continue
        building, source = content[len("facade_"):].rsplit("_", 1)
        for fn in sorted(os.listdir(cdir)):
            if not fn.endswith(".npz"):
                continue
            z = np.load(os.path.join(cdir, fn), allow_pickle=False)
            names = json.loads(str(z["assignment"]))
            va, vb = _variant(names["A"]), _variant(names["B"])
            tv = _target_variant(va, vb)
            if tv is None:
                log("  skip %s/%s: no case for A=%s, B=%s" % (content, fn, va, vb))
                continue
            vox = z["voxels"].astype(np.uint8)
            origin = z["origin"].astype(int)                # crop corner in the full output grid
            f = int(z["output_size"]) // 128                # 256 output: 2 output cells per 0.1 m case cell
            if f > 1:
                vox = np.pad(vox, [(0, (-s) % f) for s in vox.shape])
                nx, ny, nzz = vox.shape
                blocks = vox.reshape(nx // f, f, ny // f, f, nzz // f, f).sum(axis=(1, 3, 5))
                occ = (blocks * 2 >= f ** 3).astype(np.uint8)
            else:
                occ = vox
            if np.any(origin % f):
                raise ValueError("%s/%s: crop corner %s is not on the case grid" % (content, fn, origin))
            lo = origin // f - np.array(SHIFT)
            case_id = "%s_%s" % (building, tv)
            tm = load_case(os.path.join(facade_dir, "cases", case_id))
            spec = standard_window(tuple(tm["levels"]["fine"]["shape"]), lo, occ.shape)
            label = "from_%s__A_%s__B_%s" % (source, names["A"][len("facade_"):], names["B"][len("facade_"):])
            run_dir = os.path.join(facade_dir, "returned", "decollage", case_id, label)
            write_run(run_dir, tm, occ, spec, "decollage", label, {k: names[k] for k in ("A", "B", "R")},
                      str(z["checkpoint"]), extra={"expected": {"A": va, "B": vb}, "source": source, "content": content,
                                                   "downsample": "256 -> 128 by 2x2x2 blocks, occupied if >= 4 of 8"})
            info, out = _ingest(facade_dir, "decollage", case_id, label, run_dir)
            done.append(out)
            log("  %s A=%s B=%s -> %s (spill %d)" % (content, va, vb, os.path.relpath(out, facade_dir),
                                                     info["raw_spill_cells_outside_edit_mask"]))
    return done
