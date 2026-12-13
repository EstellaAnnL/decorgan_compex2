"""Result ingestion: validate a returned occupancy grid, keep it raw, composite it."""

import json
import os
import shutil

from . import config as C
from .caseformat import Case
from .grid import Vox, read_u8_gz, sha256_bytes, size, where, write_u8_gz
from .metrics import evaluate
from .transform import determinant, full_spec, model_to_case
from .viewer import write_scene

RUN_FORMAT = "compex2-run/1"


class IngestError(Exception):
    pass


def _decode(raw, encoding, threshold):
    if encoding == "binary":
        bad = len(raw) - raw.count(0) - raw.count(1)
        if bad:
            raise IngestError("binary grid contains %d values other than 0/1" % bad)
        return raw
    if encoding == "prob255":
        t = int(round(threshold * 255))
        tbl = bytes(1 if v >= t else 0 for v in range(256))
        return raw.translate(tbl)
    raise IngestError("unknown encoding %r" % encoding)


def load_run(run_path):
    with open(run_path) as f:
        run = json.load(f)
    if run.get("format") != RUN_FORMAT:
        raise IngestError("run metadata format must be %s" % RUN_FORMAT)
    return run


def ingest(case_dir, run_path, out_dir, write_viewer=True, settings=None):
    case = Case(case_dir)
    run = load_run(run_path)
    g = run["grid"]
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        if not ok:
            raise IngestError("%s failed: %s" % (name, detail))

    check("case_id", run["case_id"] == case.id, "run %s vs case %s" % (run["case_id"], case.id))
    spec = full_spec(g["transform"], case.shape)
    check("shape", list(g["shape"]) == list(spec["model_shape"]),
          "grid shape %s, transform expects %s" % (g["shape"], spec["model_shape"]))
    check("proper_rotation", determinant(spec) == 1,
          "transform determinant %d (reflections are rejected)" % determinant(spec))
    check("voxel_size", abs(g["voxel_size_m"] - case.m["levels"]["fine"]["voxel_size_m"]) < 1e-9,
          "run %.6f m vs case %.6f m" % (g["voxel_size_m"], case.m["levels"]["fine"]["voxel_size_m"]))
    check("grid_origin", all(abs(a - b) < 1e-9 for a, b in zip(g["case_grid_origin_m"], case.m["grid_origin_m"])),
          "run %s vs case %s" % (g["case_grid_origin_m"], case.m["grid_origin_m"]))
    check("source_identity", g["source_sha256"] == case.m["files"]["flat"]["sha256"],
          "model input must be this case's flat reference")
    raw_path = os.path.join(os.path.dirname(os.path.abspath(run_path)), g["file"])
    raw_model = read_u8_gz(raw_path, size(g["shape"]))
    occ_model = _decode(raw_model, g.get("encoding", "binary"), g.get("threshold", 0.4))

    src = case.vox("flat")
    E = case.vox("edit_mask")
    case_bytes, cover = model_to_case(occ_model, case.shape, spec)
    covered = Vox.from_bytes(case.shape, cover)
    check("edit_mask_inside_model_window", not (E - covered).bits,
          "%d edit-mask cells fall outside the model window" % (E - covered).count())
    raw_case = Vox.from_bytes(case.shape, case_bytes)
    outside = ~covered
    raw_case = where(outside, src, raw_case)          # cells the model never produced keep the source
    composite = where(E, raw_case, src)
    protected_diff = ((composite ^ src) - E).count()
    check("protected_cells_match_source", protected_diff == 0, "%d protected cells differ" % protected_diff)

    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    shutil.copyfile(raw_path, os.path.join(out_dir, "raw_model_frame.u8.gz"))
    with open(os.path.join(out_dir, "run.json"), "w") as f:
        json.dump(run, f, indent=1)
    write_u8_gz(os.path.join(out_dir, "raw_case_frame.u8.gz"), raw_case.to_bytes())
    write_u8_gz(os.path.join(out_dir, "composite.u8.gz"), composite.to_bytes())

    info = {
        "case_id": case.id, "method": run["method"], "run_label": run.get("run_label", ""),
        "checkpoint_id": run.get("checkpoint_id", ""), "style_assignment": run.get("style_assignment", {}),
        "checks": checks,
        "raw_spill_cells_outside_edit_mask": ((raw_case ^ src) - E).count(),
        "cells_outside_model_window": outside.count(),
        "protected_cells_differing_after_composite": protected_diff,
        "raw_sha256": sha256_bytes(raw_case.to_bytes()),
        "composite_sha256": sha256_bytes(composite.to_bytes()),
        "files": {"raw_model_frame": "raw_model_frame.u8.gz", "raw_case_frame": "raw_case_frame.u8.gz",
                  "composite": "composite.u8.gz"},
        "composite_rule": "candidate inside the case edit mask, source (flat reference) everywhere else",
    }
    metrics = {
        "flat": evaluate(case, src, "flat", settings),
        "target": evaluate(case, case.vox("target"), "target", settings),
        "raw": evaluate(case, raw_case, "raw", settings),
        "composite": evaluate(case, composite, "composite", settings),
    }
    with open(os.path.join(out_dir, "ingest.json"), "w") as f:
        json.dump(info, f, indent=1)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=1)
    if write_viewer:
        sa = run.get("style_assignment", {})
        meta = {"method": run["method"], "checkpoint_id": run.get("checkpoint_id", ""),
                "style_assignment_text": ", ".join("%s: %s" % (k, v) for k, v in sorted(sa.items()))}
        write_scene(os.path.join(out_dir, "viewer.html"), case,
                    {"flat": src, "target": case.vox("target"), "raw": raw_case, "composite": composite},
                    meta, metrics)
    return info, metrics
