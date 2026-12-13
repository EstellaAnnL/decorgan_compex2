"""Portable case format: JSON manifest + gzip-compressed raw uint8 grids.

See docs/CASE_FORMAT.md for the full specification.
"""

import json
import os

from . import config as C
from .grid import Vox, read_u8_gz, sha256_bytes, size, write_u8_gz

FORMAT = "compex2-case/1"
AXES_DOC = {
    "order": ["x", "y", "z"],
    "x": "along the facade; x = y cross z (for a south-facing facade +x points west)",
    "y": "outward facade normal; exterior air at large y",
    "z": "up",
    "flatten": "C order: index = (x*NY + y)*NZ + z, z fastest (numpy reshape(NX,NY,NZ))",
    "cell_origin": "grid_origin_m is the local-frame position of the min corner of cell (0,0,0)",
    "local_frame": "origin at the facade x-min edge, on the facade plane (y=0), at ground (z=0)",
}

BINARY = ("flat", "target", "edit_mask")
LABEL = ("zones", "semantic")


def write_case(root, case_id, building, variant, split, grids, record):
    d = os.path.join(root, case_id)
    if not os.path.isdir(d):
        os.makedirs(d)
    files = {}
    levels = {"fine": {"shape": list(C.GRID_SHAPE), "voxel_size_m": C.VOXEL_M, "factor": 1}}
    for f in C.COARSE_FACTORS:
        levels["coarse_x%d" % f] = {"shape": [s // f for s in C.GRID_SHAPE],
                                   "voxel_size_m": round(C.VOXEL_M * f, 6), "factor": f,
                                   "rule": "any-occupied max-pool of the fine grid, block aligned at index 0"}
    for name, g in sorted(grids.items()):
        if isinstance(g, Vox):
            data = g.to_bytes()
            shape = list(g.shape)
            kind = "binary"
        else:
            data = g
            shape = list(C.GRID_SHAPE)
            kind = "label"
        fn = name + ".u8.gz"
        write_u8_gz(os.path.join(d, fn), data)
        lvl = "fine"
        for f in C.COARSE_FACTORS:
            if name.endswith("_coarse_x%d" % f):
                lvl = "coarse_x%d" % f
        files[name] = {"file": fn, "shape": shape, "dtype": "uint8", "kind": kind,
                       "level": lvl, "sha256": sha256_bytes(data)}
    manifest = {
        "format": FORMAT,
        "case_id": case_id,
        "parent_building_id": building["id"],
        "split": split,
        "variant": variant,
        "units": "m",
        "axes": AXES_DOC,
        "levels": levels,
        "grid_origin_m": record["grid_origin_m"],
        "north": {"facade_azimuth_deg": building["facade_azimuth_deg"],
                  "meaning": "compass bearing (clockwise from north) of +y, the outward facade normal"},
        "crop": {"offset_fine": [0, 0, 0], "padding": "none: the case grid is the full 128^3 crop",
                 "note": "model adapters record their own crop/permutation in run metadata"},
        "building": building,
        "intervention": {"variant": variant, "assignment": record["assignment"],
                         "balcony_depth_m": building["balcony_depth_m"],
                         "loggia_depth_m": building["loggia_depth_m"],
                         "slab_thickness_m": C.SLAB_T_M, "inset_m": C.INSET_M,
                         "storeys_affected": list(range(1, building["storeys"]))},
        "zones": {"1": {"name": "A"}, "2": {"name": "B"}, "3": {"name": "roof"},
                  "protected": "every cell where edit_mask == 0 (zone id 0); zones are disjoint"},
        "label_values": {"zones": {"0": "protected / no zone", "1": "zone A", "2": "zone B", "3": "roof zone"},
                         "semantic": {"0": "air", "1": "conditioned enclosure", "2": "balcony slab (outdoor floor structure)",
                                      "3": "roof feature (parapet or canopy)"}},
        "layout_cells": record["layout_cells"],
        "semantics": record["semantics"],
        "files": files,
    }
    with open(os.path.join(d, "case.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return d


class Case(object):
    def __init__(self, path):
        self.dir = path if os.path.isdir(path) else os.path.dirname(path)
        with open(os.path.join(self.dir, "case.json")) as f:
            self.m = json.load(f)
        if self.m.get("format") != FORMAT:
            raise ValueError("unsupported case format %r" % self.m.get("format"))
        self._cache = {}

    @property
    def id(self):
        return self.m["case_id"]

    @property
    def shape(self):
        return tuple(self.m["levels"]["fine"]["shape"])

    @property
    def L(self):
        return self.m["layout_cells"]

    def raw(self, name):
        spec = self.m["files"][name]
        data = read_u8_gz(os.path.join(self.dir, spec["file"]), size(spec["shape"]))
        if sha256_bytes(data) != spec["sha256"]:
            raise ValueError("%s/%s checksum mismatch" % (self.id, name))
        return data

    def vox(self, name):
        if name not in self._cache:
            spec = self.m["files"][name]
            self._cache[name] = Vox.from_bytes(spec["shape"], self.raw(name))
        return self._cache[name]

    def labels(self, name):
        if name not in self._cache:
            self._cache[name] = self.raw(name)
        return self._cache[name]

    def zone_vox(self, zname):
        from .grid import vox_from_labels
        key = "zone_" + zname
        if key not in self._cache:
            self._cache[key] = vox_from_labels(self.labels("zones"), self.shape, C.ZONE_IDS[zname])
        return self._cache[key]

    def cell_center_m(self, x, y, z):
        o, vs = self.m["grid_origin_m"], self.m["levels"]["fine"]["voxel_size_m"]
        return (o[0] + (x + 0.5) * vs, o[1] + (y + 0.5) * vs, o[2] + (z + 0.5) * vs)

    def m_to_cell(self, xm, ym, zm):
        o, vs = self.m["grid_origin_m"], self.m["levels"]["fine"]["voxel_size_m"]
        return (int((xm - o[0]) // vs), int((ym - o[1]) // vs), int((zm - o[2]) // vs))
