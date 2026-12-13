"""Building sampling, split-by-parent-building, and case generation."""

import json
import os
import random

from . import config as C
from .caseformat import write_case
from .generator import VARIANTS, build_case, feature_sizes, layout

AZIMUTHS = [180, 135, 225, 90, 270]


def sample_buildings(seed=C.SPLIT_SEED, n=C.N_BUILDINGS):
    """Every building has the same mass (C.MASS); only its style varies: facade orientation, balcony
    projection, loggia recess and roof type. The roof types rotate so every split sees all three."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        b = dict(C.MASS)
        b.update({
            "id": "B%03d" % i,
            "facade_azimuth_deg": rng.choice(AZIMUTHS),
            "balcony_depth_m": rng.choice([1.2, 1.4, 1.6]),
            "loggia_depth_m": rng.choice([1.2, 1.4, 1.6]),
            "roof": C.ROOF_TYPES[i % len(C.ROOF_TYPES)],
            "glazing": {"sill_m": C.SILL_M, "head_m": C.HEAD_M,
                        "placement": "one band per storey per zone, spanning the intervention width"},
        })
        layout(b)                       # raises if it does not fit the grid
        out.append(b)
    return out


def split_buildings(buildings, seed=C.SPLIT_SEED):
    """Split by parent building BEFORE any variant is generated."""
    ids = [b["id"] for b in buildings]
    rng = random.Random(seed + 1)
    rng.shuffle(ids)
    acc = sorted(ids[:C.N_ACCEPT])
    dev = sorted(ids[C.N_ACCEPT:C.N_ACCEPT + C.N_DEV])
    train = sorted(ids[C.N_ACCEPT + C.N_DEV:])
    return {"train": train, "dev": dev, "acceptance": acc}


def generate(out_root, log=print):
    cases_dir = os.path.join(out_root, "cases")
    if not os.path.isdir(cases_dir):
        os.makedirs(cases_dir)
    buildings = sample_buildings()
    splits = split_buildings(buildings)
    split_of = {bid: s for s, ids in splits.items() for bid in ids}
    index = []
    for b in buildings:
        for variant in VARIANTS:
            cid = "%s_%s" % (b["id"], variant)
            grids, rec = build_case(b, variant)
            write_case(cases_dir, cid, b, variant, split_of[b["id"]], grids, rec)
            index.append({"case_id": cid, "building": b["id"], "variant": variant,
                          "split": split_of[b["id"]]})
        log("generated %s (%s): %s" % (b["id"], split_of[b["id"]], ", ".join(VARIANTS)))
    with open(os.path.join(cases_dir, "index.json"), "w") as f:
        json.dump({"buildings": buildings, "splits": splits, "cases": index,
                   "seed": C.SPLIT_SEED}, f, indent=1)
    sp = os.path.join(cases_dir, "splits")
    if not os.path.isdir(sp):
        os.makedirs(sp)
    for s, ids in splits.items():
        with open(os.path.join(sp, "buildings_%s.txt" % s), "w") as f:
            f.write("\n".join(ids) + "\n")
        with open(os.path.join(sp, "cases_%s.txt" % s), "w") as f:
            f.write("\n".join(c["case_id"] for c in index if c["split"] == s) + "\n")
    with open(os.path.join(cases_dir, "feature_sizes.json"), "w") as f:
        json.dump(feature_sizes(buildings), f, indent=1)
    return cases_dir


def load_index(cases_dir):
    with open(os.path.join(cases_dir, "index.json")) as f:
        return json.load(f)
