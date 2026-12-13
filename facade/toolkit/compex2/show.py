"""One-command preview of a case: an interactive 3D explorer window (default) or,
with --md, static renders for VS Code's Markdown preview.

    bash facade/run.sh show B006_mixAB                    # a dataset case (id or folder)
    bash facade/run.sh show B006                          # all 5 variants of a building
    bash facade/run.sh show facade/examples/my_building.json  # your own geometry

Writes facade/preview/show/<case>.html and opens it (with --md: <case>.md plus PNG
renders for VS Code's Markdown preview). Standard library only.
"""

import json
import os
import struct
import subprocess
import zlib

from . import config as C
from .caseformat import Case, write_case
from .generator import VARIANTS, build_case, layout
from .grid import neighbor

VSCODE_CLI = "/Applications/Visual Studio Code.app/Contents/Resources/app/bin/code"

# colours (RGB 0-255)
GREY = (196, 190, 180)
TEAL = (42, 157, 143)
ROSE = (231, 111, 81)
ZONE_COL = {"A": (61, 90, 128), "B": (141, 95, 179)}
WHITE = (255, 255, 255)
SHADE = {"z": 1.0, "y": 0.86, "x": 0.68}        # light from above-front


# ------------------------------------------------------------------ PNG

def write_png(path, w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb[y * w * 3:(y + 1) * w * 3]) for y in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


class Image(object):
    def __init__(self, w, h, bg=WHITE):
        self.w, self.h = w, h
        self.px = bytearray(bytes(bg) * (w * h))

    def set(self, x, y, c):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.px[i:i + 3] = bytes(c)

    def rect(self, x0, y0, x1, y1, c):
        for y in range(max(0, y0), min(self.h, y1)):
            i = (y * self.w + max(0, x0)) * 3
            n = min(self.w, x1) - max(0, x0)
            if n > 0:
                self.px[i:i + 3 * n] = bytes(c) * n

    def line(self, x0, y0, x1, y1, c, dash=0):
        dx, dy = abs(x1 - x0), -abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        err, k = dx + dy, 0
        while True:
            if not dash or (k // dash) % 2 == 0:
                self.set(x0, y0, c)
            if x0 == x1 and y0 == y1:
                break
            e2, k = 2 * err, k + 1
            if e2 >= dy:
                err += dy; x0 += sx
            if e2 <= dx:
                err += dx; y0 += sy

    def save(self, path):
        write_png(path, self.w, self.h, self.px)


def shade(c, f):
    return tuple(min(255, int(v * f)) for v in c)


# ------------------------------------------------------------------ renders

def _polygon_offsets(pts, grow=0.55):
    """Pixel offsets whose centres lie inside a convex polygon grown by `grow` px
    (slight overlap closes the seams between neighbouring faces)."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    n = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n))
    orient = 1 if area > 0 else -1
    out = []
    for y in range(min(ys) - 1, max(ys) + 1):
        for x in range(min(xs) - 1, max(xs) + 1):
            px, py = x + 0.5, y + 0.5
            ok = True
            for i in range(n):
                ax, ay = pts[i]; bx, by = pts[(i + 1) % n]
                ln = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
                if ln == 0:
                    continue
                d = orient * ((bx - ax) * (py - ay) - (by - ay) * (px - ax)) / ln
                if d < -grow:
                    ok = False; break
            if ok:
                out.append((x, y))
    return out


def axo(vox_t, vox_f, f=1, k=2, zones=None, crop=None):
    """Axonometric view from front-right-above of grid vox_t (cells of f fine voxels).
    Faces: teal = added vs vox_f, rose = faces exposed by removal, grey = unchanged."""
    S = vox_t.shape
    nx, ny, nz = S
    a, b, c = 2 * k * f, k * f, 2 * k * f
    # projection of a fine-cell-corner point (X, Y, Z) in cell units of this grid
    def P(X, Y, Z):
        return ((Y - X) * a, (X + Y) * b - Z * c)
    xs = [P(X, Y, Z)[0] for X in (0, nx) for Y in (0, ny) for Z in (0, nz)]
    ys = [P(X, Y, Z)[1] for X in (0, nx) for Y in (0, ny) for Z in (0, nz)]
    if crop:                                     # crop to the bounding box of the solid (+ margin)
        x0, x1, y0, y1, z0, z1 = crop
        pts = [P(X, Y, Z) for X in (x0, x1) for Y in (y0, y1) for Z in (z0, z1)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ox, oy = -min(xs) + 6, -min(ys) + 6
    W, H = max(xs) - min(xs) + 12, max(ys) - min(ys) + 12
    img = Image(W, H)
    zb = [-1 << 30] * (W * H)
    T, F = vox_t.bits, vox_f.bits
    removed = F & ~T
    added = T & ~F
    faces = {
        "z": _polygon_offsets([(0, 0), (-a, b), (0, 2 * b), (a, b)]),
        "y": _polygon_offsets([(0, 0), (-a, b), (-a, b - c), (0, -c)]),
        "x": _polygon_offsets([(0, 0), (a, b), (a, b - c), (0, -c)]),
    }
    axis = {"x": 0, "y": 1, "z": 2}
    from .grid import Vox, bits_to_string
    n = nx * ny * nz
    added_s = bits_to_string(added, n)
    for d in ("x", "y", "z"):
        ax = axis[d]
        exposed = T & ~neighbor(T, S, ax, 1)
        rem_s = bits_to_string(neighbor(removed, S, ax, 1), n)
        offs = faces[d]
        for i in Vox(S, exposed).positions():
            z = i % nz; t = i // nz; y = t % ny; x = t // ny
            col = TEAL if added_s[i] == "1" else (ROSE if rem_s[i] == "1" else GREY)
            col = shade(col, SHADE[d])
            if d == "z":
                sx, sy = P(x, y, z + 1)
            elif d == "y":
                sx, sy = P(x, y + 1, z)
            else:
                sx, sy = P(x + 1, y, z)
            depth = (x + y + z) * 4 + {"x": 2, "y": 2, "z": 3}[d]
            sx += ox; sy += oy
            for dx, dy in offs:
                px, py = sx + dx, sy + dy
                if 0 <= px < W and 0 <= py < H:
                    j = py * W + px
                    if depth >= zb[j]:
                        zb[j] = depth
                        q = j * 3
                        img.px[q:q + 3] = bytes(col)
    # edges: darken pixels where depth jumps (silhouette / creases)
    out = bytearray(img.px)
    for py in range(1, H - 1):
        for px in range(1, W - 1):
            j = py * W + px
            dz = zb[j]
            if dz < -1 << 29:
                continue
            if abs(zb[j + 1] - dz) > 6 or abs(zb[j + W] - dz) > 6:
                q = j * 3
                out[q:q + 3] = bytes(shade(tuple(img.px[q:q + 3]), 0.55))
    img.px = out
    for zn, box in (zones or {}).items():
        x0, x1, y0, y1, z0, z1 = [v / float(f) for v in box]
        cs = [(X, Y, Z) for X in (x0, x1) for Y in (y0, y1) for Z in (z0, z1)]
        for p in cs:
            for q in cs:
                if sum(1 for u, v in zip(p, q) if u != v) == 1 and p < q:
                    (ax_, ay_), (bx_, by_) = P(*p), P(*q)
                    img.line(int(ax_ + ox), int(ay_ + oy), int(bx_ + ox), int(by_ + oy), ZONE_COL[zn], dash=4)
    return img


def elevation(case, s=4):
    """Front elevation (looking at the facade along -y): depth-shaded, zones outlined."""
    T, F = case.vox("target"), case.vox("flat")
    nx, ny, nz = T.shape
    fy = case.L["fy"]
    img = Image(nx * s, nz * s)
    tb, fb = T.to_string(), F.to_string()
    for x in range(nx):
        for z in range(nz):
            for y in range(ny - 1, -1, -1):
                i = (x * ny + y) * nz + z
                if tb[i] == "1":
                    if fb[i] != "1":
                        col = TEAL
                    elif y < fy - 1:
                        col = ROSE
                    else:
                        col = GREY
                    col = shade(col, 0.75 + 0.25 * (y - (fy - 20)) / 40.0 if y < fy + 20 else 1.0)
                    X = nx - 1 - x                     # seen from outside, +x runs to the left
                    img.rect(X * s, (nz - 1 - z) * s, (X + 1) * s, (nz - z) * s, col)
                    break
    for zn in ("A", "B"):
        x0, x1 = nx - case.L["zones"][zn][1], nx - case.L["zones"][zn][0]
        z0, z1 = case.L["edit_z"]
        Y0, Y1 = (nz - z1) * s, (nz - z0) * s
        for a_, b_ in (((x0 * s, Y0), (x1 * s, Y0)), ((x0 * s, Y1), (x1 * s, Y1)),
                       ((x0 * s, Y0), (x0 * s, Y1)), ((x1 * s, Y0), (x1 * s, Y1))):
            img.line(a_[0], a_[1], b_[0], b_[1], ZONE_COL[zn], dash=6)
    return img


def section(case, x, s=4):
    """Vertical section at grid x (outward +y to the right, up is up)."""
    T, F, E = case.vox("target"), case.vox("flat"), case.vox("edit_mask")
    _, ny, nz = T.shape
    img = Image(ny * s, nz * s)
    tb, fb = T.to_string(), F.to_string()
    for y in range(ny):
        for z in range(nz):
            i = (x * ny + y) * nz + z
            t, f = tb[i] == "1", fb[i] == "1"
            col = GREY if (t and f) else TEAL if t else ROSE if f else None
            if col:
                img.rect(y * s, (nz - 1 - z) * s, (y + 1) * s, (nz - z) * s, col)
    y0, y1 = case.L["edit_y"]
    z0, z1 = case.L["edit_z"]
    for a_, b_ in (((y0 * s, (nz - z1) * s), (y1 * s, (nz - z1) * s)), ((y0 * s, (nz - z0) * s), (y1 * s, (nz - z0) * s)),
                   ((y0 * s, (nz - z1) * s), (y0 * s, (nz - z0) * s)), ((y1 * s, (nz - z1) * s), (y1 * s, (nz - z0) * s))):
        img.line(a_[0], a_[1], b_[0], b_[1], (61, 90, 128), dash=6)
    fy = case.L["fy"]
    img.line(fy * s, 0, fy * s, nz * s - 1, (150, 150, 150), dash=3)
    return img


def plan(case, s=4):
    """Top view (roof plan) with balconies and loggia recesses."""
    T, F = case.vox("target"), case.vox("flat")
    nx, ny, nz = T.shape
    img = Image(nx * s, ny * s)
    tb, fb = T.to_string(), F.to_string()
    for x in range(nx):
        for y in range(ny):
            base = (x * ny + y) * nz
            col = None
            for z in range(nz - 1, -1, -1):
                if tb[base + z] == "1":
                    col = TEAL if fb[base + z] != "1" else GREY
                    col = shade(col, 0.55 + 0.45 * z / float(nz))
                    X = nx - 1 - x                     # facade at the bottom, aligned with the elevation
                    img.rect(X * s, y * s, (X + 1) * s, (y + 1) * s, col)
                    break
    return img


# ------------------------------------------------------------------ markdown

def _tbl(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def render_case(case_dir, out_dir):
    case = Case(case_dir)
    m, L = case.m, case.L
    cid = case.id
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    T, F = case.vox("target"), case.vox("flat")
    bb = (F | T).bbox()
    pad = 2
    crop = (max(0, bb[0] - pad), bb[1] + pad, max(0, bb[2] - pad), bb[3] + pad, 0, bb[5] + pad)
    zones = {zn: (L["zones"][zn][0], L["zones"][zn][1], L["edit_y"][0], L["edit_y"][1], L["edit_z"][0], L["edit_z"][1])
             for zn in ("A", "B")}
    imgs = {}
    def save(name, img):
        fn = "%s_%s.png" % (cid, name)
        img.save(os.path.join(out_dir, fn))
        imgs[name] = fn
    save("axo_target", axo(T, F, 1, 2, zones, crop))
    save("axo_flat", axo(F, F, 1, 2, None, crop))
    save("elevation", elevation(case))
    for zn in ("A", "B"):
        save("section_" + zn, section(case, (L["zones"][zn][0] + L["zones"][zn][1]) // 2))
    save("plan", plan(case))
    for fct in C.COARSE_FACTORS:
        ct, cf = case.vox("target_coarse_x%d" % fct), case.vox("flat_coarse_x%d" % fct)
        ccrop = tuple((v // fct) if i % 2 == 0 else -(-v // fct) for i, v in enumerate(crop))
        save("coarse_x%d" % fct, axo(ct, cf, fct, 2, None, ccrop))

    b, iv, sem = m["building"], m["intervention"], m["semantics"]
    vs = C.VOXEL_M
    lines = ["# %s" % cid, ""]
    lines.append("**Building** %s &nbsp; **variant** `%s` &nbsp; **split** %s &nbsp; **zone A** %s &nbsp; **zone B** %s" % (
        m["parent_building_id"], m["variant"], m["split"], iv["assignment"]["A"], iv["assignment"]["B"]))
    lines.append("")
    lines.append("Colours: grey = unchanged, teal = added (balcony slab), "
                 "orange = surfaces exposed by carving (loggia), dashed blue / purple = edit zone A / B.")
    lines += ["", "## 3D (target)", "", "![target](%s)" % imgs["axo_target"], "",
              "## 3D (flat input, for comparison)", "", "![flat](%s)" % imgs["axo_flat"], "",
              "## Front elevation", "", "Looking straight at the facade from outside (so zone A, at low x, is on the right); darker = further back.", "",
              "![elevation](%s)" % imgs["elevation"], "",
              "## Sections through zone centres", "",
              "Cut along x at the centre of each zone; outward (+y) is to the right, the grey dashed line is the original facade plane, "
              "the blue dashed box is the edit region. Orange = removed by a loggia, teal = added slab.", "",
              "| Zone A (x = %d) | Zone B (x = %d) |" % ((L["zones"]["A"][0] + L["zones"]["A"][1]) // 2, (L["zones"]["B"][0] + L["zones"]["B"][1]) // 2),
              "|---|---|", "| ![A](%s) | ![B](%s) |" % (imgs["section_A"], imgs["section_B"]), "",
              "## Roof plan", "", "Seen from above with the facade at the bottom, aligned with the elevation; teal = balconies, brighter = higher.", "", "![plan](%s)" % imgs["plan"], "",
              "## What the models see (coarse input)", "",
              "| DECOR-GAN input, x4 (0.4 m cells, 32³) | DECOLLAGE input, x8 (0.8 m cells, 16³) |", "|---|---|",
              "| ![x4](%s) | ![x8](%s) |" % (imgs["coarse_x4"], imgs["coarse_x8"]), ""]

    lines += ["## Building parameters (`building`)", "",
              _tbl(["Parameter", "Value"], [[k, json.dumps(v)] for k, v in sorted(b.items())]), "",
              "## Intervention (`intervention`)", "",
              _tbl(["Parameter", "Value"], [[k, json.dumps(v)] for k, v in sorted(iv.items())]), "",
              "## Orientation and grid", "",
              _tbl(["Item", "Value"], [
                  ["facade azimuth", "%s° (%s)" % (m["north"]["facade_azimuth_deg"], m["north"]["meaning"])],
                  ["grid", "%s cells at %.2f m" % ("×".join(map(str, m["levels"]["fine"]["shape"])), vs)],
                  ["grid_origin_m", json.dumps(m["grid_origin_m"])],
                  ["axes", "x along facade, y outward, z up"]]), "",
              "## Layout in cells (`layout_cells`)", "",
              _tbl(["Key", "Value", "In metres"], [[k, json.dumps(v), json.dumps(_m(v, vs))] for k, v in sorted(L.items())]), ""]
    if sem["slabs"]:
        lines += ["## Balcony slabs (`semantics.slabs`)", "",
                  _tbl(["Zone", "Storey", "Box x0,x1,y0,y1,z0,z1 (m)"], [[s["zone"], s["storey"], s["box_m"]] for s in sem["slabs"]]), ""]
    if sem["enclosure"]["subtract_boxes_m"]:
        lines += ["## Loggia cuts (`semantics.enclosure.subtract_boxes_m`)", "",
                  _tbl(["#", "Box x0,x1,y0,y1,z0,z1 (m)"], [[i + 1, bx] for i, bx in enumerate(sem["enclosure"]["subtract_boxes_m"])]), ""]
    if sem["outdoor_floors"]:
        lines += ["## Outdoor floors (`semantics.outdoor_floors`)", "",
                  _tbl(["Zone", "Storey", "Kind", "Floor level (m)", "Area (m²)"],
                       [[o["zone"], o["storey"], o["kind"], o["z_m"], o["area_m2"]] for o in sem["outdoor_floors"]]),
                  "", "Total outdoor floor area: **%.2f m²**" % sum(o["area_m2"] for o in sem["outdoor_floors"]), ""]
    lines += ["## Glazing (`semantics.glazing`)", "",
              _tbl(["Zone", "Storey", "Plane y (m)", "x (m)", "Sill–head z (m)", "Moved into recess"],
                   [[g["zone"], g["storey"], g["plane_y_m"], g["x_m"], g["z_m"], g["moved_to_recess"]] for g in sem["glazing"]]), "",
              "## Voxel counts", "",
              _tbl(["Grid", "Occupied cells", "Volume (m³)"],
                   [["flat", F.count(), round(F.count() * vs ** 3, 3)], ["target", T.count(), round(T.count() * vs ** 3, 3)],
                    ["added", (T - F).count(), round((T - F).count() * vs ** 3, 3)],
                    ["removed", (F - T).count(), round((F - T).count() * vs ** 3, 3)]]), "",
              "## Files", "", _tbl(["Grid", "File", "Shape", "Kind"],
                                    [[k, v["file"], "×".join(map(str, v["shape"])), v["kind"]] for k, v in sorted(m["files"].items())]), "",
              "Case folder: `%s`" % os.path.relpath(case.dir, _root()), "",
              "<details><summary>Full case.json</summary>", "", "```json", json.dumps(m, indent=1, sort_keys=True), "```", "", "</details>", ""]
    md = os.path.join(out_dir, cid + ".md")
    with open(md, "w") as f:
        f.write("\n".join(lines))
    return md, case


def _m(v, vs):
    if isinstance(v, list):
        return [_m(x, vs) for x in v]
    return round(v * vs, 3) if isinstance(v, int) else v


def _root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ custom geometry

REQUIRED = ["id", "width_m", "depth_m", "storeys", "floor_height_m", "facade_azimuth_deg",
            "balcony_depth_m", "loggia_depth_m"]


def from_spec(spec_path, build):
    """Generate case(s) from a building spec JSON into facade/custom/. Returns case dirs."""
    with open(spec_path) as f:
        spec = json.load(f)
    missing = [k for k in REQUIRED if k not in spec]
    if missing:
        raise ValueError("%s is missing: %s" % (spec_path, ", ".join(missing)))
    variants = spec.get("variants") or [spec.get("variant", "mixAB")]
    if variants == ["all"]:
        variants = list(VARIANTS)
    bad = [v for v in variants if v not in VARIANTS]
    if bad:
        raise ValueError("unknown variant(s) %s; choose from %s" % (bad, list(VARIANTS)))
    for k in ("balcony_depth_m", "loggia_depth_m"):
        if not 0 < spec[k] <= C.P_MAX_M:
            raise ValueError("%s must be in (0, %.1f] m (the edit region is sized for that)" % (k, C.P_MAX_M))
    if int(spec["storeys"]) < 2:
        raise ValueError("storeys must be >= 2 (interventions start at storey 1)")
    b = {k: spec[k] for k in REQUIRED}
    b["storeys"] = int(b["storeys"])
    b["glazing"] = {"sill_m": C.SILL_M, "head_m": C.HEAD_M,
                    "placement": "one band per storey per zone, spanning the intervention width"}
    for k in ("width_m", "depth_m", "floor_height_m", "balcony_depth_m", "loggia_depth_m"):
        C.m2c(b[k])                      # raises if not a multiple of 0.1 m
    nx, ny, nz = C.GRID_SHAPE
    lim_w = (nx - 8) * C.VOXEL_M
    lim_d = (ny - C.m2c(C.FRONT_AIR_M) - 4) * C.VOXEL_M
    lim_h = (nz - 4) * C.VOXEL_M
    min_w = (2 * (C.m2c(C.ZONE_EDGE_M) + C.m2c(C.ZONE_GAP_M) // 2 + 2 * C.m2c(C.INSET_M)) + 2) * C.VOXEL_M
    probs = []
    if not round(min_w, 1) <= round(b["width_m"], 1) <= round(lim_w, 1):
        probs.append("width_m %.1f must be between %.1f and %.1f m" % (b["width_m"], min_w, lim_w))
    if not 0 < round(b["depth_m"], 1) <= round(lim_d, 1):
        probs.append("depth_m %.1f must be at most %.1f m" % (b["depth_m"], lim_d))
    if round(b["storeys"] * b["floor_height_m"], 1) > round(lim_h, 1):
        probs.append("height %d x %.1f = %.1f m must be at most %.1f m (fewer storeys or lower floor height)"
                     % (b["storeys"], b["floor_height_m"], b["storeys"] * b["floor_height_m"], lim_h))
    if probs:
        raise ValueError("%s does not fit the %.1f m grid: %s" % (os.path.basename(spec_path), nx * C.VOXEL_M, "; ".join(probs)))
    layout(b)                            # final check against the 128³ grid
    root = os.path.join(build, "custom")
    dirs = []
    for v in variants:
        grids, rec = build_case(b, v)
        dirs.append(write_case(root, "%s_%s" % (b["id"], v), b, v, "custom", grids, rec))
    return dirs


def resolve(target, build):
    """Case id, building id, case folder, or spec JSON -> list of case dirs."""
    if target.endswith(".json") and os.path.isfile(target) and os.path.basename(target) != "case.json":
        return from_spec(target, build)
    if os.path.isdir(target):
        return [target]
    for root in (os.path.join(build, "cases"), os.path.join(build, "custom")):
        if os.path.isdir(os.path.join(root, target)):
            return [os.path.join(root, target)]
        group = sorted(os.path.join(root, d) for d in os.listdir(root) if d.startswith(target + "_")) if os.path.isdir(root) else []
        if group:
            return group
    raise ValueError("no case, building or spec file called %r" % target)


def open_in_vscode(paths):
    if not os.path.exists(VSCODE_CLI):
        return False
    subprocess.Popen([VSCODE_CLI, "-r", _root()] + list(paths), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def open_window(paths):
    """Open the explorer page(s) in the default browser (a new window/tab on macOS)."""
    for p in paths:
        subprocess.Popen(["open", p], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(target, build, open_it=True, markdown=False):
    """Default: interactive 3D explorer (HTML) opened in a window. markdown=True: static
    Markdown + PNG renders opened in VS Code instead."""
    from .explorer import write_explorer
    out_dir = os.path.join(build, "preview", "show")
    outs = []
    for d in resolve(target, build):
        if markdown:
            path, case = render_case(d, out_dir)
        else:
            case = Case(d)
            path = write_explorer(os.path.join(out_dir, case.id + ".html"), case)
        iv = case.m["intervention"]["assignment"]
        print("%-16s A=%-8s B=%-8s  %s" % (case.id, iv["A"], iv["B"], path))
        outs.append(path)
    if open_it:
        if markdown:
            print("opened in VS Code" if open_in_vscode(outs) else
                  "VS Code not found at %s; open the .md files and press Cmd+Shift+V" % VSCODE_CLI)
        else:
            open_window(outs)
            print("opened the 3D explorer (drag / swipe to rotate, pinch or +/- to zoom)")
    return outs
