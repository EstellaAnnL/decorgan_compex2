"""Draw the README pictures from the facade cases (docs/images/*.png).

Each picture is an orthographic view from the front-right, above, of the 0.1 m voxel grids in facade/cases/,
with one colour per meaning: the building mass grey, balcony slabs teal, roof features orange, the walls of a
loggia recess coral, and (DECOLLAGE) the part labels. Needs numpy and opencv (the .venv of this folder):

    .venv/bin/python facade/toolkit/make_readme_images.py          (after bash facade/run.sh data)
"""

import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from compex2.caseformat import Case  # noqa: E402

CASES = os.path.join(REPO, "facade", "cases")
OUT = os.path.join(REPO, "docs", "images")
PX = 7                                     # pixels per voxel edge before downscaling
BG = (255, 255, 255)
COL = {  # BGR
    "mass": (196, 190, 182), "slab": (143, 157, 42), "roof": (81, 162, 233), "recess": (81, 111, 231),
    "A": (128, 90, 61), "B": (179, 95, 141), "rest": (196, 190, 182),
}
SHADE = {"top": 1.0, "front": 0.86, "side": 0.70}

# camera: looking from +y (in front of the facade), +x (right) and +z (above)
C = np.array([0.55, 1.0, 0.75])
C /= np.linalg.norm(C)
R = np.cross([0, 0, 1.0], C)
R /= np.linalg.norm(R)
U = np.cross(C, R)


def grid(case, name):
    return np.frombuffer(case.raw(name), np.uint8).reshape(case.shape)


def render(occ, colour_of, boxes=(), crop=None):
    """occ: 3D bool grid; colour_of(x, y, z, face, nx, ny, nz) -> BGR; boxes: [(x0,x1,y0,y1,z0,z1,BGR)] wireframes."""
    faces = []
    pad = np.pad(occ, 1)
    for face, (dx, dy, dz) in (("side", (1, 0, 0)), ("front", (0, 1, 0)), ("top", (0, 0, 1))):
        nb = pad[1 + dx:pad.shape[0] - 1 + dx, 1 + dy:pad.shape[1] - 1 + dy, 1 + dz:pad.shape[2] - 1 + dz]
        xs, ys, zs = np.nonzero(occ & ~nb)
        for x, y, z in zip(xs, ys, zs):
            faces.append((face, x, y, z))
    corners = {"side": [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)],
               "front": [(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)],
               "top": [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]}
    proj = lambda p: (np.dot(p, R), -np.dot(p, U))
    pts_all = np.array([proj(np.array(p, float)) for p in [(0, 0, 0), (occ.shape[0], 0, 0), (0, occ.shape[1], 0),
                                                           (0, 0, occ.shape[2]), occ.shape,
                                                           (occ.shape[0], occ.shape[1], 0), (occ.shape[0], 0, occ.shape[2]),
                                                           (0, occ.shape[1], occ.shape[2])]])
    lo = pts_all.min(0)
    size = ((pts_all.max(0) - lo) * PX + 20).astype(int)
    img = np.full((size[1], size[0], 3), BG, np.uint8)
    depth = lambda f: np.dot(np.array(f[1:4], float) + 0.5, C)
    for f in sorted(faces, key=depth):
        face, x, y, z = f
        poly = np.array([((np.array(proj(np.array((x + a, y + b, z + c), float))) - lo) * PX + 10)
                         for a, b, c in corners[face]], np.int32)
        col = np.array(colour_of(x, y, z, face)) * SHADE[face]
        cv2.fillConvexPoly(img, poly, tuple(int(v) for v in col), lineType=cv2.LINE_AA)
    for x0, x1, y0, y1, z0, z1, col in boxes:
        P = lambda a, b, c: tuple(int(v) for v in ((np.array(proj(np.array((a, b, c), float))) - lo) * PX + 10))
        for a, b in [((x0, y0, z0), (x1, y0, z0)), ((x0, y1, z0), (x1, y1, z0)), ((x0, y0, z1), (x1, y0, z1)), ((x0, y1, z1), (x1, y1, z1)),
                     ((x0, y0, z0), (x0, y1, z0)), ((x1, y0, z0), (x1, y1, z0)), ((x0, y0, z1), (x0, y1, z1)), ((x1, y0, z1), (x1, y1, z1)),
                     ((x0, y0, z0), (x0, y0, z1)), ((x1, y0, z0), (x1, y0, z1)), ((x0, y1, z0), (x0, y1, z1)), ((x1, y1, z0), (x1, y1, z1))]:
            cv2.line(img, P(*a), P(*b), col, 3, cv2.LINE_AA)
    ys, xs = np.nonzero((img != BG).any(2))
    img = img[max(ys.min() - 12, 0):ys.max() + 12, max(xs.min() - 12, 0):xs.max() + 12]
    return img


def case_view(cid, labels="semantic"):
    case = Case(os.path.join(CASES, cid))
    tgt = grid(case, "target").astype(bool)
    flat = grid(case, "flat").astype(bool)
    sem = grid(case, "semantic")
    removed = flat & ~tgt
    def colour(x, y, z, face):
        if labels == "parts":
            zl = ZONES[x, y, z]
            return COL["A"] if zl == 1 else COL["B"] if zl == 2 else COL["rest"]
        s = sem[x, y, z]
        if s == 2:
            return COL["slab"]
        if s == 3:
            return COL["roof"]
        d = {"side": (1, 0, 0), "front": (0, 1, 0), "top": (0, 0, 1)}[face]
        nx, ny, nz = x + d[0], y + d[1], z + d[2]
        if nx < tgt.shape[0] and ny < tgt.shape[1] and nz < tgt.shape[2] and removed[nx, ny, nz]:
            return COL["recess"]
        return COL["mass"]
    global ZONES
    ZONES = grid(case, "zones")
    return render(tgt, colour)


def zones_view(cid):
    case = Case(os.path.join(CASES, cid))
    flat = grid(case, "flat").astype(bool)
    L = case.L
    boxes = [(L["zones"][z][0], L["zones"][z][1], L["edit_y"][0], L["edit_y"][1], L["edit_z"][0], L["edit_z"][1], COL[z])
             for z in ("A", "B")]
    rb = L["roof_box"]
    boxes.append((rb[0], rb[1], rb[2], rb[3], rb[4], rb[5], COL["slab"]))
    return render(flat, lambda *a: COL["mass"], boxes)


def labelled(imgs, titles, h=430):
    tiles = []
    s = h / max(im.shape[0] for im in imgs)             # one scale for all, so sizes compare
    for im, t in zip(imgs, titles):
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        im = np.vstack([np.full((h - im.shape[0], im.shape[1], 3), 255, np.uint8), im])
        cap = np.full((46, im.shape[1], 3), 255, np.uint8)
        cv2.putText(cap, t, (8, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
        tiles.append(np.vstack([im, cap]))
    gap = np.full((tiles[0].shape[0], 24, 3), 255, np.uint8)
    out = tiles[0]
    for t in tiles[1:]:
        out = np.hstack([out, gap, t])
    return out


def stack(top, bottom):
    w = max(top.shape[1], bottom.shape[1])
    pad = lambda im: np.hstack([im, np.full((im.shape[0], w - im.shape[1], 3), 255, np.uint8)])
    return np.vstack([pad(top), pad(bottom)])


def legend(items, width):
    width = max(width, 20 + sum(44 + 13 * len(n) for n, _ in items))
    bar = np.full((54, width, 3), 255, np.uint8)
    x = 10
    for name, col in items:
        cv2.rectangle(bar, (x, 16), (x + 24, 40), col, -1)
        cv2.putText(bar, name, (x + 32, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
        x += 44 + 13 * len(name)
    return bar


def save(name, img):
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, name), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    print("wrote docs/images/%s (%dx%d)" % (name, img.shape[1], img.shape[0]))


def main():
    method = "decollage" if os.path.exists(os.path.join(REPO, "modelAEPM.py")) else "decorgan"
    v = labelled([case_view("B001_%s" % k) for k in ("flat", "balcony", "loggia", "mixAB", "mixBA")],
                 ["flat (input)", "balcony", "loggia", "mixAB", "mixBA"])
    save("variants.png", stack(v, legend([("mass", COL["mass"]), ("balcony slab", COL["slab"]),
                                               ("roof feature", COL["roof"]), ("loggia recess", COL["recess"])], v.shape[1])))
    r = labelled([case_view(c) for c in ("B000_balcony", "B001_balcony", "B002_balcony")],
                 ["roof: none (B000)", "roof: parapet (B001)", "roof: canopy (B002)"])
    save("roofs.png", r)
    z = labelled([zones_view("B006_flat")], ["edit zones on the shared mass"], h=520)
    save("zones.png", stack(z, legend([("zone A", COL["A"]), ("zone B", COL["B"]), ("roof zone", COL["slab"])], z.shape[1])))
    if method == "decollage":
        p = labelled([case_view("B001_mixAB", "parts")], ["part labels (segmentation)"], h=520)
        save("parts.png", stack(p, legend([("1 zone A", COL["A"]), ("2 zone B", COL["B"]), ("3 walls + roof", COL["rest"])], p.shape[1])))


if __name__ == "__main__":
    main()
