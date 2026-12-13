"""Exposed-face extraction with greedy rectangle merging.

A quad is [axis, dir, plane, u0, u1, v0, v1] in fine-cell units: the face lies
on coordinate ``plane`` of ``axis`` and spans [u0,u1) x [v0,v1) of the other two
axes in increasing order (axis 0 -> (y,z), 1 -> (x,z), 2 -> (x,y)); ``dir`` is
the outward normal sign. Only faces between an occupied cell and a cell that is
empty (in the reference solid) are emitted, never internal voxels.
"""

from .grid import Vox, neighbor

_OTHER = {0: (1, 2), 1: (0, 2), 2: (0, 1)}


def _greedy(cells):
    """cells: set of (u, v) -> list of (u0,u1,v0,v1)."""
    used = set()
    rects = []
    for (u, v) in sorted(cells):
        if (u, v) in used:
            continue
        v1 = v + 1
        while (u, v1) in cells and (u, v1) not in used:
            v1 += 1
        u1 = u + 1
        while all((u1, w) in cells and (u1, w) not in used for w in range(v, v1)):
            u1 += 1
        for uu in range(u, u1):
            for vv in range(v, v1):
                used.add((uu, vv))
        rects.append((u, u1, v, v1))
    return rects


def exposed_quads(solid, color_mask=None, reference=None):
    """Greedy quads for faces of ``solid`` (optionally only cells in ``color_mask``).

    ``reference`` is the solid used for the neighbour test (default ``solid``).
    """
    ref = reference if reference is not None else solid
    shape = solid.shape
    _, ny, nz = shape
    quads = []
    for a in range(3):
        ua, va = _OTHER[a]
        for d in (1, -1):
            f = solid.bits & ~neighbor(ref.bits, shape, a, d)
            if color_mask is not None:
                f &= color_mask.bits
            if not f:
                continue
            planes = {}
            for i in Vox(shape, f).positions():
                z = i % nz
                t = i // nz
                c = (t // ny, t % ny, z)
                planes.setdefault(c[a], set()).add((c[ua], c[va]))
            for k, cells in planes.items():
                p = k + 1 if d > 0 else k
                for (u0, u1, v0, v1) in _greedy(cells):
                    quads.append([a, d, p, u0, u1, v0, v1])
    return quads


def classified_quads(src, cand):
    """Quads of ``cand`` split into retained/added, plus ghost quads of removed cells."""
    retained = src & cand
    added = cand - src
    removed = src - cand
    return {
        "retained": exposed_quads(cand, retained) if retained.bits else [],
        "added": exposed_quads(cand, added) if added.bits else [],
        "removed": exposed_quads(removed) if removed.bits else [],
    }
