"""Case-frame <-> model-frame transforms (axis permutation, flips, crop window).

A transform spec (stored in run metadata) is

    {"permute": [p0, p1, p2], "flip": [f0, f1, f2],
     "offset": [o0, o1, o2], "model_shape": [m0, m1, m2]}

and maps a case cell c to the model cell m by

    t_k = c[permute[k]] - offset[permute[k]]
    m_k = (model_shape[k] - 1 - t_k) if flip[k] else t_k

Cells outside the model window are not represented in the model grid.
STANDARD is the adapters' frame: model axes (x, up, -outward), a proper
rotation (det +1) of the case frame, so the upstream "y is up" convention
holds and no reflection is introduced.
"""

from .grid import size

IDENTITY = {"permute": [0, 1, 2], "flip": [False, False, False], "offset": [0, 0, 0]}
STANDARD = {"permute": [0, 2, 1], "flip": [False, False, True], "offset": [0, 0, 0]}


def full_spec(spec, case_shape):
    s = dict(spec)
    if "model_shape" not in s:
        s["model_shape"] = [case_shape[s["permute"][k]] for k in range(3)]
    return s


def crop_spec(base, case_shape, lo_model, size_model):
    """Spec for a window [lo_model, lo_model + size_model) of the full model frame of ``base``.

    Window coordinates are given in the (uncropped) model frame; out-of-range windows
    are allowed (cells outside the case are zero / not covered).
    """
    out = {"permute": list(base["permute"]), "flip": list(base["flip"]),
           "offset": [0, 0, 0], "model_shape": list(size_model)}
    for k in range(3):
        a = base["permute"][k]
        n = case_shape[a]
        base_off = base["offset"][a]
        if base["flip"][k]:
            full = n - base_off if "model_shape" not in base else base["model_shape"][k]
            # full-frame m = full-1-(c-base_off); window m' = m - lo  ==  size-1-(c-off)
            out["offset"][a] = base_off + full - lo_model[k] - size_model[k]
        else:
            out["offset"][a] = base_off + lo_model[k]
    return out


def determinant(spec):
    p, f = spec["permute"], spec["flip"]
    # sign of the permutation
    sign = 1
    q = list(p)
    for i in range(3):
        while q[i] != i:
            j = q[i]
            q[i], q[j] = q[j], q[i]
            sign = -sign
    for k in range(3):
        if f[k]:
            sign = -sign
    return sign


def _axis_terms(spec, case_shape):
    """For each case axis a: list mapping c_a -> contribution to model flat index (or None)."""
    ms = spec["model_shape"]
    mstride = (ms[1] * ms[2], ms[2], 1)
    terms = [None, None, None]
    for k in range(3):
        a = spec["permute"][k]
        off = spec["offset"][a]
        col = []
        for c in range(case_shape[a]):
            t = c - off
            if t < 0 or t >= ms[k]:
                col.append(None)
                continue
            m = (ms[k] - 1 - t) if spec["flip"][k] else t
            col.append(m * mstride[k])
        terms[a] = col
    return terms


def case_to_model(data, case_shape, spec):
    """Resample case-frame bytes into the model frame (zeros outside the case)."""
    spec = full_spec(spec, case_shape)
    ms = spec["model_shape"]
    out = bytearray(size(ms))
    tx, ty, tz = _axis_terms(spec, case_shape)
    nx, ny, nz = case_shape
    zs = [(z, tz[z]) for z in range(nz) if tz[z] is not None]
    for x in range(nx):
        if tx[x] is None:
            continue
        for y in range(ny):
            if ty[y] is None:
                continue
            base = tx[x] + ty[y]
            src = (x * ny + y) * nz
            for z, t in zs:
                out[base + t] = data[src + z]
    return bytes(out)


def model_to_case(data, case_shape, spec, fill=0):
    """Resample model-frame bytes back to the case frame; cells outside the window get ``fill``.

    Returns (case_bytes, inside_window_bytes) where the second marks case cells covered
    by the model window with 1.
    """
    spec = full_spec(spec, case_shape)
    if len(data) != size(spec["model_shape"]):
        raise ValueError("model grid has %d cells, spec expects %s" % (len(data), spec["model_shape"]))
    tx, ty, tz = _axis_terms(spec, case_shape)
    nx, ny, nz = case_shape
    out = bytearray([fill]) * size(case_shape)
    cover = bytearray(size(case_shape))
    for x in range(nx):
        if tx[x] is None:
            continue
        for y in range(ny):
            if ty[y] is None:
                continue
            base = tx[x] + ty[y]
            dst = (x * ny + y) * nz
            for z in range(nz):
                t = tz[z]
                if t is None:
                    continue
                out[dst + z] = data[base + t]
                cover[dst + z] = 1
    return bytes(out), bytes(cover)
