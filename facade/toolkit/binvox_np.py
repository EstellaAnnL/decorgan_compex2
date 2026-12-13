"""Read and write .binvox files with numpy only (no compiled helper).

The original code reads shapes with binvox_rw.read_as_3d_array(fix_coords=True),
which reshapes the run-length data to `dims` and swaps the last two axes. So a
shape written with write_fixed(A) reads back in the original code as exactly A.

The original evaluation writer (binvox_rw_faster.write_voxel) stores its array
in plain C order without the swap: read those files with read_raw().
"""

import numpy as np

HEADER = "#binvox 1\ndim {} {} {}\ntranslate 0 0 0\nscale 1\ndata\n"


def _rle(flat):
    """Run-length pairs (value, count <= 255) of a flat uint8 0/1 array."""
    flat = np.asarray(flat, np.uint8)
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [flat.size])))
    values = flat[starts]
    # split runs longer than 255
    reps = (lengths + 254) // 255
    v = np.repeat(values, reps)
    c = np.full(v.size, 255, np.int64)
    last = np.cumsum(reps) - 1
    c[last] = lengths - (reps - 1) * 255
    out = np.empty(v.size * 2, np.uint8)
    out[0::2] = v
    out[1::2] = c
    return out.tobytes()


def write_fixed(path, a):
    """Write array a so the original read_as_3d_array(fix_coords=True) returns a."""
    a = np.asarray(a, np.uint8)
    stored = np.ascontiguousarray(np.transpose(a, (0, 2, 1)))
    d = stored.shape
    with open(path, "wb") as f:
        f.write(HEADER.format(*d).encode())
        f.write(_rle(stored.reshape(-1)))


def _read(path):
    with open(path, "rb") as f:
        if not f.readline().startswith(b"#binvox"):
            raise IOError("%s is not a binvox file" % path)
        dims = [int(x) for x in f.readline().split()[1:]]
        f.readline()
        f.readline()
        f.readline()
        raw = np.frombuffer(f.read(), np.uint8)
    data = np.repeat(raw[0::2], raw[1::2]).astype(np.uint8)
    return data.reshape(dims)


def read_fixed(path):
    """Same array the original read_as_3d_array(fix_coords=True) returns."""
    return np.ascontiguousarray(np.transpose(_read(path), (0, 2, 1)))


def read_raw(path):
    """Array written by the original binvox_rw_faster.write_voxel (no axis swap)."""
    return _read(path)


def upsample(a, f):
    """Repeat every cell f times along each axis."""
    for ax in range(3):
        a = np.repeat(a, f, axis=ax)
    return a
