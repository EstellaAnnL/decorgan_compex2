"""Binary voxel grids backed by Python big integers (standard library only).

Storage convention (used everywhere in this project and in the portable case
format): a grid of shape (NX, NY, NZ) is flattened in C order,

    index = (x * NY + y) * NZ + z        (z varies fastest)

which is identical to ``numpy.frombuffer(raw, uint8).reshape(NX, NY, NZ)``.
In memory, bit ``index`` of ``Vox.bits`` is the occupancy of that cell, so
set algebra, shifts and neighbour tests run at C speed without numpy.
"""

import gzip
import hashlib
import re

_TO_CHR = bytes([48] + [49] * 255)            # byte 0 -> '0', nonzero -> '1'
_FROM_CHR = bytes.maketrans(b"01", b"\x00\x01")

AXES = ("x", "y", "z")


def size(shape):
    nx, ny, nz = shape
    return nx * ny * nz


def strides(shape):
    _, ny, nz = shape
    return (ny * nz, nz, 1)


_mask_cache = {}


def full_mask(shape):
    key = ("full", tuple(shape))
    if key not in _mask_cache:
        _mask_cache[key] = (1 << size(shape)) - 1
    return _mask_cache[key]


def box_bits(shape, x0, x1, y0, y1, z0, z1):
    """Bits of the half-open cell box [x0,x1) x [y0,y1) x [z0,z1), clipped."""
    nx, ny, nz = shape
    x0, y0, z0 = max(0, x0), max(0, y0), max(0, z0)
    x1, y1, z1 = min(nx, x1), min(ny, y1), min(nz, z1)
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return 0
    col = ((1 << (z1 - z0)) - 1) << z0
    plane = 0
    for y in range(y0, y1):
        plane |= col << (y * nz)
    out = 0
    step = ny * nz
    for x in range(x0, x1):
        out |= plane << (x * step)
    return out


def coord_range_mask(shape, axis, lo, hi):
    """Cells whose coordinate on ``axis`` lies in [lo, hi)."""
    key = ("range", tuple(shape), axis, lo, hi)
    if key not in _mask_cache:
        b = [0, shape[0], 0, shape[1], 0, shape[2]]
        b[2 * axis], b[2 * axis + 1] = lo, hi
        _mask_cache[key] = box_bits(shape, *b)
    return _mask_cache[key]


def neighbor(bits, shape, axis, d):
    """N[c] = B[c + d * e_axis] (0 where the neighbour is outside the grid)."""
    if d == 0:
        return bits
    s = strides(shape)[axis] * abs(d)
    n = shape[axis]
    if d > 0:
        return (bits >> s) & coord_range_mask(shape, axis, 0, n - d)
    return (bits << s) & coord_range_mask(shape, axis, -d, n)


def dilate6(bits, shape):
    out = bits
    for a in range(3):
        out |= neighbor(bits, shape, a, 1) | neighbor(bits, shape, a, -1)
    return out


def popcount(bits):
    return bin(bits).count("1")


def bits_to_string(bits, n):
    """'0'/'1' string where character i is cell i."""
    s = format(bits, "b")
    if len(s) > n:
        raise ValueError("bits exceed grid size")
    return s.zfill(n)[::-1]


def string_to_bits(s):
    s = s[::-1]
    return int(s, 2) if s else 0


class Vox(object):
    """Binary occupancy grid."""

    __slots__ = ("shape", "bits")

    def __init__(self, shape, bits=0):
        self.shape = tuple(int(v) for v in shape)
        self.bits = bits & full_mask(self.shape) if bits else 0

    # ---------- construction / conversion ----------
    @classmethod
    def from_bytes(cls, shape, data):
        if len(data) != size(shape):
            raise ValueError("expected %d bytes for shape %s, got %d"
                             % (size(shape), tuple(shape), len(data)))
        return cls(shape, string_to_bits(bytes(data).translate(_TO_CHR).decode("ascii")))

    @classmethod
    def box(cls, shape, x0, x1, y0, y1, z0, z1):
        return cls(shape, box_bits(shape, x0, x1, y0, y1, z0, z1))

    def to_bytes(self):
        return bits_to_string(self.bits, self.n).encode("ascii").translate(_FROM_CHR)

    def to_string(self):
        return bits_to_string(self.bits, self.n)

    def packed(self):
        """Little-endian bit-packed bytes: cell i is bit (i % 8) of byte i // 8."""
        return self.bits.to_bytes((self.n + 7) // 8, "little")

    # ---------- queries ----------
    @property
    def n(self):
        return size(self.shape)

    def idx(self, x, y, z):
        _, ny, nz = self.shape
        return (x * ny + y) * nz + z

    def coords(self, i):
        _, ny, nz = self.shape
        z = i % nz
        t = i // nz
        return (t // ny, t % ny, z)

    def inside(self, x, y, z):
        nx, ny, nz = self.shape
        return 0 <= x < nx and 0 <= y < ny and 0 <= z < nz

    def get(self, x, y, z):
        if not self.inside(x, y, z):
            return 0
        return (self.bits >> self.idx(x, y, z)) & 1

    def count(self):
        return popcount(self.bits)

    def positions(self):
        """Sorted flat indices of occupied cells."""
        s = format(self.bits, "b")[::-1]
        return [m.start() for m in re.finditer("1", s)]

    def bbox(self):
        """(x0,x1,y0,y1,z0,z1) half-open, or None when empty."""
        if not self.bits:
            return None
        out = []
        for a in range(3):
            lo, hi = 0, self.shape[a]
            while not (self.bits & coord_range_mask(self.shape, a, lo, lo + 1)):
                lo += 1
            while not (self.bits & coord_range_mask(self.shape, a, hi - 1, hi)):
                hi -= 1
            out += [lo, hi]
        return tuple(out)

    def sha256(self):
        return hashlib.sha256(self.to_bytes()).hexdigest()

    # ---------- algebra ----------
    def _same(self, o):
        if self.shape != o.shape:
            raise ValueError("shape mismatch %s vs %s" % (self.shape, o.shape))

    def __and__(self, o):
        self._same(o)
        return Vox(self.shape, self.bits & o.bits)

    def __or__(self, o):
        self._same(o)
        return Vox(self.shape, self.bits | o.bits)

    def __xor__(self, o):
        self._same(o)
        return Vox(self.shape, self.bits ^ o.bits)

    def __sub__(self, o):
        self._same(o)
        return Vox(self.shape, self.bits & ~o.bits)

    def __invert__(self):
        return Vox(self.shape, ~self.bits & full_mask(self.shape))

    def __eq__(self, o):
        return isinstance(o, Vox) and self.shape == o.shape and self.bits == o.bits

    def __ne__(self, o):
        return not self.__eq__(o)

    def __hash__(self):
        return hash((self.shape, self.bits))

    def copy(self):
        return Vox(self.shape, self.bits)

    def dilate(self, steps=1):
        b = self.bits
        for _ in range(steps):
            b = dilate6(b, self.shape)
        return Vox(self.shape, b)

    def slab(self, axis, lo, hi):
        """Restrict to cells with coordinate on ``axis`` in [lo, hi)."""
        return Vox(self.shape, self.bits & coord_range_mask(self.shape, axis, lo, hi))


def where(mask, a, b):
    """Cell-wise mask ? a : b."""
    mask._same(a)
    mask._same(b)
    return Vox(a.shape, (a.bits & mask.bits) | (b.bits & ~mask.bits))


def maxpool(v, f):
    """Any-occupied downsampling by integer factor f (matches F.max_pool3d k=f,s=f)."""
    nx, ny, nz = v.shape
    if nx % f or ny % f or nz % f:
        raise ValueError("shape %s not divisible by %d" % (v.shape, f))
    r = v.bits
    for axis in (2, 1, 0):
        acc = r
        for k in range(1, f):
            acc |= neighbor(r, v.shape, axis, k)
        r = acc
    s = bits_to_string(r, v.n)
    cnx, cny, cnz = nx // f, ny // f, nz // f
    parts = []
    for cx in range(cnx):
        for cy in range(cny):
            base = (cx * f * ny + cy * f) * nz
            parts.append(s[base:base + nz:f])
    return Vox((cnx, cny, cnz), string_to_bits("".join(parts)))


def upsample(v, f):
    """Nearest-neighbour upsampling by integer factor f."""
    cnx, cny, cnz = v.shape
    cs = v.to_string()
    planes = []
    for cx in range(cnx):
        cols = []
        for cy in range(cny):
            col = cs[(cx * cny + cy) * cnz:(cx * cny + cy + 1) * cnz]
            zcol = "".join(ch * f for ch in col)
            cols.append(zcol * f)
        plane = "".join(cols)
        planes.append(plane * f)
    return Vox((cnx * f, cny * f, cnz * f), string_to_bits("".join(planes)))


def components(v, max_components=10000):
    """6-connected components as a list of Vox, largest first."""
    rest = v.bits
    comps = []
    while rest and len(comps) < max_components:
        seed = rest & -rest
        c = seed
        while True:
            n = dilate6(c, v.shape) & rest
            if n == c:
                break
            c = n
        comps.append(Vox(v.shape, c))
        rest &= ~c
    comps.sort(key=lambda g: -g.count())
    return comps


def touches(a, b):
    """True when some cell of a is equal or 6-adjacent to a cell of b."""
    return bool(dilate6(a.bits, a.shape) & b.bits)


# ---------- label grids (uint8, one byte per cell, same flattening) ----------

def labels_from_vox(pairs, shape):
    """Build a uint8 label grid from [(label, Vox), ...] (later pairs win)."""
    n = size(shape)
    acc = bytearray(n)
    for label, vox in pairs:
        if not vox.bits:
            continue
        s = vox.to_string().encode("ascii")
        mask = s.translate(bytes.maketrans(b"01", b"\x00\x01"))
        lab = s.translate(bytes.maketrans(b"01", b"\x00" + bytes([label])))
        # cells where mask==1 take label; others keep acc
        a = int.from_bytes(bytes(acc), "little")
        m = int.from_bytes(mask, "little") * 0xFF          # 0xFF in each selected byte
        acc = bytearray(((a & ~m) | int.from_bytes(lab, "little")).to_bytes(n, "little"))
    return bytes(acc)


def vox_from_labels(labels, shape, label):
    """Vox of cells whose label equals ``label``."""
    tbl = bytearray(256)
    tbl[label] = 1
    return Vox.from_bytes(shape, bytes(labels).translate(bytes(tbl)))


# ---------- raw I/O ----------

def write_u8_gz(path, data):
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(bytes(data))


def read_u8_gz(path, expected=None):
    with gzip.open(path, "rb") as f:
        data = f.read()
    if expected is not None and len(data) != expected:
        raise ValueError("%s: expected %d bytes, found %d" % (path, expected, len(data)))
    return data


def sha256_bytes(data):
    return hashlib.sha256(bytes(data)).hexdigest()
