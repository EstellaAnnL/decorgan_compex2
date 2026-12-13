"""Direct-sun visibility by sampled sun vectors and voxel ray marching.

This is a solar-access measure only: it reports whether a point sees the sun
disc's centre along an unobstructed straight ray. It is not an interior
daylight (illuminance / daylight factor) or thermal-comfort model.
"""

import hashlib
import json
import math

from . import config as C


def sun_enu(lat_deg, day_of_year, solar_hour):
    """Unit sun vector (east, north, up) from declination and hour angle."""
    lat = math.radians(lat_deg)
    decl = math.radians(23.44) * math.sin(2 * math.pi * (284 + day_of_year) / 365.0)
    h = math.radians(15.0 * (solar_hour - 12.0))
    e = -math.cos(decl) * math.sin(h)
    n = math.cos(lat) * math.sin(decl) - math.sin(lat) * math.cos(decl) * math.cos(h)
    u = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(h)
    return (e, n, u)


def grid_axes_enu(facade_azimuth_deg):
    """ENU directions of the grid +x and +y axes (z is up); x = y cross z."""
    a = math.radians(facade_azimuth_deg)
    y_hat = (math.sin(a), math.cos(a), 0.0)
    x_hat = (math.cos(a), -math.sin(a), 0.0)
    return x_hat, y_hat


def sun_samples(settings, facade_azimuth_deg):
    x_hat, y_hat = grid_axes_enu(facade_azimuth_deg)
    out = []
    for di, doy in enumerate(settings["days_of_year"]):
        for hr in settings["solar_hours"]:
            e, n, u = sun_enu(settings["latitude_deg"], doy, hr)
            g = (e * x_hat[0] + n * x_hat[1], e * y_hat[0] + n * y_hat[1], u)
            out.append({"day": doy, "label": settings["day_labels"][di], "hour": hr,
                        "altitude_deg": math.degrees(math.asin(max(-1.0, min(1.0, u)))),
                        "dir_grid": g})
    return out


def settings_hash(settings):
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]


def ray_blocked(vox, p_cells, d, max_steps=4096):
    """Amanatides-Woo traversal from p (in cell units) along d. True if a solid cell is hit."""
    nx, ny, nz = vox.shape
    x, y, z = (int(math.floor(p_cells[0])), int(math.floor(p_cells[1])), int(math.floor(p_cells[2])))
    step, tmax, tdelta = [], [], []
    for a, (pa, da, ia) in enumerate(zip(p_cells, d, (x, y, z))):
        if da > 1e-12:
            step.append(1)
            tmax.append((ia + 1 - pa) / da)
            tdelta.append(1.0 / da)
        elif da < -1e-12:
            step.append(-1)
            tmax.append((pa - ia) / -da)
            tdelta.append(-1.0 / da)
        else:
            step.append(0)
            tmax.append(float("inf"))
            tdelta.append(float("inf"))
    bits = vox.bits
    for _ in range(max_steps):
        if 0 <= x < nx and 0 <= y < ny and 0 <= z < nz:
            if (bits >> ((x * ny + y) * nz + z)) & 1:
                return True
        else:
            # Once outside the grid in the direction of travel it can never re-enter.
            if (x < 0 and step[0] <= 0) or (x >= nx and step[0] >= 0) or \
               (y < 0 and step[1] <= 0) or (y >= ny and step[1] >= 0) or \
               (z < 0 and step[2] <= 0) or (z >= nz and step[2] >= 0):
                return False
        a = 0 if tmax[0] <= tmax[1] and tmax[0] <= tmax[2] else (1 if tmax[1] <= tmax[2] else 2)
        if a == 0:
            x += step[0]
        elif a == 1:
            y += step[1]
        else:
            z += step[2]
        tmax[a] += tdelta[a]
    return False


def point_visibility(vox, origin_m, voxel_m, p_m, samples, normal=None):
    """Fraction of daylight samples (sun above horizon) with direct sun at p.

    When ``normal`` is given (glazing), the sun must also be in front of the plane.
    Returns None when the point lies inside solid geometry.
    """
    pc = [(p_m[i] - origin_m[i]) / voxel_m for i in range(3)]
    cx, cy, cz = (int(math.floor(v)) for v in pc)
    if vox.get(cx, cy, cz):
        return None
    day = vis = 0
    hours = []
    for s in samples:
        d = s["dir_grid"]
        if d[2] <= 0:
            continue
        day += 1
        if normal is not None and (d[0] * normal[0] + d[1] * normal[1] + d[2] * normal[2]) <= 0:
            continue
        if not ray_blocked(vox, pc, d):
            vis += 1
            hours.append([s["day"], s["hour"]])
    return {"daylight_samples": day, "sunlit_samples": vis,
            "fraction": round(vis / float(day), 4) if day else 0.0, "sunlit": hours}
