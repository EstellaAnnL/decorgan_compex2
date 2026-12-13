"""Fixed physical and grid constants for the CompEx2 prototype.

All lengths are metres. Every design dimension is a multiple of VOXEL_M so the
procedural geometry is exact at the fine level.
"""

VOXEL_M = 0.1                      # fine voxel edge
GRID_SHAPE = (128, 128, 128)       # fine grid (x along facade, y outward, z up)
COARSE_FACTORS = (4, 8)            # DECOR-GAN 32->128 (x4, 0.4 m); DECOLLAGE 16->256 (x16 of 0.05 m = 0.8 m)

# Set by facade/facade.py from the repository it sits in: "decorgan" or "decollage".
METHOD = None

FRONT_AIR_M = 2.4                  # exterior air in front of the facade plane
SLAB_T_M = 0.2                     # floor / balcony slab thickness
P_MAX_M = 1.6                      # largest balcony projection in the dataset
R_MAX_M = 1.6                      # largest loggia recess in the dataset
EDIT_MARGIN_M = 0.4                # edit region beyond the largest intervention
ZONE_EDGE_M = 0.4                  # protected pier at each facade end
ZONE_GAP_M = 0.8                   # protected pier between zones A and B
INSET_M = 0.4                      # intervention inset inside its zone
SILL_M = 0.9                       # glazing sill above storey floor
HEAD_M = 2.4                       # glazing head above storey floor
HEADROOM_M = 2.0                   # clear height for a usable outdoor floor
GLAZING_POINT_Z_M = 1.2            # solar sample height above floor at glazing
OUTDOOR_POINT_Z_M = 1.0            # solar sample height above outdoor floor
SAMPLE_OFFSET_M = 0.05             # sample point offset off a surface

ZONE_NAMES = {1: "A", 2: "B", 3: "roof"}
ZONE_IDS = {"A": 1, "B": 2, "roof": 3}

# One building mass shared by every case: buildings differ only in facade and roof (their "style").
MASS = {"width_m": 9.6, "depth_m": 7.2, "storeys": 4, "floor_height_m": 2.8}
ROOF_TYPES = ("none", "parapet", "canopy")
PARAPET_H_M = 0.6                  # parapet height above the roof
PARAPET_T_M = 0.2                  # parapet wall thickness
CANOPY_T_M = 0.2                   # roof canopy slab thickness
CANOPY_BACK_M = 1.0                # canopy rests this far back on the roof (so it is attached)
ROOF_EDIT_M = 0.8                  # editable band above the roof (parapet + margin)
MODEL_HEADROOM_CELLS = 8           # facade_data shifts every shape up 8 cells for the DECOR-GAN export

# Semantic label grid values
SEM_AIR, SEM_CONDITIONED, SEM_BALCONY_SLAB, SEM_ROOF = 0, 1, 2, 3

# Default solar sampling (direct-sun visibility; not a daylight or thermal model)
SOLAR = {
    "latitude_deg": 40.0,
    "days_of_year": [80, 172, 355],       # ~21 Mar, ~21 Jun, ~21 Dec
    "day_labels": ["March equinox", "June solstice", "December solstice"],
    "solar_hours": [7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17],
    "time_basis": "local apparent solar time, one sample per hour, equal weight",
    "context": "no surrounding buildings or ground obstructions; rays leaving the grid are unobstructed",
}

SPLIT_SEED = 20261212
N_BUILDINGS = 14
N_DEV = 2
N_ACCEPT = 2


def m2c(m):
    """Metres to an exact fine-cell count (raises if not on the 0.1 m lattice)."""
    c = m / VOXEL_M
    r = int(round(c))
    if abs(c - r) > 1e-6:
        raise ValueError("%.4f m is not a multiple of the %.2f m voxel" % (m, VOXEL_M))
    return r
