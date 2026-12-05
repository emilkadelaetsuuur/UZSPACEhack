"""Ground cover per 10 m pixel: the surface classes detect_changes.run() uses, applied to either date.

Shared by build_web_data.py (the map layer) and market.py (growth statistics). Same constants as the frozen run;
nothing here is tuned. Physical surface only: not soil type, bearing capacity or permission to build.
"""
import numpy as np
import rasterio

import detect_changes as dc

# (code, key, label, colour, alpha) in legend order; 0 = no data (cloud, shadow, NoData).
# Display colours: the usual hues for vegetation, water, soil and straw, and magenta for built-like surface, the subject
# of the review. Sparse vegetation is the vegetation green at lower opacity, one family with dense vegetation.
# Checked with a colour-vision validator against a dark surface: the closest pair under protanopia is built-like and
# water (rare, mostly the river), told apart by the legend and the readout under the cursor.
GROUND = [(5, "built", "Built-like surface", (208, 112, 200), 255),
          (1, "bare", "Bare ground", (192, 112, 56), 255),
          (2, "residue", "Harvested field, stubble", (207, 174, 58), 255),
          (4, "green", "Vegetation, dense", (51, 160, 112), 255),
          (3, "sparse", "Vegetation, sparse", (51, 160, 112), 110),
          (6, "water", "Water", (60, 128, 240), 255)]
CODE = {key: code for code, key, *_ in GROUND}
SCL_WATER = 6


def ground_classes(date, pack):
    """Class code per pixel. Order of precedence: water, built-like, crop residue, bare soil, green, sparse vegetation."""
    refl, nodata, scl_ok, _ = dc.load_scene(date)
    with rasterio.open(pack / "02_sentinel2" / f"s2_{date.replace('-', '')}_scl.tif") as src:
        water = src.read(1) == SCL_WATER
    i = dc.indices(refl)
    built = (i["swir_red"] < dc.BUILT_RATIO) & (i["ndvi"] < dc.BUILT_NDVI) & (i["ndti"] < dc.BUILT_NDTI)
    residue = (i["ndti"] > dc.RESIDUE_NDTI) & (i["ndvi"] < dc.RESIDUE_NDVI)
    cls = np.full(nodata.shape, CODE["sparse"], dtype="uint8")          # everything in between
    cls[i["ndvi"] > dc.CROP_NDVI] = CODE["green"]                       # green crop canopy or trees
    cls[(i["ndvi"] < dc.BARE_NDVI) & ~built] = CODE["bare"]             # bare or harvested ground (bare2)
    cls[residue] = CODE["residue"]                                      # crop residue (residue2), never built-like
    cls[built] = CODE["built"]                                          # built-like (built2)
    cls[water] = CODE["water"]
    cls[nodata | ~(scl_ok | water)] = 0
    return cls
