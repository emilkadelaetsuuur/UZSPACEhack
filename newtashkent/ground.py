"""Ground cover per 10 m pixel: the surface classes detect_changes.run() uses, applied to either date.

Shared by build_web_data.py (the map layer) and market.py (growth statistics). Same constants as the frozen run;
nothing here is tuned. Physical surface only: not soil type, bearing capacity or permission to build.
"""
import numpy as np
import rasterio

import detect_changes as dc

# (code, key, label, colour) in legend order; 0 = no data (cloud, shadow, NoData)
GROUND = [(1, "bare", "Bare soil", (156, 90, 46)),
          (2, "residue", "Crop residue, stubble", (217, 194, 138)),
          (3, "sparse", "Sparse vegetation", (138, 166, 90)),
          (4, "green", "Green vegetation", (31, 107, 58)),
          (5, "built", "Built-like surface", (142, 124, 195)),
          (6, "water", "Water (SCL)", (43, 108, 176))]
CODE = {key: code for code, key, _, _ in GROUND}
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
