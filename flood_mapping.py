#!/usr/bin/env python3
"""
Sentinel-1 SAR Flood Inundation Mapping -- Permanent Standalone Web Map
=======================================================================
WHY THIS APPROACH
  geemap.addLayer() writes GEE tile-server URLs into the HTML.  Those URLs
  expire after ~2 days, causing layers to go blank.  This script avoids that
  by downloading every layer as a GeoTIFF, converting it to a base64-encoded
  PNG, and embedding the PNG data URI directly inside the folium HTML.
  The resulting file is fully self-contained and never expires.

METHOD
  Change-detection: VV backscatter difference (post - pre, dB).
  Flooded open water causes specular reflection away from the sensor,
  producing a sharp drop in VV backscatter.

DATA      Copernicus Sentinel-1 GRD IW (via Google Earth Engine)
AOI       Inline polygon over the lower Chindwin / Ayeyarwady corridor
Pre-flood  2026-07-27  (+/-DATE_WINDOW days)
Post-flood 2026-08-08  (+/-DATE_WINDOW days)
Output     index.html  -- self-contained, never-expiring HTML

DATA AVAILABILITY (checked 2026-08-08)
  Both dates fall on ASCENDING track 143, which images this AOI at effectively
  100% coverage 12 days apart -- an ideal matched pair.  main() still runs a
  pre-flight availability check before starting the larger raster downloads.

RESOLUTION
  The flood mask and permanent-water layers are produced at Sentinel-1's
  native 10 m GRD pixel spacing, and the flood-area statistic is reduced at
  10 m.  Two separate limits shape how that is delivered:

  1. BROWSER DECODE.  This AOI is about 248 Mpx at 10 m.  A
     browser decodes an ImageOverlay to RGBA, so a single merged overlay would
     need ~1 GB of memory and fails outright (iOS Safari caps near 16.7 Mpx).
     Layers are therefore emitted as a GRID OF TILES -- each ~12 Mpx, its own
     ImageOverlay, grouped in a FeatureGroup so the layer control still treats
     the layer as one item.  Tiles are never merged.  This is what makes
     native 10 m renderable at all.

  2. PAGE WEIGHT.  Binary masks compress ~100x, but SAR speckle is nearly
     incompressible (~0.75 bytes/px measured).  So the flood product stays at
     10 m while the SAR VV backdrops -- display context only -- are rendered at
     SAR_DISPLAY_SCALE, derived from AOI extent to hit SAR_TARGET_MPX.  On this
     AOI that is ~50 m; at 10 m the two backdrops alone would add ~370 MB.

      flood / water mask @10 m ->  a few MB   (binary, sparse)
      SAR VV backdrop    @10 m -> 183 MB each (speckle)

REQUIREMENTS
    pip install earthengine-api geemap folium rasterio numpy Pillow

FIRST-TIME GEE SETUP
    1. Sign up at https://earthengine.google.com
    2. Enable the Earth Engine API in a Google Cloud project
    3. Run:  earthengine authenticate
       (or let this script call ee.Authenticate() automatically)
"""

import os
import json
import math
import base64
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO

import numpy as np
import ee
import geemap
import folium
from folium.plugins import MiniMap, Fullscreen, MousePosition
import rasterio
from PIL import Image

# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# AOI: either a GeoJSON file path (FeatureCollection, Feature or bare geometry)
# or an inline GeoJSON geometry.  Set AOI_GEOJSON = None to use AOI_INLINE.
AOI_GEOJSON = None
AOI_NAME    = "Lower Chindwin / Ayeyarwady Flood AOI"
AOI_INLINE  = {
    "type": "Polygon",
    "coordinates": [[
        [95.709801, 23.913460],
        [95.009766, 23.810475],
        [95.366821, 21.991442],
        [96.051407, 22.131443],
        [95.709801, 23.913460],
    ]],
}

PRE_FLOOD_DATE  = "2026-07-27"
POST_FLOOD_DATE = "2026-08-08"
DATE_WINDOW     = 1       # +/- days to search for imagery around each target date

FLOOD_DB_THRESH = -3.0    # VV drop (dB) below which pixel is classified flooded
SPECKLE_RADIUS  = 30      # focal-mean kernel radius in metres

# Sentinel-1 orbit pass used for BOTH pre- and post-flood composites.
# Change detection is only valid when both images share the same viewing
# geometry (same pass, ideally same relative orbit).  Mixing ASCENDING and
# DESCENDING scenes introduces a systematic backscatter bias that destroys the
# flood signal.  For this AOI/date pair, ASCENDING track 143 images both
# 2026-07-27 and 2026-08-08 (12 days apart) at effectively 100% coverage.
ORBIT_PASS = "ASCENDING"

# Optional: pin a single Sentinel-1 relative orbit (ground track) so pre and
# post use the identical acquisition path.  Set to None to use every track of
# the chosen pass.  Track 143 supplies the exact requested acquisition dates.
REL_ORBIT = 143

# Your GEE Cloud project ID -- leave "" to let GEE auto-detect from credentials
GEE_PROJECT = "gee-python-419405"

# Native Sentinel-1 GRD IW pixel spacing.  Flood mask, permanent water and the
# flood-area statistic all use this -- no downsampling of the flood product.
EXPORT_SCALE = 10

# Display scale for the two SAR VV backdrop layers only (see RESOLUTION above).
# None = derive it from AOI size so the backdrop lands near SAR_TARGET_MPX
# megapixels.  Speckle is near-incompressible, so a fixed scale that suits a
# small AOI produces a huge page on a large one; this keeps the budget stable.
SAR_DISPLAY_SCALE = None
SAR_TARGET_MPX    = 10

# Written to the repo root as index.html so GitHub Pages serves it directly.
# Never hand-edit index.html -- re-run this script to regenerate it.
OUTPUT_HTML = "index.html"
TEMP_DIR    = "_gee_tmp"      # deleted automatically after the map is built

# Target pixels per tile.  This bounds BOTH ends of the pipeline:
#
#   * GEE's getDownloadURL rejects requests over ~48 MB.  Layers are fetched as
#     uint8 (1 byte/px), so 12 M px per tile leaves generous headroom.
#   * Each tile becomes its own ImageOverlay in the map.  A browser decodes an
#     overlay to RGBA (4 bytes/px), so one 12 Mpx tile costs ~48 MB of decoded
#     memory.  This AOI is 248 Mpx at 10 m -- a single overlay would need ~1 GB
#     and simply fails to decode (iOS Safari caps around 16.7 Mpx).  Tiling is
#     what makes native 10 m renderable at all; tiles are never merged.
TILE_TARGET_PX = 12_000_000

# Independent tiles can be requested concurrently.  A small worker pool keeps
# the export practical for large AOIs without overwhelming Earth Engine.
DOWNLOAD_WORKERS = 4

# The legend is collapsible so it does not obscure the map.  True = start as a
# small header pill (headline figure still visible, click to expand).
LEGEND_START_COLLAPSED = True

DEG_PER_M = 1.0 / 111_320.0   # approx degrees of latitude per metre

# ──────────────────────────────────────────────────────────────────────────────
# 0. AOI LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_aoi(path: str = None, inline: dict = None, name: str = "") -> dict:
    """
    Read an AOI and return everything the rest of the script needs.

    Accepts a GeoJSON file path or an inline GeoJSON dict, and in either case a
    FeatureCollection, a single Feature, or a bare geometry -- so the AOI can be
    swapped without touching any other code.
    """
    if path:
        with open(path, encoding="utf-8") as fh:
            gj = json.load(fh)
    elif inline:
        gj = inline
    else:
        raise RuntimeError("Set AOI_GEOJSON to a file path or AOI_INLINE to a geometry.")

    if gj.get("type") == "FeatureCollection":
        features = gj["features"]
    elif gj.get("type") == "Feature":
        features = [gj]
    else:                                    # bare geometry
        features = [{"type": "Feature", "geometry": gj, "properties": {}}]

    if not features:
        raise RuntimeError(f"{path} contains no features.")

    geoms = [f["geometry"] for f in features]
    props = features[0].get("properties", {}) or {}

    # Union multiple features into one analysis geometry.
    ee_geom = ee.Geometry(geoms[0])
    for g in geoms[1:]:
        ee_geom = ee_geom.union(ee.Geometry(g), maxError=1)

    # Bounding box over every coordinate, at any nesting depth.
    xs, ys = [], []

    def walk(coords):
        if coords and isinstance(coords[0], (int, float)):
            xs.append(coords[0])
            ys.append(coords[1])
        else:
            for c in coords:
                walk(c)

    for g in geoms:
        walk(g["coordinates"])

    bbox = {"west": min(xs), "east": max(xs),
            "south": min(ys), "north": max(ys)}

    # Human-readable naming, tolerant of whatever the source happens to carry.
    name = (name or props.get("Name_EN") or props.get("name")
            or (os.path.splitext(os.path.basename(path))[0] if path else "Area of Interest"))
    townships = [t.get("TS") for t in props.get("Townships", []) if t.get("TS")]

    return {
        "ee_geom":    ee_geom,
        "geojson":    {"type": "FeatureCollection", "features": features},
        "bbox":       bbox,
        "name":       name,
        "townships":  townships,
        "name_mmr":   props.get("Name_MMR", ""),
    }

# ──────────────────────────────────────────────────────────────────────────────
# 1. GEE INITIALISATION
# ──────────────────────────────────────────────────────────────────────────────

def init_gee() -> None:
    kwargs = {"project": GEE_PROJECT} if GEE_PROJECT else {}
    try:
        ee.Initialize(**kwargs)
        print("[OK] GEE initialised.")
    except ee.EEException:
        print("[!] Not authenticated -- running ee.Authenticate() ...")
        ee.Authenticate()
        ee.Initialize(**kwargs)
        print("[OK] GEE initialised.")

# ──────────────────────────────────────────────────────────────────────────────
# 2. SENTINEL-1 RETRIEVAL
# ──────────────────────────────────────────────────────────────────────────────

def load_s1(aoi: ee.Geometry, center_date: str, window: int,
            orbit_pass: str = ORBIT_PASS, rel_orbit=REL_ORBIT) -> ee.Image:
    """Mean composite of Sentinel-1 IW GRD scenes within +/-window days.

    Both pre- and post-flood composites must share the same viewing geometry.
    orbit_pass fixes ASCENDING vs DESCENDING; rel_orbit (if not None) further
    pins one relative orbit / ground track so the pair uses the identical
    acquisition path -- the cleanest possible basis for change detection.
    """
    d_start = ee.Date(center_date).advance(-window, "day")
    d_end   = ee.Date(center_date).advance( window, "day")

    def build(with_pass: bool) -> ee.ImageCollection:
        c = (
            ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(aoi)
            .filterDate(d_start, d_end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        )
        if with_pass:
            c = c.filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
        if rel_orbit is not None:
            c = c.filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orbit))
        return c.select(["VV", "VH"])

    col = build(with_pass=True)
    n = col.size().getInfo()

    if n == 0:
        print(f"  [!] WARNING: no {orbit_pass} scenes within +/-{window}d of "
              f"{center_date}. Falling back to BOTH passes -- this mixes viewing "
              f"geometries and can bias the pre/post VV difference. Consider "
              f"widening DATE_WINDOW so a matching {orbit_pass} scene is found.")
        col = build(with_pass=False)
        n = col.size().getInfo()

    if n == 0:
        raise RuntimeError(
            f"No Sentinel-1 data within +/-{window} days of {center_date} "
            f"(pass={orbit_pass}, rel_orbit={rel_orbit}). "
            "Try widening DATE_WINDOW or setting REL_ORBIT = None."
        )

    track = f", track {rel_orbit}" if rel_orbit is not None else ""
    print(f"  [{center_date}] {n} scene(s) found{track} -> mean composite.")
    return col.mean().clip(aoi)

# ──────────────────────────────────────────────────────────────────────────────
# 2b. PRE-FLIGHT DATA AVAILABILITY CHECK
# ──────────────────────────────────────────────────────────────────────────────

def s1_availability(aoi: ee.Geometry, center_date: str, window: int,
                    orbit_pass: str, rel_orbit) -> tuple:
    """Scene count and AOI coverage fraction for one date on the chosen track."""
    d0 = ee.Date(center_date).advance(-window, "day")
    d1 = ee.Date(center_date).advance( window, "day")
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi).filterDate(d0, d1)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
    )
    if rel_orbit is not None:
        col = col.filter(ee.Filter.eq("relativeOrbitNumber_start", rel_orbit))
    col = col.select(["VV"])

    n = col.size().getInfo()
    if n == 0:
        return 0, 0.0
    frac = col.mosaic().mask().reduceRegion(
        reducer=ee.Reducer.mean(), geometry=aoi, scale=100, maxPixels=1e10
    ).get("VV")
    return n, (ee.Number(frac).getInfo() or 0.0)


def latest_acquisition(aoi: ee.Geometry) -> str:
    """Most recent S1 IW acquisition over the AOI, as YYYY-MM-DD ('' if none)."""
    col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .sort("system:time_start", False)
    )
    if col.size().getInfo() == 0:
        return ""
    return ee.Date(col.first().get("system:time_start")).format(
        "YYYY-MM-dd").getInfo()


def preflight(aoi: ee.Geometry) -> None:
    """
    Verify both dates have imagery on the configured track before doing any
    heavy work.  Sentinel-1 reaches the Earth Engine catalogue a few days after
    acquisition, so a very recent post-flood date can simply not be there yet.
    Failing here -- with the latest available date named -- beats crashing
    halfway through a long download run.
    """
    print(f"\n> Pre-flight: checking {ORBIT_PASS} track {REL_ORBIT} availability ...")
    missing = []
    for tag, date in (("pre ", PRE_FLOOD_DATE), ("post", POST_FLOOD_DATE)):
        n, cov = s1_availability(aoi, date, DATE_WINDOW, ORBIT_PASS, REL_ORBIT)
        state = f"{n} scene(s), {cov:.0%} of AOI" if n else "NO DATA"
        print(f"    {tag} {date} (+/-{DATE_WINDOW}d): {state}")
        if n == 0:
            missing.append((tag.strip(), date))
        elif cov < 0.5:
            print(f"        [!] only {cov:.0%} coverage -- most of the AOI "
                  f"cannot be assessed on this date.")

    if missing:
        newest = latest_acquisition(aoi)
        names = ", ".join(f"{t}-flood {d}" for t, d in missing)
        raise SystemExit(
            f"\n[STOP] No Sentinel-1 imagery for: {names}\n"
            f"       (pass={ORBIT_PASS}, track={REL_ORBIT}, "
            f"window=+/-{DATE_WINDOW}d)\n\n"
            f"       Latest acquisition over this AOI currently in the Earth\n"
            f"       Engine catalogue: {newest or 'none found'}\n\n"
            f"       Sentinel-1 usually appears in GEE a few days after it is\n"
            f"       acquired, so if that date is recent the scene is most\n"
            f"       likely still being ingested. Re-run this script unchanged\n"
            f"       in a day or two -- nothing else needs editing.\n\n"
            f"       Alternatives: widen DATE_WINDOW, or pick a date pair that\n"
            f"       is already available on the same track.\n"
        )
    print("    [OK] both dates available.")

# ──────────────────────────────────────────────────────────────────────────────
# 3. SPECKLE FILTERING
# ──────────────────────────────────────────────────────────────────────────────

def speckle_filter(image: ee.Image, radius: int = SPECKLE_RADIUS) -> ee.Image:
    """Boxcar (focal-mean) speckle suppression."""
    return image.focal_mean(radius=radius, kernelType="circle", units="meters")

# ──────────────────────────────────────────────────────────────────────────────
# 4. FLOOD DETECTION
# ──────────────────────────────────────────────────────────────────────────────

def detect_floods(pre: ee.Image, post: ee.Image,
                  aoi: ee.Geometry,
                  thresh: float = FLOOD_DB_THRESH):
    """
    Returns
    -------
    flood_mask  binary (1 = newly flooded)
    perm_water  binary (1 = JRC permanent/seasonal water)
    diff_db     continuous VV change image (dB)
    """
    diff_db = post.select("VV").subtract(pre.select("VV")).rename("VV_change")

    # JRC Global Surface Water v1.4 -- seasonality >= 4 months/year.
    #
    # unmask(0) is essential: the seasonality band carries NO DATA over land
    # that has never been observed as water.  Because ee .And() intersects
    # masks, feeding the raw (masked) image into .And(perm_water.Not()) deletes
    # every never-been-water pixel from the flood mask -- i.e. exactly the dry
    # land a flood would newly cover.  Unmasking to 0 makes it a filter ("this
    # pixel is not permanent water") instead of a data-availability constraint.
    perm_water = (
        ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
        .select("seasonality").gte(4).unmask(0).clip(aoi)
    )

    # HydroSHEDS terrain slope -- exclude steep pixels (unlikely to flood).
    # Left masked on purpose: the DEM has no data over sea, so its mask doubles
    # as a land mask and keeps open ocean out of the result.
    slope = ee.Terrain.slope(ee.Image("WWF/HydroSHEDS/03VFDEM")).clip(aoi)

    flood_mask = (
        diff_db.lt(thresh)          # large VV decrease
        .And(perm_water.Not())      # not already open water
        .And(slope.lt(5))           # flat terrain only
        .rename("flood")
    )
    return flood_mask, perm_water, diff_db

# ──────────────────────────────────────────────────────────────────────────────
# 5. STATISTICS
# ──────────────────────────────────────────────────────────────────────────────

def compute_flood_area_km2(flood_mask: ee.Image, aoi: ee.Geometry,
                           scale: int = EXPORT_SCALE) -> float:
    """Flood area, reduced at native resolution so nothing is generalised away."""
    area = (
        flood_mask
        .multiply(ee.Image.pixelArea())
        .reduceRegion(
            reducer=ee.Reducer.sum(), geometry=aoi,
            scale=scale, maxPixels=1e11,
        )
    )
    return ee.Number(area.get("flood")).divide(1e6).getInfo()


def compute_valid_fraction(flood_mask: ee.Image, aoi: ee.Geometry) -> float:
    """
    Fraction of the AOI that actually had usable pre AND post data.

    The VV difference is masked wherever either composite is missing, so a
    partially-imaged date silently shrinks the analysed area.  Reporting this
    keeps an unimaged gap from being read as 'no flooding detected here'.
    Reduced at a coarser scale -- this is a QA percentage, not a measurement.
    """
    frac = (
        flood_mask.mask()
        .reduceRegion(
            reducer=ee.Reducer.mean(), geometry=aoi,
            scale=60, maxPixels=1e10,
        )
    )
    return ee.Number(frac.get("flood")).getInfo() or 0.0

# ──────────────────────────────────────────────────────────────────────────────
# 6. DOWNLOAD GEE IMAGE -> LOCAL GEOTIFF
# ──────────────────────────────────────────────────────────────────────────────

def tile_deg_for(scale: int) -> float:
    """Tile edge in degrees that keeps one uint8 tile near TILE_TARGET_PX."""
    return math.sqrt(TILE_TARGET_PX) * scale * DEG_PER_M


def sar_scale_for(bbox: dict) -> int:
    """
    Display scale (m/px) for the SAR backdrops, sized to SAR_TARGET_MPX.

    SAR speckle barely compresses (~0.75 bytes/px measured), so backdrop weight
    scales with pixel count.  Deriving the scale from AOI extent keeps the page
    budget roughly constant instead of ballooning on a large AOI.
    """
    if SAR_DISPLAY_SCALE:
        return SAR_DISPLAY_SCALE
    span_deg2 = (bbox["east"] - bbox["west"]) * (bbox["north"] - bbox["south"])
    pix_deg   = math.sqrt(span_deg2 / (SAR_TARGET_MPX * 1e6))
    return max(EXPORT_SCALE, int(round(pix_deg / DEG_PER_M / 5.0) * 5))


def download_tiles(image: ee.Image, name: str, scale: int, bbox: dict) -> list:
    """
    Download a uint8 GEE image as a grid of GeoTIFF tiles (EPSG:4326).

    Tiles are deliberately NOT merged.  Each one becomes its own ImageOverlay,
    which is what makes native 10 m viable: a merged 248 Mpx image would need
    ~1 GB of decoded RGBA in the browser and fail outright on mobile, whereas
    ~12 Mpx tiles decode independently and can be evicted when off-screen.
    Keeping them separate also avoids building a 248 MB array in this process.

    Returns a list of tile file paths.
    """
    os.makedirs(TEMP_DIR, exist_ok=True)
    tile_deg = tile_deg_for(scale)

    tile_defs = []
    lat = bbox["south"]
    while lat < bbox["north"]:
        lat_end = min(lat + tile_deg, bbox["north"])
        lon = bbox["west"]
        while lon < bbox["east"]:
            lon_end = min(lon + tile_deg, bbox["east"])
            tile_defs.append((lon, lat, lon_end, lat_end))
            lon = lon_end
        lat = lat_end

    n_tiles = len(tile_defs)
    px = (tile_deg / (scale * DEG_PER_M)) ** 2 / 1e6
    print(f"  {name}: {n_tiles} tile(s) at {scale} m/px "
          f"({tile_deg:.3f} deg, ~{px:.1f} Mpx each) ...")

    paths = [os.path.join(TEMP_DIR, f"{name}_{i:03d}.tif")
             for i in range(1, n_tiles + 1)]

    def download_one(item):
        i, (w, s, e, n) = item
        tile_region = ee.Geometry.Rectangle([w, s, e, n])
        tile_path   = paths[i - 1]

        if os.path.exists(tile_path):
            return i, True
        print(f"    Tile {i}/{n_tiles} ...")
        try:
            geemap.ee_export_image(
                image.clip(tile_region),
                filename=tile_path,
                scale=scale,
                region=tile_region,
                crs="EPSG:4326",
                file_per_band=False,
            )
        except PermissionError:
            # On Windows geemap can fail while deleting its temporary ZIP even
            # though extraction completed successfully.  Keep the valid TIFF;
            # TEMP_DIR (including any leftover ZIP) is removed at the end.
            if not os.path.exists(tile_path):
                raise
        if not os.path.exists(tile_path):
            raise RuntimeError(
                f"Tile {i}/{n_tiles} download failed for {name}.\n"
                f"Try lowering TILE_TARGET_PX (currently {TILE_TARGET_PX:,})."
            )
        return i, False

    items = list(enumerate(tile_defs, 1))
    with ThreadPoolExecutor(max_workers=min(DOWNLOAD_WORKERS, n_tiles)) as pool:
        futures = [pool.submit(download_one, item) for item in items]
        for future in as_completed(futures):
            future.result()

    print(f"  [OK] {name}: {n_tiles} tile(s) downloaded.")
    return paths

# ──────────────────────────────────────────────────────────────────────────────
# 7. GEOTIFF -> BASE64 PALETTE PNG  (embedded data URI -- never expires)
# ──────────────────────────────────────────────────────────────────────────────
#
# Palette ("P" mode) PNGs are used rather than RGBA.  At 10 m this AOI is
# 248 Mpx: RGBA would allocate ~1 GB per layer in memory and compress far
# worse, while a palette image is 1 byte/px and lets PNG's filters do their job.
# Index 0 is reserved for "no data / nothing here" and made transparent.

def _palette_flood() -> list:
    pal = [0, 0, 0, 215, 48, 39]          # 0 = transparent, 1 = red
    return pal + [0, 0, 0] * 254


def _palette_water() -> list:
    pal = [0, 0, 0, 33, 102, 172]         # 0 = transparent, 1 = blue
    return pal + [0, 0, 0] * 254


def _palette_gray() -> list:
    pal = []
    for i in range(256):                  # 0 = transparent, 1..255 = grays
        pal += [i, i, i]
    return pal


def tiles_to_overlays(paths: list, palette: list, label: str,
                      skip_empty: bool = True) -> list:
    """
    Turn a layer's GeoTIFF tiles into a list of
      (data_uri_string, [[south, west], [north, east]])

    Each data URI embeds the PNG bytes directly in the HTML -- no external
    server, no expiry.  Tiles that contain no data at all are dropped when
    skip_empty is set: a flood mask is mostly empty, and omitting blank tiles
    costs nothing visually while removing dead weight from the page.
    """
    overlays, total_mb, skipped, px = [], 0.0, 0, 0

    for path in paths:
        with rasterio.open(path) as src:
            data = src.read(1)
            b    = src.bounds           # EPSG:4326 from the download step

        if data.dtype != np.uint8:
            data = np.clip(data, 0, 255).astype(np.uint8)

        px += data.size
        if skip_empty and not data.any():
            skipped += 1
            continue

        img = Image.fromarray(data)
        img = img.convert("P") if img.mode != "P" else img
        img.putpalette(palette)

        buf = BytesIO()
        img.save(buf, format="PNG", optimize=True, transparency=0)
        raw = buf.getvalue()
        total_mb += len(raw) / 1e6

        overlays.append((
            "data:image/png;base64," + base64.b64encode(raw).decode(),
            [[b.bottom, b.left], [b.top, b.right]],
        ))

    note = f", {skipped} empty tile(s) skipped" if skipped else ""
    print(f"    {label:12s} {len(overlays)} tile(s), {px/1e6:,.1f} Mpx total"
          f"  -> {total_mb:.1f} MB PNG{note}")
    return overlays

# ──────────────────────────────────────────────────────────────────────────────
# 8. BUILD PERMANENT STANDALONE FOLIUM MAP
# ──────────────────────────────────────────────────────────────────────────────

def build_map(overlays: dict, stats: dict, aoi_info: dict, output: str) -> None:
    """
    Build a folium map where every raster layer is a base64 data URI
    embedded in the HTML.  No GEE tile links -- the file works forever.
    """
    bbox = aoi_info["bbox"]
    cx = (bbox["south"] + bbox["north"]) / 2
    cy = (bbox["west"]  + bbox["east"])  / 2

    m = folium.Map(location=[cx, cy], zoom_start=10, tiles=None)

    # ── Basemaps ──────────────────────────────────────────────────────────────
    folium.TileLayer(
        tiles=("https://server.arcgisonline.com/ArcGIS/rest/services/"
               "World_Imagery/MapServer/tile/{z}/{y}/{x}"),
        attr="Esri World Imagery",
        name="Satellite (Esri)",
        overlay=False, control=True,
    ).add_to(m)
    folium.TileLayer(
        "OpenStreetMap", name="OpenStreetMap",
        overlay=False, control=True,
    ).add_to(m)

    # ── Raster overlays (base64-embedded -- permanent) ────────────────────────
    # Every layer is a *set* of tiles.  Each tile is its own ImageOverlay, and
    # a FeatureGroup gathers them so the layer control still toggles the layer
    # as one item.  See download_tiles() for why tiles are never merged.
    sar_scale = stats["sar_scale"]

    def add_layer(key: str, name: str, opacity: float, show: bool) -> None:
        group = folium.FeatureGroup(name=name, show=show)
        for uri, bounds in overlays[key]:
            folium.raster_layers.ImageOverlay(
                image=uri, bounds=bounds, opacity=opacity,
            ).add_to(group)
        group.add_to(m)

    add_layer("pre_sar",
              f"Pre-flood VV SAR ({PRE_FLOOD_DATE}, {sar_scale} m)", 0.85, False)
    add_layer("post_sar",
              f"Post-flood VV SAR ({POST_FLOOD_DATE}, {sar_scale} m)", 0.85, False)
    add_layer("water",
              f"Permanent Water (JRC, {EXPORT_SCALE} m)", 0.75, True)
    add_layer("flood",
              f"Flood Inundation ({EXPORT_SCALE} m native)", 0.85, True)

    # ── AOI boundary (GeoJSON literal embedded in HTML) ───────────────────────
    folium.GeoJson(
        aoi_info["geojson"],
        name="AOI Boundary",
        style_function=lambda _: {"color": "yellow", "weight": 2,
                                  "fillOpacity": 0},
        tooltip=aoi_info["name"],
    ).add_to(m)

    # ── Controls ──────────────────────────────────────────────────────────────
    folium.LayerControl(collapsed=False).add_to(m)
    Fullscreen(position="topright").add_to(m)
    MiniMap(toggle_display=True).add_to(m)
    MousePosition(position="bottomleft", separator=" | ",
                  prefix="Lat / Lon:").add_to(m)

    # ── Dashboard panel ───────────────────────────────────────────────────────
    flood_km2  = stats["flood_km2"]
    aoi_km2    = stats["aoi_km2"]
    valid_frac = stats["valid_frac"]
    pct_aoi    = (flood_km2 / aoi_km2 * 100.0) if aoi_km2 else 0.0

    if valid_frac < 0.995:
        coverage_note = (
            f'<div style="color:#b35806;margin-top:3px">'
            f'&#9888; Analysed area: <b>{valid_frac:.0%}</b> of AOI &mdash; the rest is '
            f'sea, steep terrain, or had no Sentinel-1 data on one of the two '
            f'dates, so it is <b>not</b> assessed (blank &ne; flood-free).</div>'
        )
    else:
        coverage_note = (
            f'<div class="fm-dim" style="margin-top:3px">'
            f'Analysed area: {valid_frac:.0%} of AOI</div>'
        )

    # Townships only exist when the AOI came from a file that lists them.
    ts_row = (f'Townships: {", ".join(aoi_info["townships"])}<br>'
              if aoi_info["townships"] else "")

    # CSS/JS kept out of the f-string below so the braces need no escaping.
    legend_css_js = """
    <style>
      #fm-legend {
        position:fixed; bottom:30px; right:10px; z-index:1000;
        background:rgba(255,255,255,0.94);
        border:1px solid #b8b8b8; border-radius:8px;
        box-shadow:0 2px 8px rgba(0,0,0,0.22);
        font-family:'Segoe UI',Arial,sans-serif;
        font-size:12px; line-height:1.55;
        max-width:262px; overflow:hidden;
      }
      #fm-legend-hdr {
        display:flex; align-items:center; gap:7px;
        padding:6px 10px; cursor:pointer; user-select:none; white-space:nowrap;
      }
      #fm-legend-hdr:hover { background:rgba(0,0,0,0.05); }
      #fm-caret { margin-left:auto; color:#888; font-size:11px; }
      #fm-legend-body {
        padding:8px 11px 10px; border-top:1px solid #e4e4e4;
        max-height:58vh; overflow-y:auto;
      }
      #fm-legend.fm-collapsed #fm-legend-body { display:none; }
      #fm-legend .fm-sw {
        display:inline-block; width:12px; height:12px; border-radius:2px;
        vertical-align:middle; margin-right:6px;
      }
      #fm-legend .fm-sep { height:1px; background:#e4e4e4; margin:6px 0; }
      #fm-legend .fm-dim { color:#999; }
      #fm-legend .fm-kpi {
        display:flex; justify-content:space-between; gap:10px; margin:1px 0;
      }
      #fm-legend .fm-kpi b { white-space:nowrap; }
    </style>
    <script>
      function fmToggleLegend() {
        var el = document.getElementById('fm-legend');
        el.classList.toggle('fm-collapsed');
        document.getElementById('fm-caret').textContent =
          String.fromCharCode(el.classList.contains('fm-collapsed') ? 0x25B8 : 0x25BE);
      }
    </script>
    """

    collapsed_cls = "fm-collapsed" if LEGEND_START_COLLAPSED else ""
    caret_glyph   = "&#9656;" if LEGEND_START_COLLAPSED else "&#9662;"
    track_txt     = f"track {REL_ORBIT}" if REL_ORBIT is not None else "all tracks"

    legend_html = f"""
    <div id="fm-legend" class="{collapsed_cls}">
      <div id="fm-legend-hdr" onclick="fmToggleLegend()"
           title="Click to show / hide the legend">
        <span class="fm-sw" style="background:#d73027;opacity:0.85"></span>
        <b>{flood_km2:,.1f} km&sup2; flooded</b>
        <span id="fm-caret">{caret_glyph}</span>
      </div>
      <div id="fm-legend-body">
        <b>Sentinel-1 Flood Map</b><br>
        <span class="fm-dim">{aoi_info["name"]}</span>
        <div class="fm-sep"></div>
        <div class="fm-kpi"><span>Pre-flood</span><b>{PRE_FLOOD_DATE}</b></div>
        <div class="fm-kpi"><span>Post-flood</span><b>{POST_FLOOD_DATE}</b></div>
        <div class="fm-kpi"><span>Orbit</span><b>{ORBIT_PASS.title()}, {track_txt}</b></div>
        <div class="fm-sep"></div>
        <span class="fm-sw" style="background:#d73027;opacity:0.85"></span>Flood Inundation<br>
        <span class="fm-sw" style="background:#2166ac;opacity:0.75"></span>Permanent Water (JRC)
        <div class="fm-sep"></div>
        <div class="fm-kpi"><span>Flood extent</span><b>{flood_km2:,.1f} km&sup2;</b></div>
        <div class="fm-kpi"><span>Share of AOI</span><b>{pct_aoi:.1f} %</b></div>
        <div class="fm-kpi"><span>AOI area</span><b>{aoi_km2:,.0f} km&sup2;</b></div>
        {coverage_note}
        <div class="fm-sep"></div>
        <div class="fm-kpi"><span>Flood / water</span><b>{EXPORT_SCALE} m native</b></div>
        <div class="fm-kpi"><span>SAR backdrop</span><b>{stats["sar_scale"]} m</b></div>
        <div class="fm-kpi"><span>Flood layer</span><b>{stats["flood_mpx"]:,.0f} Mpx</b></div>
        <div class="fm-sep"></div>
        <span class="fm-dim">
          {ts_row}Threshold : VV &lt; {FLOOD_DB_THRESH} dB<br>
          Speckle filter : {SPECKLE_RADIUS} m radius<br>
          Permanent water excluded (JRC)
        </span>
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_css_js + legend_html))

    m.save(output)
    print(f"[OK] Permanent standalone map saved -> {output}")

# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    init_gee()

    aoi_info = load_aoi(AOI_GEOJSON, AOI_INLINE, AOI_NAME)
    aoi      = aoi_info["ee_geom"]
    bbox     = aoi_info["bbox"]
    aoi_km2  = aoi.area(maxError=10).divide(1e6).getInfo()

    sar_scale = sar_scale_for(bbox)
    flood_mpx = ((bbox["east"] - bbox["west"]) * (bbox["north"] - bbox["south"])
                 / (EXPORT_SCALE * DEG_PER_M) ** 2 / 1e6)

    print(f"\n> AOI: {aoi_info['name']}")
    if aoi_info["townships"]:
        print(f"  Townships: {', '.join(aoi_info['townships'])}")
    print(f"  Area: {aoi_km2:,.0f} km2   bbox "
          f"{bbox['west']:.3f},{bbox['south']:.3f} -> "
          f"{bbox['east']:.3f},{bbox['north']:.3f}")
    print(f"  Flood layer at {EXPORT_SCALE} m: {flood_mpx:,.0f} Mpx "
          f"(tiled, never merged)   SAR backdrop: {sar_scale} m")

    # Fail fast and clearly if either date's imagery is not in GEE yet.
    preflight(aoi)

    # ── GEE server-side processing ────────────────────────────────────────────
    print(f"\n> Loading S1 pre-flood  (+/-{DATE_WINDOW}d of {PRE_FLOOD_DATE}, {ORBIT_PASS}) ...")
    pre_raw  = load_s1(aoi, PRE_FLOOD_DATE,  DATE_WINDOW, ORBIT_PASS)

    print(f"> Loading S1 post-flood (+/-{DATE_WINDOW}d of {POST_FLOOD_DATE}, {ORBIT_PASS}) ...")
    post_raw = load_s1(aoi, POST_FLOOD_DATE, DATE_WINDOW, ORBIT_PASS)

    print("> Applying speckle filter ...")
    pre  = speckle_filter(pre_raw)
    post = speckle_filter(post_raw)

    print("> Detecting flooded pixels ...")
    flood_mask, perm_water, _ = detect_floods(pre, post, aoi)

    print(f"> Computing flood area at {EXPORT_SCALE} m ...")
    flood_km2 = compute_flood_area_km2(flood_mask, aoi)
    print(f"  => Estimated newly inundated area : {flood_km2:,.2f} km2 "
          f"({flood_km2 / aoi_km2 * 100:.1f}% of AOI)")

    valid_frac = compute_valid_fraction(flood_mask, aoi)
    print(f"  => AOI actually analysed          : {valid_frac:.1%}")
    if valid_frac < 0.995:
        print(f"  [!] WARNING: only {valid_frac:.0%} of the AOI was assessed. The rest "
              f"is sea, steep terrain, or lacked Sentinel-1 data on one of the two "
              f"dates. The flood figure covers only that {valid_frac:.0%}; "
              f"unassessed areas are unknown, not dry.")

    # ── Download rasters (all uint8 so 10 m stays tractable) ──────────────────
    # SAR dB is rescaled server-side to 1..255 (0 reserved as nodata): the PNG
    # is 8-bit anyway, so quantising here costs no visible fidelity but cuts
    # transfer and memory 4x versus float32.
    def sar_byte(img: ee.Image) -> ee.Image:
        return (img.select("VV").unitScale(-25, 0)
                .multiply(254).add(1).clamp(1, 255).toByte())

    print("\n> Downloading rasters from GEE ...")
    flood_tiles = download_tiles(flood_mask.toByte(), "flood",  EXPORT_SCALE, bbox)
    water_tiles = download_tiles(perm_water.toByte(), "water",  EXPORT_SCALE, bbox)
    pre_tiles   = download_tiles(sar_byte(pre),       "pre_vv",  sar_scale, bbox)
    post_tiles  = download_tiles(sar_byte(post),      "post_vv", sar_scale, bbox)

    # ── Convert to base64 palette PNGs and embed in HTML ──────────────────────
    # SAR backdrops keep empty tiles so the grey canvas stays continuous;
    # flood/water drop them, since a blank mask tile adds weight but no pixels.
    print("> Encoding rasters as base64 palette PNGs ...")
    overlays = {
        "flood":    tiles_to_overlays(flood_tiles, _palette_flood(), "flood"),
        "water":    tiles_to_overlays(water_tiles, _palette_water(), "water"),
        "pre_sar":  tiles_to_overlays(pre_tiles,   _palette_gray(), "pre_vv",
                                      skip_empty=False),
        "post_sar": tiles_to_overlays(post_tiles,  _palette_gray(), "post_vv",
                                      skip_empty=False),
    }

    # ── Build and save the map ────────────────────────────────────────────────
    print("> Building permanent standalone HTML map ...")
    stats = {"flood_km2": flood_km2, "aoi_km2": aoi_km2,
             "valid_frac": valid_frac, "sar_scale": sar_scale,
             "flood_mpx": flood_mpx}
    build_map(overlays, stats, aoi_info, OUTPUT_HTML)

    # ── Clean up temp GeoTIFFs ────────────────────────────────────────────────
    shutil.rmtree(TEMP_DIR, ignore_errors=True)
    print("[OK] Temporary GeoTIFFs removed.")

    size_mb = os.path.getsize(OUTPUT_HTML) / 1e6
    print(f"\n{'-' * 55}")
    print(f"  Done!  Open  '{OUTPUT_HTML}'  ({size_mb:.1f} MB) in any browser.")
    print(f"  The map is self-contained and never expires.")
    print(f"{'-' * 55}")


if __name__ == "__main__":
    main()
