# Lower Chindwin / Ayeyarwady Flood Inundation Map — 27 Jul → 8 Aug 2026

Sentinel-1 SAR flood-inundation mapping for the polygon supplied in
`flood_mapping.py`, covering part of the lower Chindwin / Ayeyarwady corridor
in Myanmar.

**Live dashboard:** https://geonet-myanmar.github.io/sagaing-region-flood-20260808/

## Result

| | |
|---|---|
| Pre-flood acquisition | 2026-07-27 |
| Post-flood acquisition | 2026-08-08 |
| Orbit | Sentinel-1 ascending, relative orbit (track) 143 |
| Scenes | 2 intersecting scenes on each date |
| Scene coverage | 99.99 % of AOI on both dates |
| AOI area | 14,672 km² |
| **Newly inundated area** | **1,898.48 km² (12.9 % of AOI)** |
| Area actually assessed | 99.2 % of AOI |
| Flood layer resolution | 10 m (native Sentinel-1 GRD) |
| SAR backdrop resolution | 50 m |

## Method

Change detection on VV backscatter. Open floodwater reflects radar away from
the sensor, so newly flooded ground shows a sharp drop in VV.

1. Mean composite of Sentinel-1 IW GRD scenes within ±1 day of each date.
2. Both composites use the same orbit pass and relative orbit. Mixing viewing
   geometries can introduce a systematic backscatter bias.
3. Boxcar speckle filter, 30 m radius.
4. A pixel is classified flooded where `post − pre < −3.0 dB`, it is not JRC
   permanent/seasonal water, and terrain slope is below 5°.
5. Flood area is reduced at 10 m.

### Data sources

- Copernicus **Sentinel-1** GRD IW (`COPERNICUS/S1_GRD`) via Google Earth Engine
- **JRC** Global Surface Water v1.4 — permanent/seasonal water mask
- **WWF HydroSHEDS** 3-arcsec void-filled DEM — slope mask

## Resolution and standalone map

The flood mask, permanent-water layer, and area statistic are produced at
10 m. At this AOI extent that is about 248 million pixels per layer, so the
script divides each binary layer into 28 browser-safe tiles. The pre/post SAR
backdrops are display context and render at 50 m.

The generated `index.html` embeds 48 base64 palette PNG overlays: 23 non-empty
flood tiles, 21 non-empty permanent-water tiles, and two tiles for each SAR
backdrop. Data layers therefore do not rely on expiring Earth Engine tile URLs.
The optional OpenStreetMap/Carto basemaps still require an internet connection.

## Reproducing

```bash
pip install earthengine-api geemap folium rasterio numpy Pillow
earthengine authenticate          # first time only
python flood_mapping.py
```

`flood_mapping.py` writes `index.html` at the project root. Do not hand-edit
the generated page; re-run the script. Set `GEE_PROJECT` to your Earth Engine
Cloud project ID.

### AOI and acquisition configuration

```python
AOI_GEOJSON = None
AOI_INLINE = {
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
ORBIT_PASS      = "ASCENDING"
REL_ORBIT       = 143
```

Orbit settings are specific to an AOI/date pair and must be re-checked when
either changes. The script's pre-flight check reports scene count and AOI
coverage and stops before downloads when matching imagery is missing.

## Caveats

- Blank does not mean flood-free. About 99.2 % of the AOI was assessed; steep
  terrain, permanent water, and pixels without usable paired data are excluded.
- SAR change detection cannot always distinguish open floodwater from flooded
  rice paddy or wet soil. Compare the flood layer with the pre/post VV layers
  before treating the estimate as definitive.
- The −3.0 dB threshold is a common default, not a locally calibrated value.

## Files

| Path | Purpose |
|---|---|
| `index.html` | Generated interactive standalone dashboard |
| `flood_mapping.py` | Pipeline: Earth Engine → GeoTIFF → base64 PNG → Folium map |

## Licence / attribution

Contains modified Copernicus Sentinel data (2026), processed via Google Earth
Engine. JRC Global Surface Water and WWF HydroSHEDS are used under their
respective terms.
