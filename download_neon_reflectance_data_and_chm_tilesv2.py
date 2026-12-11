import os
import numpy as np
import geopandas as gpd
import neonutilities as nu

tos_centroids = gpd.read_file("data/All_NEON_TOS_Plot_Centroids_V11.shp")

site_ID = os.environ.get("NEON_SITE", "ORNL")
NEON_TOKEN = os.environ.get("NEON_TOKEN")

site_plots = tos_centroids[tos_centroids['siteID'] == site_ID].copy()
site_plots['tile_easting'] = (np.floor(site_plots['easting'] / 1000) * 1000).astype(int)
site_plots['tile_northing'] = (np.floor(site_plots['northing'] / 1000) * 1000).astype(int)

site_tiles = (
    site_plots[['tile_easting', 'tile_northing']]
    .drop_duplicates()
    .sort_values(['tile_easting', 'tile_northing'])
    .reset_index(drop=True)
)

if len(site_tiles) == 0:
    raise SystemExit(f"ERROR: no TOS plot centroids found for site {site_ID}")

for i in range(len(site_tiles)):
    tile_easting = int(site_tiles.iloc[i]['tile_easting'])
    tile_northing = int(site_tiles.iloc[i]['tile_northing'])
    print(f"[{site_ID}] Reflectance tile {i + 1}/{len(site_tiles)}: {tile_easting}, {tile_northing}")
    try:
        nu.by_tile_aop(
            dpid='DP3.30006.001',
            site=site_ID,
            year=2018,
            easting=tile_easting,
            northing=tile_northing,
            include_provisional=False,
            check_size=False,
            token=NEON_TOKEN,
            savepath='./data/refl',
            skip_if_exists=True
        )
    except ValueError:
        print(f"  Skipping reflectance tile ({tile_easting}, {tile_northing}) — not in 2018 flight")

for i in range(len(site_tiles)):
    tile_easting = int(site_tiles.iloc[i]['tile_easting'])
    tile_northing = int(site_tiles.iloc[i]['tile_northing'])
    print(f"[{site_ID}] CHM tile {i + 1}/{len(site_tiles)}: {tile_easting}, {tile_northing}")
    try:
        nu.by_tile_aop(
            dpid='DP3.30015.001',
            site=site_ID,
            year=2018,
            easting=tile_easting,
            northing=tile_northing,
            include_provisional=False,
            check_size=False,
            token=NEON_TOKEN,
            savepath='./data/chm',
            skip_if_exists=True
        )
    except ValueError:
        print(f"  Skipping CHM tile ({tile_easting}, {tile_northing}) — not in 2018 flight")
