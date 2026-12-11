# Scripts

## How to run

From the repository root (the directory containing `Run_v2.py`), install the
Python dependencies listed at the end of this document, then run:

```bash
python Run_v2.py
```

`Run_v2.py` checks for locally available 2018 AOP reflectance and canopy height
model (CHM) tile pairs across `data/refl/` and `data/chm/` before prompting for
target sites:

- **Matching 2018 tile pairs found:** records those sites as already detected
  and skips the download script for any target site present in that set.
- **No matching pairs for a target site:** runs `download_neon_reflectance_data_and_chm_tilesv2.py`
  for that site using `NEON_SITE` and `NEON_TOKEN`.
- **Existing vegetation CSV (`data/veg_structure_data_by_genus_<SITE>.csv`):**
  skips `NEON_TOS_Vegetation_Structure_data_wrangler.py` for that site if the
  CSV already exists; otherwise runs the wrangler for that site.
- **Pooled EDA & classification:** sets `NEON_SITES` to the comma-joined target
  sites and runs `eda_analysis.py` followed by `multi_site_classification.py`.

Target site IDs are uppercased, split on commas (default: `ORNL,GRSM,MLBS`), and
validated against `NEON_terrestrial_site_IDs.txt`. Any script returning a
non-zero exit code stops the pipeline immediately.

`Run_v2.py` reuses the NEON API token saved in `data/neon_token.txt` if present,
or prompts for a token and saves it under `data/`. The token is passed via the
`NEON_TOKEN` environment variable. **A token and internet access are still
required when generating new vegetation CSVs**, because the vegetation
structure wrangler downloads field survey data and queries the NEON locations
API. Get a token from your user account at neonscience.org.

Fixed parameters: AOP year **2018**, vegetation structure **RELEASE-2024**.
The pipeline does not automatically fall back to other years or releases.

Individual scripts can also be run standalone using `NEON_SITE` (single site,
default `ORNL`) or `NEON_SITES` (comma-separated list, default `ORNL,GRSM,MLBS`
or `NEON_SITE`).

### Using existing AOP imagery

Place the original NEON reflectance HDF5 and CHM GeoTIFF files in `data/refl/`
and `data/chm/`, respectively. Both file paths must include a directory named
`2018`. Preserve the original filenames. For example, to run using only the
ORNL observation tower tile:

```text
data/
├── refl/
│   └── 2018/
│       └── NEON_D07_ORNL_DP3_744000_3983000_reflectance.h5
└── chm/
    └── 2018/
        └── NEON_D07_ORNL_DP3_744000_3983000_CHM.tif
```

NEON's original nested download directories also work. A matching pair must
have the same site ID (parsed from filename index 2) and occur under a `2018`
path component.

Having local 2018 tile pairs skips downloading missing tiles for that site, so
ensure the tiles covering your target plots are present when working offline
or with pre-staged imagery.

Downloaded AOP imagery and the saved API token should be excluded from Git via
`.gitignore`. Generated CSVs, maps, and EDA figures can be kept or regenerated
as needed.

---

## 1. `download_neon_reflectance_data_and_chm_tilesv2.py`

Determines which 1 km AOP tiles contain the selected site's TOS plot centroids
and downloads reflectance and CHM tiles for those coordinates.

- Reads `data/All_NEON_TOS_Plot_Centroids_V11.shp` and filters rows where
  `siteID` matches `NEON_SITE` (default `ORNL`).
- Floors each plot's `easting` and `northing` to a 1000 m grid (`tile_easting`,
  `tile_northing`), drops duplicates, and sorts by coordinates. Exits with an
  error if no plot centroids exist for the site.
- Iterates through the unique tiles to download `DP3.30006.001` (reflectance)
  into `./data/refl` for year `2018`, catching `ValueError` if a tile is not in
  the 2018 flight.
- Iterates through the unique tiles a second time to download `DP3.30015.001`
  (CHM) into `./data/chm` for year `2018`, also catching `ValueError` for
  tiles absent from the 2018 flight.
- Both download loops use `skip_if_exists=True` and `include_provisional=False`.

**Output:** NEON's nested directory tree under `data/refl/` and `data/chm/`,
containing `*_reflectance.h5` and `*_CHM.tif` tiles.

**Required input:** keep all components of `All_NEON_TOS_Plot_Centroids_V11`
(`.shp`, `.shx`, `.dbf`, `.prj`, `.cpg`) together in `data/`.

---

## 2. `NEON_TOS_Vegetation_Structure_data_wrangler.py`

Converts NEON TOS vegetation structure data into per-stem geolocated records
filtered to the tallest live stem per individual and top genera.

Part 1 — coordinates:
- Loads `DP1.10098.001` (vegetation structure), `RELEASE-2024`, for `NEON_SITE`
  (default `ORNL`).
- Takes `vst_mappingandtagging`, drops rows with an empty `pointID`, and builds
  `points = namedLocation + "." + pointID`.
- Queries the NEON locations API once per unique point (with a 1 s delay) to
  retrieve reference UTM easting/northing and coordinate/elevation
  uncertainties, dropping points not found in the database.
- Computes `adjEasting` and `adjNorthing` from `stemDistance` and `stemAzimuth`.

Part 2 — stem heights and genus filtering:
- Loads `vst_apparentindividual`, keeps the latest survey event per
  `individualID`, filters to `plantStatus == "Live"` and `height > 0`, and
  retains the tallest stem per `individualID`.
- Inner-joins the live stem table onto the mapped coordinates on
  `individualID`.
- Extracts `genus` as the first word of `scientificName`, keeps the top 15
  most abundant genera (`top_amount = 15`), writes the CSV, and saves a
  map-view scatter plot.

**Output:**
- `data/veg_structure_data_by_genus_<SITE>.csv`
- `data/tree_genus_map_<SITE>.png` — map-view scatter colored by genus

---

## 3. `eda_analysis.py`

Performs a multi-site exploratory data analysis audit, generates diagnostic
figures, and exports a cleaned pooled CSV.

- Reads `NEON_SITES` (falling back to `NEON_SITE` or `ORNL,GRSM,MLBS`) and
  sets output paths using `<SITES>` joined by `_`.
- Loads each site's `data/veg_structure_data_by_genus_<SITE>.csv` in the CRS
  read from the site's first matching CHM GeoTIFF (`*_<SITE>_*_CHM.tif`),
  assigns 1 km tile coordinates, and samples CHM height at each tree's
  `adjEasting`/`adjNorthing`.
- Flags `retained_canopy` where `chm_height` is present and
  `height >= chm_height - height_tolerance` (`height_tolerance = 5.0` m).
- Reads matching 2018 reflectance HDF5 tiles (`*_reflectance.h5` under `2018`),
  masks bad spectral bands (water-absorption windows from HDF5 attributes plus
  the last 10 bands), scales spectra if needed, drops no-data/non-finite
  spectra, and intersects `common_good_wl` across tiles/sites.
- Prints a multi-site audit summary and writes five figures into
  `data/eda_figures_<SITES>/`:
  - `fig1_height_vs_chm.png` — field stem height vs. LiDAR CHM height
  - `fig2_taxonomic_distribution.png` — genus counts and top 15 species
  - `fig3_mean_spectral_signatures.png` — L2-normalized mean reflectance (±1 SD) for top 5 genera
  - `fig4_chm_by_genus.png` — LiDAR CHM height distribution across genera with ≥5 samples
  - `fig5_pca_exploration.png` — PCA explained variance and PC1 vs. PC2 scatter
- Exports `data/clean_multimodal_dataset_<SITES>.csv` containing metadata and
  retained spectral bands.

---

## 4. `multi_site_classification.py`

Extracts multi-site canopy spectra and LiDAR CHM features and evaluates three
classifiers across spatial cross-validation, held-out plot(s), and cross-site
LOSO splits.

- Reads `NEON_SITES` (falling back to `NEON_SITE` or `ORNL,GRSM,MLBS`) and
  processes each site's `veg_structure_data_by_genus_<SITE>.csv`, 2018 CHM
  GeoTIFFs, and 2018 reflectance HDF5 tiles via `aop_h5refl2xarray()`.
- Applies the same `5.0` m CHM canopy retention filter (`height >= chm_height - 5.0`),
  extracts nearest-pixel spectra (`np.argmin` on `x` and `y`), drops
  no-data/non-finite samples across `good_wavelengths`, and retains bands valid
  across all processed sites (`common_good_bands`).
- Filters the pooled dataset to genera with at least `min_samples = 5` valid
  samples, then applies per-sample L2 normalization (`normalize(..., norm="l2", axis=1)`)
  to spectral features.
- Reserves a held-out spatial plot (`plotID`) from `HELD_OUT_PLOT` if set, or
  via `GroupShuffleSplit(test_size=0.15, random_state=20)` grouped by `plotID`.
- Within `build_fused_features()`, fits `StandardScaler` on spectra, fits
  `PCA(n_components=5, random_state=20)` strictly on the training split/fold,
  fits a separate `StandardScaler` on `chm_height`, and concatenates the PCA
  components with scaled CHM height (avoiding data leakage across splits).
- Evaluates three models (`Random Forest` with 200 balanced trees, `RBF SVM`
  with `C=10, gamma=0.1, probability=True`, and `Neural Network` MLP `(32, 16)`
  with `max_iter=1000`) across:
  1. Up to 5-fold `GroupKFold` grouped by `plotID` on the development set.
  2. Held-out spatial plot(s) trained on the development set.
  3. `LeaveOneGroupOut` (LOSO) across `site_ID` when at least 2 sites are
     present.

**Output:** `data/NEON_<SITES>_Genus_Multimodal_Results.csv` — per-genus
precision, recall, F1, support, and pairwise OvO ROC AUC alongside macro/weighted
averages and overall/mean accuracy and macro OvO ROC AUC rows across all splits.

### Known quirk inherited from the NEON tutorial

In `aop_h5refl2xarray`, `refl_array` is reversed along axis 0 (`refl_array[::-1, :, :]`)
with ascending `y_coordsT` built from `y_min` to `y_max`. Verify spatial
orientation and pixel alignment against georeferenced layers when testing new
sites or flight years.

---

## Dependencies

Install the required Python packages in your active environment:

```bash
python -m pip install numpy pandas geopandas rasterio h5py xarray scikit-learn neonutilities matplotlib seaborn requests
```

Run `Run_v2.py` from the repository root so relative paths under `data/` resolve
consistently.