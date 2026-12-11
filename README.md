# Individual tree genus classification using hyperspectral and LiDAR NEON data
Neon AOP & TOS Data Prep Guide: https://www.neonscience.org/resources/learning-hub/tutorials/refl-classification-pyxarray

This project explores machine learning for forest genus classification across multi-site data from the National Ecological Observatory Network (NEON). Field-observed tree stems from NEON's Terrestrial Observation System (TOS) are combined with hyperspectral reflectance imagery and Canopy Height Model (CHM) LiDAR products from the Airborne Observation Platform (AOP) to characterize upper-canopy trees.

The workflow spatially matches geolocated field stems to 1 km AOP tiles, filters understory/sub-canopy stems against the LiDAR CHM, runs exploratory data analysis (EDA), extracts L2-normalized spectral features fused with standardized LiDAR height via principal component analysis (PCA), and benchmarks Random Forest, RBF SVM, and neural network (MLP) classifiers. Model generalization is evaluated across spatially grouped cross-validation (`GroupKFold` by `plotID`), held-out spatial plot(s), and cross-site leave-one-site-out (`LeaveOneGroupOut` / LOSO) validation. Data extraction and preparation methodologies were adapted from the following studies.

### Literature:
https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002700

https://www.sciencedirect.com/science/article/pii/S0034425722003704

## Quick Start

### 1. Install dependencies

Clone or download this repository, open a terminal in the repository's root directory, and install the required Python packages:

```bash
pip install numpy pandas geopandas rasterio h5py xarray scikit-learn neonutilities matplotlib seaborn requests
```

### 2. Launch the pipeline

From the repository's root directory, run:

```bash
python Run_v2.py
```

When prompted:

- **NEON Site IDs:** Enter one or more valid terrestrial NEON site IDs separated by commas (e.g., `ORNL,GRSM,MLBS`). Press Enter to use `ORNL,GRSM,MLBS` by default. Supported sites are listed in `NEON_terrestrial_site_IDs.txt`.
- **NEON API Token:** Enter your API token, available through your user account at [neonscience.org](https://www.neonscience.org/). Your token is saved locally to `data/neon_token.txt` and reused in subsequent runs.

The pipeline iterates through target sites to download missing AOP reflectance and CHM tiles and wrangle vegetation structure data, then runs pooled multi-site EDA and classification across the selected sites.

### 3. Using existing AOP imagery (optional)

If you already have NEON reflectance and canopy height model (CHM) tiles from 2018, place them in the following directories:

```text
data/
├── refl/
│   └── 2018/
│       └── NEON_D07_ORNL_DP3_744000_3983000_reflectance.h5
└── chm/
    └── 2018/
        └── NEON_D07_ORNL_DP3_744000_3983000_CHM.tif
```

The filenames above are an example using the ORNL observation tower tile.

`Run_v2.py` scans for matching 2018 reflectance and CHM tile pairs by site ID, automatically skipping the download step for any target site that already has local 2018 tile pairs.

- Reflectance and CHM tiles must have matching site IDs and tile coordinates under a `2018` directory path.
- Multiple sites can be included in `data/refl/` and `data/chm/`, and per-site vegetation CSVs (`data/veg_structure_data_by_genus_<SITE>.csv`) are skipped if already present.
- An API token is still required when vegetation structure CSVs need to be generated from NEON TOS data and the locations API.

### 4. View results

Outputs are saved to the `data/` directory (and site-tagged subdirectories for EDA figures):

| Output | Description |
|---|---|
| `veg_structure_data_by_genus_<SITE>.csv` | Geolocated canopy stem inventory for each site |
| `tree_genus_map_<SITE>.png` | Spatial distribution map of top tree genera per site |
| `eda_figures_<SITES>/` | Multi-site EDA plots (CHM height agreement, taxonomic counts, L2 spectra, CHM by genus, PCA) |
| `clean_multimodal_dataset_<SITES>.csv` | Filtered multi-site metadata and spectral band table from EDA |
| `NEON_<SITES>_Genus_Multimodal_Results.csv` | Classification metrics across `GroupKFold`, held-out plot(s), and LOSO splits |

### Important Notes

- The pipeline uses 2018 NEON AOP imagery (`DP3.30006.001` and `DP3.30015.001`) and `RELEASE-2024` TOS vegetation structure data (`DP1.10098.001`).
- The `All_NEON_TOS_Plot_Centroids_V11` shapefile and its supporting files must remain in `data/`.
- Classification filters the pooled dataset to genera with at least 5 valid samples across the selected sites (`min_samples = 5`).
- Optional environment variables such as `HELD_OUT_PLOT` (to specify a held-out `plotID`) can be set before running `multi_site_classification.py` or `Run_v2.py`.
- Downloaded hyperspectral imagery and the saved API token can require substantial disk space and are typically excluded from Git.

For a detailed description of each processing stage, see [SCRIPTS.md](SCRIPTS.md).