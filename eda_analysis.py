import os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import h5py
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA

# Configuration
sites_env = os.environ.get("NEON_SITES", os.environ.get("NEON_SITE", "ORNL,GRSM,MLBS"))
SITES = [s.strip() for s in sites_env.split(",") if s.strip()]
site_tag = "_".join(SITES)

out_dir = Path(f"data/eda_figures_{site_tag}")
out_dir.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

def load_aop_tile(h5_filename):
    with h5py.File(h5_filename, "r") as hdf5_file:
        sitename = list(hdf5_file.keys())[0]
        h5_refl = hdf5_file[sitename]["Reflectance"]
        refl_ds = h5_refl["Reflectance_Data"]
        refl_arr = refl_ds[()].astype("float32")[::-1, :, :]

        wavelengths = h5_refl["Metadata"]["Spectral_Data"]["Wavelength"][:]
        wqi_arr = h5_refl["Metadata"]["Ancillary_Imagery"]["Weather_Quality_Indicator"][()][::-1, :, :]

        no_data = float(refl_ds.attrs["Data_Ignore_Value"])
        scale_factor = float(refl_ds.attrs["Scale_Factor"])
        bw1 = h5_refl.attrs["Band_Window_1_Nanometers"]
        bw2 = h5_refl.attrs["Band_Window_2_Nanometers"]

        map_info = str(h5_refl["Metadata"]["Coordinate_System"]["Map_Info"][()]).split(",")
        px_w, px_h = float(map_info[5]), float(map_info[6])
        x_min, y_max = int(float(map_info[3])), int(float(map_info[4]))
        x_max = int(x_min + refl_arr.shape[1] * px_w)
        y_min = int(y_max - refl_arr.shape[0] * px_h)

        x_coords = np.linspace(x_min, x_max, num=refl_arr.shape[1]).astype(float)
        y_coords = np.linspace(y_min, y_max, num=refl_arr.shape[0]).astype(float)

        good_wl = np.ones_like(wavelengths, dtype=bool)
        for bw in [bw1, bw2]:
            good_wl[(wavelengths >= bw[0]) & (wavelengths <= bw[1])] = False
        good_wl[-10:] = False

    return refl_arr, wqi_arr, x_coords, y_coords, wavelengths, good_wl, no_data, scale_factor

height_tolerance = 5.0
all_trees_records = []
spectra_list = []
meta_list = []
nodata_dropped = 0
common_good_wl = None
ref_wavelengths = None

for site_ID in SITES:
    chm_files = sorted(Path("./data/chm").rglob(f"*_{site_ID}_*_CHM.tif"))
    veg_csv = Path(f"data/veg_structure_data_by_genus_{site_ID}.csv")
    if not chm_files or not veg_csv.exists():
        print(f"WARNING: Missing CHM or CSV for {site_ID} — skipping in EDA.")
        continue

    with rasterio.open(chm_files[0]) as src:
        site_crs = src.crs.to_string()

    trees_df = pd.read_csv(veg_csv)
    trees_gdf = gpd.GeoDataFrame(
        trees_df,
        geometry=gpd.points_from_xy(trees_df["adjEasting"], trees_df["adjNorthing"]),
        crs=site_crs,
    )
    trees_gdf["site_ID"] = site_ID
    trees_gdf["pixel_easting"] = trees_gdf.geometry.x
    trees_gdf["pixel_northing"] = trees_gdf.geometry.y
    trees_gdf["height"] = pd.to_numeric(trees_gdf["height"], errors="coerce")
    trees_gdf = trees_gdf[
        np.isfinite(trees_gdf["pixel_easting"]) & np.isfinite(trees_gdf["pixel_northing"])
    ].copy()
    trees_gdf["species"] = trees_gdf["scientificName"].str.split().str[:2].str.join(" ")

    refl_folder = Path("data/refl")
    h5_files_2018 = sorted(
        [f for f in refl_folder.rglob("*_reflectance.h5") if "2018" in f.parts and f"_{site_ID}_" in f.name]
    )
    if not h5_files_2018:
        continue

    tile_files_df = pd.DataFrame(
        [{"tile_easting": int(f.name.split("_")[-3]), "tile_northing": int(f.name.split("_")[-2]), "file": f} for f in h5_files_2018]
    )

    trees_gdf["tile_easting"] = (np.floor(trees_gdf["pixel_easting"] / 1000) * 1000).astype(int)
    trees_gdf["tile_northing"] = (np.floor(trees_gdf["pixel_northing"] / 1000) * 1000).astype(int)

    tree_tiles = (
        trees_gdf[["tile_easting", "tile_northing"]]
        .drop_duplicates()
        .merge(tile_files_df, on=["tile_easting", "tile_northing"], how="inner")
    )

    trees_gdf["chm_height"] = np.nan
    for _, tile in tree_tiles.iterrows():
        e, n = int(tile["tile_easting"]), int(tile["tile_northing"])
        matches = [p for p in chm_files if p.name.endswith(f"_{e}_{n}_CHM.tif")]
        if len(matches) != 1:
            continue
        mask = (trees_gdf["tile_easting"] == e) & (trees_gdf["tile_northing"] == n)
        with rasterio.open(matches[0]) as src:
            for idx, tree in trees_gdf.loc[mask].iterrows():
                val = next(src.sample([(tree.geometry.x, tree.geometry.y)], masked=True))[0]
                if not np.ma.is_masked(val) and np.isfinite(val):
                    trees_gdf.at[idx, "chm_height"] = float(val)

    trees_gdf["retained_canopy"] = trees_gdf["chm_height"].notna() & (
        trees_gdf["height"] >= trees_gdf["chm_height"] - height_tolerance
    )
    all_trees_records.append(trees_gdf[["site_ID", "height", "chm_height", "retained_canopy"]])

    canopy_trees = trees_gdf[trees_gdf["retained_canopy"]].copy()

    for _, tile in tree_tiles.iterrows():
        subset = canopy_trees[
            (canopy_trees["tile_easting"] == tile["tile_easting"])
            & (canopy_trees["tile_northing"] == tile["tile_northing"])
        ]
        if subset.empty:
            continue

        try:
            refl_arr, wqi_arr, x_c, y_c, wavelengths, good_wl, no_data, scale_factor = load_aop_tile(tile["file"])
        except OSError as err:
            print(f"WARNING: Skipping corrupted/truncated HDF5 tile {tile['file']} ({err})")
            continue
        if ref_wavelengths is None:
            ref_wavelengths = wavelengths
            common_good_wl = good_wl.copy()
        else:
            common_good_wl = common_good_wl & good_wl

        for _, tree in subset.iterrows():
            col = np.argmin(np.abs(x_c - tree["pixel_easting"]))
            row = np.argmin(np.abs(y_c - tree["pixel_northing"]))
            raw_spec = refl_arr[row, col, :]

            if np.any(np.isclose(raw_spec[good_wl], no_data)) or np.any(~np.isfinite(raw_spec[good_wl])):
                nodata_dropped += 1
                continue

            scaled_spec = raw_spec / scale_factor if np.nanmax(raw_spec[good_wl]) > 2.0 else raw_spec
            spectra_list.append(scaled_spec)
            meta_list.append(
                {
                    "site_ID": site_ID,
                    "individualID": tree["individualID"],
                    "plotID": tree["plotID"],
                    "genus": tree["genus"],
                    "species": tree["species"],
                    "height": tree["height"],
                    "chm_height": tree["chm_height"],
                    "wqi_flag": int(wqi_arr[row, col, 0]),
                }
            )

if not spectra_list:
    raise SystemExit("ERROR: No valid spectra extracted for EDA.")

all_trees_df = pd.concat(all_trees_records, ignore_index=True)
X_all = np.asarray(spectra_list)[:, common_good_wl]
clean_wl = ref_wavelengths[common_good_wl]
meta_df = pd.DataFrame(meta_list)

print(f"=== MULTI-SITE EDA AUDIT SUMMARY ({site_tag}) ===")
print(f"Initial trees across sites: {len(all_trees_df):.1f}")
print(f"Retained after {height_tolerance:.1f} m CHM filter: {all_trees_df['retained_canopy'].sum():.1f}")
print(f"Dropped due to No-Data (-9999.0) reflectance: {nodata_dropped:.1f}")
print(f"Final clean tree samples: {len(meta_df):.1f}")
print(f"Common usable spectral bands: {X_all.shape[1]:.1f} / {len(ref_wavelengths):.1f}")
print(f"Unique plots represented: {meta_df['plotID'].nunique():.1f}")
print("\nSamples per site:")
print(meta_df["site_ID"].value_counts())

# --- FIGURE 1: Field Height vs. LiDAR CHM Agreement ---
valid_h = all_trees_df.dropna(subset=["height", "chm_height"])
fig, ax = plt.subplots(figsize=(7.5, 6.0))
sns.scatterplot(
    data=valid_h,
    x="chm_height",
    y="height",
    hue="retained_canopy",
    style="site_ID",
    palette={True: "#1b9e77", False: "#d95f02"},
    alpha=0.7,
    ax=ax,
)
max_val = max(valid_h["chm_height"].max(), valid_h["height"].max()) + 2.0
ax.plot([0, max_val], [0, max_val], "k--", lw=1.2, label="1:1 Line")
ax.plot([0, max_val], [-height_tolerance, max_val - height_tolerance], "r:", lw=1.5, label=f"Cutoff (CHM - {height_tolerance:.1f} m)")
ax.set_title(f"{site_tag}: Field Stem Height vs. LiDAR CHM Height")
ax.set_xlabel("LiDAR Canopy Height Model (m)")
ax.set_ylabel("Field-Measured Stem Height (m)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(out_dir / "fig1_height_vs_chm.png", dpi=300)
plt.close()

# --- FIGURE 2: Genus vs. Species Class Imbalance ---
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
genus_counts = meta_df["genus"].value_counts()
sns.barplot(x=genus_counts.values, y=genus_counts.index, ax=axes[0], color="#2b8cbe")
axes[0].set_title(f"{site_tag}: Sample Count by Genus (n={len(genus_counts):.0f})")
axes[0].set_xlabel("Number of Canopy Trees")
axes[0].set_ylabel("Genus")

species_counts = meta_df["species"].value_counts().head(15)
sns.barplot(x=species_counts.values, y=species_counts.index, ax=axes[1], color="#31a354")
axes[1].set_title(f"{site_tag}: Top 15 Species (Total={meta_df['species'].nunique():.0f})")
axes[1].set_xlabel("Number of Canopy Trees")
axes[1].set_ylabel("Species")

plt.tight_layout()
plt.savefig(out_dir / "fig2_taxonomic_distribution.png", dpi=300)
plt.close()

# --- FIGURE 3: Mean L2-Normalized Spectral Signatures (+/- 1 SD) ---
X_norm = normalize(X_all, norm="l2", axis=1)
top5_genera = genus_counts.head(5).index.tolist()
fig, ax = plt.subplots(figsize=(10.0, 5.5))
palette = sns.color_palette("Set2", n_colors=len(top5_genera))

plot_wl = ref_wavelengths.copy()
plot_refl = np.full((len(meta_df), len(ref_wavelengths)), np.nan)
plot_refl[:, common_good_wl] = X_norm

for color, g in zip(palette, top5_genera):
    idx = (meta_df["genus"] == g).values
    mean_curve = np.nanmean(plot_refl[idx], axis=0)
    std_curve = np.nanstd(plot_refl[idx], axis=0)
    ax.plot(plot_wl, mean_curve, label=f"{g} (n={idx.sum():.0f})", color=color, lw=1.8)
    ax.fill_between(plot_wl, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.18)
    ax.axvspan(1340, 1445, color="gray", alpha=0.15, label="Water Absorption Windows")

ax.axvspan(1790, 1955, color="gray", alpha=0.15)
ax.set_title(f"{site_tag}: Mean L2-Normalized Reflectance (±1 SD) by Top 5 Genera")
ax.set_xlabel("Wavelength (nm)")
ax.set_ylabel("L2-Normalized Reflectance")
ax.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig(out_dir / "fig3_mean_spectral_signatures.png", dpi=300)
plt.close()


#--- FIGURE 4: LiDAR Canopy Height Distribution by Genus ---

valid_chm_meta = meta_df[meta_df["genus"].isin(genus_counts[genus_counts >= 5].index)].dropna(subset=["chm_height"])
order = valid_chm_meta.groupby("genus")["chm_height"].median().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(9.5, 5.5))
sns.boxplot(data=valid_chm_meta, x="chm_height", y="genus", hue="genus", order=order, palette="viridis", legend=False, ax=ax)
ax.set_title(f"{site_tag}: LiDAR CHM Height Distribution Across Retained Genera")
ax.set_xlabel("Canopy Height Model Elevation (m)")
ax.set_ylabel("Genus")
plt.tight_layout()
plt.savefig(out_dir / "fig4_chm_by_genus.png", dpi=300)
plt.close()

#--- FIGURE 5: PCA Plot & 2D Feature Space ---

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_norm)
pca = PCA(n_components=10, random_state=20)
X_pca = pca.fit_transform(X_scaled)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))
pcs = np.arange(1, 11)
cum_var = np.cumsum(pca.explained_variance_ratio_) * 100.0
axes[0].bar(pcs, pca.explained_variance_ratio_ * 100.0, alpha=0.7, label="Individual PC")
axes[0].plot(pcs, cum_var, "ro-", label="Cumulative Variance")
axes[0].axvline(5.0, color="k", linestyle="--", label="Selected Cutoff (5 PCs)")
axes[0].set_title("PCA Explained Variance (L2-Normalized Bands)")
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Explained Variance (%)")
axes[0].set_xticks(pcs)
axes[0].legend()
pca_df = pd.DataFrame({"PC1": X_pca[:, 0], "PC2": X_pca[:, 1], "genus": meta_df["genus"]})
sns.scatterplot(data=pca_df[pca_df["genus"].isin(top5_genera)], x="PC1", y="PC2", hue="genus", palette="Set2", alpha=0.8, ax=axes[1])
axes[1].set_title(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%) vs. PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
plt.tight_layout()
plt.savefig(out_dir / "fig5_pca_exploration.png", dpi=300)
plt.close()
clean_band_cols = [f"band_{wl:.1f}nm" for wl in clean_wl]
export_df = pd.concat([meta_df.reset_index(drop=True), pd.DataFrame(X_all, columns=clean_band_cols)], axis=1)
export_df.to_csv(f"data/clean_multimodal_dataset_{site_tag}.csv", index=False)
print(f"\nSaved EDA figures to {out_dir} and dataset to data/clean_multimodal_dataset_{site_tag}.csv")