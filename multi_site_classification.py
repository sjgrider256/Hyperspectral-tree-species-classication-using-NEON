import os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import h5py
import xarray as xr

from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# Configure sites via environment variable (comma-separated) or default list
sites_env = os.environ.get("NEON_SITES", os.environ.get("NEON_SITE", "ORNL,GRSM,MLBS"))
SITES = [s.strip() for s in sites_env.split(",") if s.strip()]
site_tag = "_".join(SITES)
print(f"Running multi-site classification for: {SITES}")


def aop_h5refl2xarray(h5_filename):
    with h5py.File(h5_filename, "r") as hdf5_file:
        print("Reading in", h5_filename)
        sitename = list(hdf5_file.keys())[0]
        h5_refl_group = hdf5_file[sitename]["Reflectance"]
        refl_dataset = h5_refl_group["Reflectance_Data"]
        refl_array = refl_dataset[()].astype("float32")

        refl_arrayT = refl_array[::-1, :, :]
        refl_shape = refl_arrayT.shape
        wavelengths = h5_refl_group["Metadata"]["Spectral_Data"]["Wavelength"][:]
        fwhm = h5_refl_group["Metadata"]["Spectral_Data"]["FWHM"][:]

        wqi_array = h5_refl_group["Metadata"]["Ancillary_Imagery"]["Weather_Quality_Indicator"][()]
        wqi_arrayT = wqi_array[::-1, :, :]

        metadata = {
            "shape": refl_shape,
            "no_data_value": float(refl_dataset.attrs["Data_Ignore_Value"]),
            "scale_factor": float(refl_dataset.attrs["Scale_Factor"]),
            "bad_band_window1": h5_refl_group.attrs["Band_Window_1_Nanometers"],
            "bad_band_window2": h5_refl_group.attrs["Band_Window_2_Nanometers"],
            "projection": h5_refl_group["Metadata"]["Coordinate_System"]["Proj4"][()].decode("utf-8"),
            "spatial_ref": h5_refl_group["Metadata"]["Coordinate_System"]["Coordinate_System_String"][()].decode("utf-8"),
            "EPSG": int(h5_refl_group["Metadata"]["Coordinate_System"]["EPSG Code"][()]),
        }

        map_info = str(h5_refl_group["Metadata"]["Coordinate_System"]["Map_Info"][()]).split(",")
        pixel_width = float(map_info[5])
        pixel_height = float(map_info[6])
        x_min = int(float(map_info[3]))
        y_max = int(float(map_info[4]))
        x_max = int(x_min + (refl_shape[1] * pixel_width))
        y_min = int(y_max - (refl_shape[0] * pixel_height))

        x_coords = np.linspace(x_min, x_max, num=refl_shape[1]).astype(float)
        y_coordsT = np.linspace(y_min, y_max, num=refl_shape[0]).astype(float)

        good_wavelengths = np.ones_like(wavelengths)
        for bad_window in [metadata["bad_band_window1"], metadata["bad_band_window2"]]:
            bad_indices = np.where((wavelengths >= bad_window[0]) & (wavelengths <= bad_window[1]))[0]
            good_wavelengths[bad_indices] = 0
        good_wavelengths[-10:] = 0

        refl_xrT = xr.DataArray(
            refl_arrayT,
            dims=["y", "x", "wavelengths"],
            name="reflectance",
            coords={
                "y": ("y", y_coordsT),
                "x": ("x", x_coords),
                "wavelengths": ("wavelengths", wavelengths),
                "fwhm": ("wavelengths", fwhm),
                "good_wavelengths": ("wavelengths", good_wavelengths),
            },
        )

        wqi_xrT = xr.DataArray(
            wqi_arrayT,
            dims=["y", "x", "wqi_channel"],
            name="weather_quality_indicator",
            coords={
                "y": ("y", y_coordsT),
                "x": ("x", x_coords),
                "wqi_channel": ("wqi_channel", [0, 1, 2]),
            },
        )

        dsT = xr.Dataset({"reflectance": refl_xrT, "weather_quality_indicator": wqi_xrT})
        for key, value in metadata.items():
            if key not in ["shape", "extent", "ext_dict"]:
                dsT.attrs[key] = value

        return dsT


def build_fused_features(X_spec_tr, X_spec_va, X_chm_tr, X_chm_va, n_components=5):
    """Fit scalers and PCA strictly on training fold/split, then fuse spectral PCs and CHM."""
    spec_scaler = StandardScaler()
    X_spec_tr_scaled = spec_scaler.fit_transform(X_spec_tr)
    X_spec_va_scaled = spec_scaler.transform(X_spec_va)

    max_pcs = min(n_components, X_spec_tr_scaled.shape[0], X_spec_tr_scaled.shape[1])
    pca = PCA(n_components=max_pcs, random_state=20)
    X_tr_pca = pca.fit_transform(X_spec_tr_scaled)
    X_va_pca = pca.transform(X_spec_va_scaled)

    chm_scaler = StandardScaler()
    X_chm_tr_scaled = chm_scaler.fit_transform(X_chm_tr)
    X_chm_va_scaled = chm_scaler.transform(X_chm_va)

    return np.hstack([X_tr_pca, X_chm_tr_scaled]), np.hstack([X_va_pca, X_chm_va_scaled]), pca


def safe_macro_ovo_auc(y_true, prob, classes):
    """Compute macro OvO ROC AUC across classes present in y_true."""
    present_mask = np.isin(classes, np.unique(y_true))
    if np.sum(present_mask) < 2:
        return np.nan
    present_idx = np.where(present_mask)[0]
    present_classes = classes[present_idx]
    prob_present = prob[:, present_idx]
    row_sums = prob_present.sum(axis=1, keepdims=True)
    prob_present = np.where(
        row_sums > 0,
        prob_present / np.maximum(row_sums, 1e-12),
        1.0 / len(present_classes),
    )
    try:
        return roc_auc_score(y_true, prob_present, multi_class="ovo", average="macro", labels=present_classes)
    except ValueError:
        return np.nan


def make_models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=20),
        "RBF SVM": SVC(kernel="rbf", C=10, gamma=0.1, class_weight="balanced", probability=True, random_state=20),
        "Neural Network": MLPClassifier(hidden_layer_sizes=(32, 16), activation="relu", max_iter=1000, random_state=20),
    }


def evaluate_predictions(split_label, model_name, model, X_te_fused, y_te):
    """Evaluate a fitted model on a test/validation split and return structured result rows."""
    pred = model.predict(X_te_fused)
    prob = model.predict_proba(X_te_fused)
    acc = float(accuracy_score(y_te, pred))
    macro_auc = safe_macro_ovo_auc(y_te, prob, model.classes_)
    report = classification_report(y_te, pred, labels=model.classes_, output_dict=True, zero_division=0)

    rows = []
    for i, genus in enumerate(model.classes_):
        if np.sum(y_te == genus) == 0:
            continue
        pair_aucs = []
        for other in np.unique(y_te):
            if genus == other:
                continue
            mask = np.isin(y_te, [genus, other])
            if np.unique(y_te[mask]).size < 2:
                continue
            pair_aucs.append(roc_auc_score(y_te[mask] == genus, prob[mask, i]))

        metrics = report[genus]
        rows.append(
            {
                "Split": split_label,
                "Model": model_name,
                "Genus": genus,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1-score"],
                "Weighted_F1": np.nan,
                "Support": int(metrics["support"]),
                "ROC AUC (OvO)": float(np.mean(pair_aucs)) if pair_aucs else np.nan,
                "Accuracy": np.nan,
            }
        )

    for avg_key in ["macro avg", "weighted avg"]:
        metrics = report[avg_key]
        rows.append(
            {
                "Split": split_label,
                "Model": model_name,
                "Genus": avg_key,
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1-score"],
                "Weighted_F1": np.nan,
                "Support": int(metrics["support"]),
                "ROC AUC (OvO)": np.nan,
                "Accuracy": np.nan,
            }
        )

    rows.append(
        {
            "Split": split_label,
            "Model": model_name,
            "Genus": "Overall",
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": report["macro avg"]["f1-score"],
            "Weighted_F1": report["weighted avg"]["f1-score"],
            "Support": int(len(y_te)),
            "ROC AUC (OvO)": macro_auc,
            "Accuracy": acc,
        }
    )
    return rows, acc, macro_auc, report


all_spectra = []
all_metadata = []
common_good_bands = None
height_tolerance = 5.0

for site_ID in SITES:
    print(f"\n=== Processing Site: {site_ID} ===")
    veg_csv = Path(f"data/veg_structure_data_by_genus_{site_ID}.csv")
    if not veg_csv.exists():
        print(f"WARNING: Missing {veg_csv} — skipping {site_ID}.")
        continue

    chm_files = sorted(Path("./data/chm").rglob(f"*_{site_ID}_*_CHM.tif"))
    if not chm_files:
        print(f"WARNING: No CHM tiles for {site_ID} under data/chm — skipping {site_ID}.")
        continue

    with rasterio.open(chm_files[0]) as src:
        site_crs = src.crs.to_string()

    trees_df = pd.read_csv(veg_csv)
    trees_gdf = gpd.GeoDataFrame(
        trees_df,
        geometry=gpd.points_from_xy(trees_df["adjEasting"], trees_df["adjNorthing"]),
        crs=site_crs,
    )
    trees_gdf["pixel_easting"] = trees_gdf.geometry.x
    trees_gdf["pixel_northing"] = trees_gdf.geometry.y
    trees_gdf["height"] = pd.to_numeric(trees_gdf["height"], errors="coerce")
    trees_gdf = trees_gdf[
        np.isfinite(trees_gdf["pixel_easting"]) & np.isfinite(trees_gdf["pixel_northing"])
    ].copy()

    refl_folder = Path("data/refl")
    h5_files_2018 = sorted(
        [file for file in refl_folder.rglob("*_reflectance.h5") if "2018" in file.parts and f"_{site_ID}_" in file.name]
    )
    if not h5_files_2018:
        print(f"WARNING: No 2018 reflectance tiles for {site_ID} — skipping {site_ID}.")
        continue

    tile_files_df = pd.DataFrame(
        [{"tile_easting": int(file.name.split("_")[-3]), "tile_northing": int(file.name.split("_")[-2]), "file": file} for file in h5_files_2018]
    )

    trees_gdf["tile_easting"] = (np.floor(trees_gdf["pixel_easting"] / 1000) * 1000).astype(int)
    trees_gdf["tile_northing"] = (np.floor(trees_gdf["pixel_northing"] / 1000) * 1000).astype(int)

    tree_tiles = (
        trees_gdf[["tile_easting", "tile_northing"]]
        .drop_duplicates()
        .sort_values(["tile_easting", "tile_northing"])
        .reset_index(drop=True)
    )
    tree_tile_files = tree_tiles.merge(tile_files_df, on=["tile_easting", "tile_northing"], how="inner")

    trees_gdf["chm_height"] = np.nan
    for _, tile in tree_tile_files.iterrows():
        e, n = int(tile["tile_easting"]), int(tile["tile_northing"])
        matches = [p for p in chm_files if p.name.endswith(f"_{e}_{n}_CHM.tif")]
        if len(matches) != 1:
            continue
        mask = (trees_gdf["tile_easting"] == e) & (trees_gdf["tile_northing"] == n)
        with rasterio.open(matches[0]) as src:
            for idx, tree in trees_gdf.loc[mask].iterrows():
                value = next(src.sample([(tree.geometry.x, tree.geometry.y)], masked=True))[0]
                if not np.ma.is_masked(value) and np.isfinite(value):
                    trees_gdf.at[idx, "chm_height"] = float(value)

    trees_gdf = trees_gdf[
        trees_gdf["chm_height"].notna()
        & (trees_gdf["height"] >= trees_gdf["chm_height"] - height_tolerance)
    ].copy()
    print(f"{site_ID} retained canopy stems with valid CHM: {len(trees_gdf):.1f}")

    site_extracted = 0
    for _, tile in tree_tile_files.iterrows():
        targets_inside = trees_gdf[
            (trees_gdf["tile_easting"] == tile["tile_easting"])
            & (trees_gdf["tile_northing"] == tile["tile_northing"])
        ]
        if targets_inside.empty:
            continue

        try:
            ds_tile = aop_h5refl2xarray(tile["file"])
        except OSError as err:
            print(f"WARNING: Skipping corrupted/truncated HDF5 tile {tile['file']} ({err})")
            continue

        neon_tile = ds_tile["reflectance"]
        no_data_val = ds_tile.attrs["no_data_value"]
        good_bands_mask = neon_tile.coords["good_wavelengths"].values == 1

        if common_good_bands is None:
            common_good_bands = good_bands_mask.copy()
        else:
            common_good_bands = common_good_bands & good_bands_mask

        x_coords = neon_tile.x.values
        y_coords = neon_tile.y.values

        for _, tree in targets_inside.iterrows():
            col = np.argmin(np.abs(x_coords - tree["pixel_easting"]))
            row = np.argmin(np.abs(y_coords - tree["pixel_northing"]))
            spectrum = neon_tile.isel(y=row, x=col).values

            if np.any(np.isclose(spectrum[good_bands_mask], no_data_val)) or np.any(
                ~np.isfinite(spectrum[good_bands_mask])
            ):
                continue

            plot_val = tree["plotID"] if "plotID" in tree and pd.notna(tree["plotID"]) else f"{site_ID}_unknown_plot"
            all_spectra.append(spectrum)
            all_metadata.append(
                {
                    "site_ID": site_ID,
                    "plotID": str(plot_val),
                    "individualID": tree["individualID"],
                    "genus": tree["genus"],
                    "scientificName": tree["scientificName"],
                    "height": tree["height"],
                    "chm_height": tree["chm_height"],
                }
            )
            site_extracted += 1

    print(f"{site_ID} valid spectra extracted: {site_extracted:.1f}")

if not all_spectra:
    raise SystemExit("ERROR: No valid tree spectra extracted across any specified site.")

spectra = np.asarray(all_spectra)
pixel_metadata = pd.DataFrame(all_metadata)

# Keep only bands valid across all sites
X_spec = spectra[:, common_good_bands]
X_chm = pixel_metadata[["chm_height"]].to_numpy()
y = pixel_metadata["genus"].to_numpy()
plot_groups = pixel_metadata["plotID"].to_numpy()
site_groups = pixel_metadata["site_ID"].to_numpy()

# Filter rare genera across the pooled dataset
min_samples = 5
genus_counts = pd.Series(y).value_counts()
valid_genera = genus_counts[genus_counts >= min_samples].index
keep = np.isin(y, valid_genera)
X_spec = X_spec[keep]
X_chm = X_chm[keep]
y = y[keep]
plot_groups = plot_groups[keep]
site_groups = site_groups[keep]

print(f"\n=== Pooled Dataset Summary ({len(y):.1f} Trees across {len(np.unique(site_groups)):.1f} Sites, {len(np.unique(plot_groups)):.1f} Plots) ===")
print(pd.crosstab(y, site_groups))

# 1. Apply L2 Brightness Normalization per tree spectrum to remove cross-site illumination shifts
X_spec_norm = normalize(X_spec, norm="l2", axis=1)

# 2. Reserve a completely unseen spatial plot (plotID) for final held-out evaluation
held_out_plot_env = os.environ.get("HELD_OUT_PLOT", "").strip()
unique_plots = np.unique(plot_groups)

if held_out_plot_env:
    if held_out_plot_env not in unique_plots:
        raise SystemExit(f"ERROR: Specified HELD_OUT_PLOT '{held_out_plot_env}' not found in dataset.")
    held_out_plot = held_out_plot_env
    test_mask = plot_groups == held_out_plot
    dev_mask = ~test_mask
else:
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=20)
    dev_idx, test_idx = next(gss.split(X_spec_norm, y, groups=plot_groups))
    dev_mask = np.zeros(len(y), dtype=bool)
    test_mask = np.zeros(len(y), dtype=bool)
    dev_mask[dev_idx] = True
    test_mask[test_idx] = True
    held_out_plot = ", ".join(sorted(np.unique(plot_groups[test_mask]).tolist()))

X_spec_dev, X_spec_test = X_spec_norm[dev_mask], X_spec_norm[test_mask]
X_chm_dev, X_chm_test = X_chm[dev_mask], X_chm[test_mask]
y_dev, y_test = y[dev_mask], y[test_mask]
plots_dev, plots_test = plot_groups[dev_mask], plot_groups[test_mask]
sites_dev, sites_test = site_groups[dev_mask], site_groups[test_mask]

print(f"\nHeld-out spatial plot(s) excluded from model development: {held_out_plot}")
print(
    f"Development set: {len(y_dev)} trees across {len(np.unique(plots_dev))} plots | "
    f"Held-out test set: {len(y_test)} trees across {len(np.unique(plots_test))} plot(s)"
)

n_splits = min(5, len(np.unique(plots_dev)))
if n_splits < 2:
    raise SystemExit("ERROR: Need at least 2 distinct plotIDs in development set for GroupKFold.")

gkf = GroupKFold(n_splits=n_splits)
results = []

for name in make_models().keys():
    # --- A. Within-Region Spatial CV: GroupKFold grouped by plotID ---
    fold_accs = []
    fold_aucs = []
    fold_macro_f1s = []
    fold_weighted_f1s = []

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(X_spec_dev, y_dev, groups=plots_dev), start=1):
        X_tr_fused, X_va_fused, pca_fold = build_fused_features(
            X_spec_dev[tr_idx], X_spec_dev[va_idx], X_chm_dev[tr_idx], X_chm_dev[va_idx], n_components=5
        )
        if fold_idx == 1 and name == "Random Forest":
            for i, variance in enumerate(pca_fold.explained_variance_ratio_, start=1):
                print(f"Fold 1 Train PC{i}: {variance * 100:.1f}%")
            print(
                f"Fold 1 Train spectral explained variance ({X_tr_fused.shape[1] - 1} PCs): "
                f"{pca_fold.explained_variance_ratio_.sum() * 100:.1f}%"
            )

        fold_model = make_models()[name]
        fold_model.fit(X_tr_fused, y_dev[tr_idx])
        va_pred = fold_model.predict(X_va_fused)
        va_prob = fold_model.predict_proba(X_va_fused)

        fold_accs.append(accuracy_score(y_dev[va_idx], va_pred))
        fold_aucs.append(safe_macro_ovo_auc(y_dev[va_idx], va_prob, fold_model.classes_))
        rep_fold = classification_report(y_dev[va_idx], va_pred, output_dict=True, zero_division=0)
        fold_macro_f1s.append(rep_fold["macro avg"]["f1-score"])
        fold_weighted_f1s.append(rep_fold["weighted avg"]["f1-score"])

    mean_cv_acc = float(np.mean(fold_accs))
    mean_cv_auc = float(np.nanmean(fold_aucs)) if not np.all(np.isnan(fold_aucs)) else np.nan
    mean_cv_macro_f1 = float(np.mean(fold_macro_f1s))
    mean_cv_weighted_f1 = float(np.mean(fold_weighted_f1s))

    print(f"\n--- {name} | {n_splits}-Fold GroupKFold (by plotID) ---")
    print(
        f"Mean CV Accuracy: {mean_cv_acc * 100:.2f}% | Mean CV Macro F1: {mean_cv_macro_f1:.4f} | "
        f"Mean CV Macro OvO AUC: {mean_cv_auc * 100:.2f}%"
    )

    results.append(
        {
            "Split": f"GroupKFold_{n_splits}fold_by_plotID",
            "Model": name,
            "Genus": "CV_Mean",
            "Precision": np.nan,
            "Recall": np.nan,
            "F1": mean_cv_macro_f1,
            "Weighted_F1": mean_cv_weighted_f1,
            "Support": int(len(y_dev)),
            "ROC AUC (OvO)": mean_cv_auc,
            "Accuracy": mean_cv_acc,
        }
    )

    # --- B. Held-Out Spatial Plot Evaluation (trained on development plots only) ---
    X_dev_fused, X_test_fused, _ = build_fused_features(
        X_spec_dev, X_spec_test, X_chm_dev, X_chm_test, n_components=5
    )
    final_model = make_models()[name]
    final_model.fit(X_dev_fused, y_dev)

    held_out_split_label = f"HeldOutPlot({held_out_plot})"
    test_rows, test_acc, test_auc, _ = evaluate_predictions(
        held_out_split_label, name, final_model, X_test_fused, y_test
    )
    results.extend(test_rows)

    print(f"--- {name} | Held-Out Spatial Plot(s): {held_out_plot} ---")
    print(f"Held-Out Accuracy: {test_acc * 100:.2f}% | Held-Out Macro OvO ROC AUC: {test_auc * 100:.2f}%")
    print(classification_report(y_test, final_model.predict(X_test_fused), zero_division=0, digits=2))

    # --- C. Cross-Site Transferability: Leave-One-Site-Out (LOSO) across pooled sites ---
    if len(np.unique(site_groups)) >= 2:
        logo = LeaveOneGroupOut()
        loso_accs = []
        loso_aucs = []
        loso_macro_f1s = []
        loso_weighted_f1s = []

        for tr_s_idx, te_s_idx in logo.split(X_spec_norm, y, groups=site_groups):
            held_out_site = str(site_groups[te_s_idx][0])
            X_s_tr, X_s_te, _ = build_fused_features(
                X_spec_norm[tr_s_idx], X_spec_norm[te_s_idx], X_chm[tr_s_idx], X_chm[te_s_idx], n_components=5
            )
            loso_model = make_models()[name]
            loso_model.fit(X_s_tr, y[tr_s_idx])

            site_split_label = f"LOSO_TestSite({held_out_site})"
            s_rows, s_acc, s_auc, s_rep = evaluate_predictions(
                site_split_label, name, loso_model, X_s_te, y[te_s_idx]
            )
            results.extend(s_rows)

            loso_accs.append(s_acc)
            loso_aucs.append(s_auc)
            loso_macro_f1s.append(s_rep["macro avg"]["f1-score"])
            loso_weighted_f1s.append(s_rep["weighted avg"]["f1-score"])

            print(
                f"--- {name} | LOSO Unseen Site: {held_out_site} (n={len(te_s_idx)}) --- "
                f"Acc: {s_acc * 100:.2f}% | Macro F1: {s_rep['macro avg']['f1-score']:.4f} | "
                f"Macro OvO AUC: {s_auc * 100:.2f}%"
            )

        mean_loso_acc = float(np.mean(loso_accs))
        mean_loso_auc = float(np.nanmean(loso_aucs)) if not np.all(np.isnan(loso_aucs)) else np.nan
        mean_loso_macro_f1 = float(np.mean(loso_macro_f1s))
        mean_loso_weighted_f1 = float(np.mean(loso_weighted_f1s))

        results.append(
            {
                "Split": "LOSO_Mean_Across_Sites",
                "Model": name,
                "Genus": "LOSO_Mean",
                "Precision": np.nan,
                "Recall": np.nan,
                "F1": mean_loso_macro_f1,
                "Weighted_F1": mean_loso_weighted_f1,
                "Support": int(len(y)),
                "ROC AUC (OvO)": mean_loso_auc,
                "Accuracy": mean_loso_acc,
            }
        )

results_df = pd.DataFrame(results)
os.makedirs("data", exist_ok=True)
output_csv = f"data/NEON_{site_tag}_Genus_Multimodal_Results.csv"
results_df.to_csv(output_csv, index=False, float_format="%.4f")
print("\nSaved:", output_csv)
