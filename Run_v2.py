import os
import subprocess
import sys
from pathlib import Path

DOWNLOAD_SCRIPT = "download_neon_reflectance_data_and_chm_tilesv2.py"
WRANGLE_SCRIPT = "NEON_TOS_Vegetation_Structure_data_wrangler.py"
EDA_SCRIPT = "eda_analysis.py"
CLASSIFY_SCRIPT = "multi_site_classification.py"

valid_sites = set(open("NEON_terrestrial_site_IDs.txt").read().split())

refl_sites = {
    p.name.split("_")[2]
    for p in Path("data/refl").rglob("NEON_*_reflectance.h5")
    if "2018" in p.parts
}
chm_sites = {
    p.name.split("_")[2]
    for p in Path("data/chm").rglob("NEON_*_CHM.tif")
    if "2018" in p.parts
}
detected_sites = sorted(refl_sites & chm_sites)

raw_input = input("Enter NEON site IDs comma-separated [ORNL,GRSM,MLBS]: ").strip().upper()
target_sites = [s.strip() for s in (raw_input or "ORNL,GRSM,MLBS").split(",") if s.strip()]

invalid = [s for s in target_sites if s not in valid_sites]
if invalid:
    sys.exit(f"ERROR: Invalid NEON site ID(s): {', '.join(invalid)}")

token_file = "data/neon_token.txt"
if os.path.exists(token_file):
    token = open(token_file).read().strip()
else:
    token = input("Enter NEON API token: ").strip()
    if token:
        os.makedirs("data", exist_ok=True)
        open(token_file, "w").write(token)

if not token:
    sys.exit("ERROR: NEON API token is required.")

os.environ["NEON_TOKEN"] = token

# Step 1 & 2: Download first, then wrangle per site
for site_ID in target_sites:
    os.environ["NEON_SITE"] = site_ID

    if site_ID in detected_sites:
        print(f"[{site_ID}] AOP tiles already downloaded — skipping download.")
    else:
        print(f"\n===== {DOWNLOAD_SCRIPT} ({site_ID}) =====")
        if subprocess.run([sys.executable, DOWNLOAD_SCRIPT]).returncode != 0:
            sys.exit(f"ERROR: {DOWNLOAD_SCRIPT} failed on {site_ID}.")

    veg_csv = Path(f"data/veg_structure_data_by_genus_{site_ID}.csv")
    if veg_csv.exists():
        print(f"[{site_ID}] Vegetation CSV already exists — skipping wrangle.")
    else:
        print(f"\n===== {WRANGLE_SCRIPT} ({site_ID}) =====")
        if subprocess.run([sys.executable, WRANGLE_SCRIPT]).returncode != 0:
            sys.exit(f"ERROR: {WRANGLE_SCRIPT} failed on {site_ID}.")

# Step 3 & 4: Run pooled EDA and classification
os.environ["NEON_SITES"] = ",".join(target_sites)
site_tag = "_".join(target_sites)

print(f"\n===== {EDA_SCRIPT} ({os.environ['NEON_SITES']}) =====")
if subprocess.run([sys.executable, EDA_SCRIPT]).returncode != 0:
    sys.exit(f"ERROR: {EDA_SCRIPT} failed.")

print(f"\n===== {CLASSIFY_SCRIPT} ({os.environ['NEON_SITES']}) =====")
if subprocess.run([sys.executable, CLASSIFY_SCRIPT]).returncode != 0:
    sys.exit(f"ERROR: {CLASSIFY_SCRIPT} failed.")

print(f"\nDone! Results saved to: data/NEON_{site_tag}_Genus_Multimodal_Results.csv")
