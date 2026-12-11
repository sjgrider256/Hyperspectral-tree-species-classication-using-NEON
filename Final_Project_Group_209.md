# Mapping Forest Canopy Genus Distribution Using Multimodal Hyperspectral Classification, LiDAR Structure, and PCA

**Team Members:** Stephen Grider, Kyra Sanchez, Ezenna Chukwujioke

**Project Group:** Term Project 209

### Team Member Contributions

* **Stephen Grider:** *\[Insert specific tasks: e.g., Automated multi-site AOP/TOS pipeline orchestration (`New_Run.py`, `new_download.py`), spatial data wrangling and polar-to-UTM geolocation (`NEON_TOS_Vegetation_Structure_data_wrangler.py`), multimodal feature fusion, and spatial/cross-site classifier evaluation (`multi_site_classification.py`)\]*

* **Kyra Sanchez:** *\[Insert specific tasks: e.g., Exploratory data analysis (`eda_analysis.py`), LiDAR canopy height filtering validation, spectral signature and structural niche visualizations, and ecological interpretation\]*

* **Ezenna Chukwujioke:** *\[Insert specific tasks: e.g., Hyperspectral preprocessing and atmospheric band masking, dimensionality reduction via Principal Component Analysis (PCA), model hyperparameter configuration, and comparative statistical metrics analysis\]*

---

## 1. Problem Statement & Motivation

Human societies depend directly on healthy forest ecosystems for clean water filtration, timber and non-timber forest products, carbon sequestration, biodiversity preservation, and regional climate regulation. At the same time, temperate forest ecosystems across North America are undergoing rapid structural and compositional shifts driven by anthropogenic land-use change, climate warming, altered precipitation regimes, invasive plant encroachment, native and exotic forest pests, and silvicultural management. Detecting, quantifying, and forecasting these ecological transitions requires monitoring systems capable of measuring forest canopy composition accurately, repeatably, and across broad spatial extents.

Historically, forest ecology and resource management have relied upon ground-based field inventories, in which trained botanists and foresters establish permanent sample plots, measure stem diameters and heights, and identify individual trees taxonomically. While ground inventories provide gold-standard taxonomic and biometric precision, they are extraordinarily expensive, physically demanding, and time-consuming to execute. Consequently, field plots typically sample less than a fraction of a percent of any managed landscape or conservation reserve, leaving vast spatial gaps between surveyed stands where species composition, invasive spread, or canopy mortality must be interpolated coarsely.

Advances in airborne remote sensing—particularly imaging spectroscopy (hyperspectral imagery) and Light Detection and Ranging (LiDAR)—offer a compelling pathway to bridge the scale gap between localized field plots and landscape-wide ecological mapping. Imaging spectrometers measure narrow, contiguous bands of solar radiation reflected from leaf surfaces across the visible, near-infrared (NIR), and short-wave infrared (SWIR) regions, capturing subtle differences in foliar pigments (chlorophylls, carotenoids, anthocyanins), leaf cellular structure, canopy water content, and dry-matter biochemistry (lignin and cellulose). Simultaneously, airborne LiDAR pulses penetrate canopy gaps to reconstruct three-dimensional vertical forest structure, distinguishing tall emergent overstory trees from mid-canopy sub-dominants and low-stature understory shrubs.

In this study, we investigate whether supervised machine-learning models trained on co-registered field and airborne observations from the **National Ecological Observatory Network (NEON)** can accurately classify forest canopy tree genera across multiple ecologically distinct sites in the Appalachian region: **Oak Ridge National Laboratory (ORNL)** in Tennessee, **Great Smoky Mountains National Park (GRSM)** straddling Tennessee and North Carolina, and **Mountain Lake Biological Station (MLBS)** in Virginia. Specifically, we formulate a multimodal classification framework that fuses $\ell_2$-normalized hyperspectral Principal Components with standardized LiDAR Canopy Height Model (CHM) elevations, and we rigorously evaluate three distinct model families—**Random Forest**, **Radial Basis Function Support Vector Machine (RBF SVM)**, and a **Multi-Layer Perceptron (MLP) Neural Network**—under a hierarchical spatial and cross-site validation protocol designed to eliminate spatial autocorrelation leakage.

---

## 2. Data Sources & Automated Multi-Site Extraction Pipeline

### 2.1 NEON Data Systems

To link ground-truth taxonomic observations with co-registered airborne remote sensing measurements across multiple sites, we integrated three standardized, open-access NEON data products:

1. **Terrestrial Observation System (TOS) Vegetation Structure (`DP1.10098.001`, RELEASE-2024):** Field-based woody vegetation surveys organized into two relational tables: `vst_mappingandtagging` (recording individual tree identifiers `individualID`, plot identifiers `plotID`, scientific taxonomy `scientificName`, reference point identifiers `pointID`, radial distance `stemDistance`, and compass azimuth `stemAzimuth`) and `vst_apparentindividual` (recording survey dates, plant vitality `plantStatus`, growth form, stem diameter, and field-measured stem height `height`).

2. **Airborne Observation Platform (AOP) Imaging Spectroscopy (`DP3.30006.001`, 2018 Flight Campaign):** Orthorectified surface directional reflectance mosaics delivered as $1000\text{ m} \times 1000\text{ m}$ UTM HDF5 tiles at $1.0\text{ m}$ spatial resolution. Each pixel contains 426 contiguous spectral bands spanning $\sim 380\text{ nm}$ to $2510\text{ nm}$ at approximately $5\text{ nm}$ spectral sampling intervals, accompanied by wavelength metadata, bad-band atmospheric window definitions, scale factors (`10,000.0`), and no-data flags (`-9999.0`).

3. **AOP LiDAR Canopy Height Model (`DP3.30015.001`, 2018 Flight Campaign):** Discrete-return airborne LiDAR derived raster GeoTIFF tiles aligned on the exact same $1000\text{ m} \times 1000\text{ m}$ UTM grid at $1.0\text{ m}$ spatial resolution, representing the vertical height (in meters) of the upper vegetation canopy surface above the bare-earth digital terrain model.

### Temporal Alignment Limitation (TOS Survey Release vs. 2018 AOP Imagery)
One notable limitation of the assembled multimodal dataset is a potential temporal offset between the ground-truth Terrestrial Observation System (TOS) field measurements retrieved from NEON `RELEASE-2024` using each individual tree's most recent survey record and the Airborne Observation Platform (AOP) hyperspectral reflectance and LiDAR Canopy Height Model (CHM) tiles acquired during the 2018 flight campaign. Over a multi-year interval between airborne acquisition and ground surveys, vertical tree growth can cause a stem's later field-measured height to exceed its 2018 canopy height, allowing fast-growing sub-canopy trees that were shaded in 2018 to pass the $\text{Height}_{\text{field}} \ge \text{CHM}_{2018} - 5.0\text{ m}$ canopy-visibility filter. Additionally, intermediate canopy disturbances or climate shift can alter the structural and spectral data between the 2018 airborne pixel and the TOS field record. While our 5.0 m height-agreement filter removes severely suppressed understory stems, future iterations of this pipeline could tighten temporal alignment by filtering `vst_apparentindividual` records to survey events collected closest to the 2018 AOP flight window where sample size permits.

### 2.2 Pipeline Architecture & Spatial Geolocation

To ensure full reproducibility and scalability across combinations of NEON terrestrial sites, we setup a four-stage Python orchestration pipeline (`Run.py`). When invoked with target site codes (`ORNL,GRSM,MLBS`), the orchestrator checks for existing local artifacts, retrieves missing data products, executes taxonomic and spatial wrangling per site, runs multi-site exploratory audits, and executes pooled spatial classification.

In Stage 1 (`download.py`), the pipeline loads NEON's master spatial shapefile of TOS plot centroids, filters records to the target NEON site, floors easting and northing coordinates to $1000\text{ m}$ tile origins, and queries the `neonutilities` (`by_tile_aop`) API to download matching 2018 reflectance and CHM tiles.

In Stage 2 (`NEON_TOS_Vegetation_Structure_data_wrangler.py`), raw TOS survey tables are converted into clean, geolocated canopy stem records. Because NEON field crews map individual trees via polar coordinates relative to surveyed plot monuments (`namedLocation` + `pointID`), the script queries the NEON Locations REST API to obtain exact UTM Easting, UTM Northing, and coordinate uncertainty values for every reference point. Polar offsets (`stemDistance` $d$ in meters and `stemAzimuth` $\theta$ in degrees clockwise from true north) are then transformed into exact stem UTM coordinates:

$$
\text{adjEasting} = \text{Easting}_{\text{ref}} + d \sin\left(\frac{\pi \theta}{180}\right)
$$

$$
\text{adjNorthing} = \text{Northing}_{\text{ref}} + d \cos\left(\frac{\pi \theta}{180}\right)
$$

Because multi-stemmed trees and multi-year re-surveys appear as multiple rows per `individualID` in `vst_apparentindividual`, we grouped observations by their individual ID, retained the most recent survey event, filtered strictly to living stems, and selected the tallest living stem to represent each tree's upper crown height.

### 2.3 Taxonomic Granularity Adaptation (Species to Genus)

In our initial project proposal, we planned to classify individual trees at the **species** level. However, pooling geolocated canopy trees across ORNL, GRSM, and MLBS revealed 35 distinct species exhibiting extreme long-tail abundance imbalance: while *Quercus rubra* ($n = 167$), *Acer rubrum* ($n = 161$), and *Quercus alba* ($n = 160$) were well represented, over half of the species had fewer than 10 canopy observations across all three sites combined, making spatially grouped cross-validation impossible for rare species.

To balance this, we aggregated taxonomic labels from species to **genus**. Grouping at the genus level consolidates the 35 species into **22 genera** (19 of which meet our minimum pooled sample threshold of $n \ge 5$), capturing major physiological and structural differences (e.g., needleleaf *Pinus* and *Picea* vs. ring-porous broadleaf *Quercus*) while providing sufficient sample support across field plots.

---

## 3. Quality Control & Exploratory Data Analysis (EDA)

### 3.1 Canopy Visibility Filtering via LiDAR CHM

A fundamental physical constraint of passive airborne imaging spectroscopy is that solar radiation interacts primarily with the sunlit upper layer of the forest canopy. Sub-canopy and understory trees growing beneath dominant overstory crowns are shadowed or completely occluded from the airborne spectrometer. Including occluded understory stems in a supervised training set would pair ground-level species labels with the spectral reflectance of whichever overstory tree crown happens to sit overhead, impacting decision boundaries.

To isolate overstory canopy trees observable by the AOP sensor, `eda_analysis.py` and `multi_site_classification.py` co-register every geolocated stem against its corresponding $1.0\text{ m}$ LiDAR CHM raster. Stems are retained only if a valid, finite CHM pixel exists at their UTM coordinate and their field-measured stem height falls within a $5.0\text{ m}$ vertical tolerance of the local LiDAR canopy top:

$$
\text{Height}_{\text{field}} \ge \text{CHM}_{\text{LiDAR}} - 5.0\text{ m}
$$

This $5.0\text{ m}$ buffer accounts for minor vertical growth differences, crown-apex offset relative to stem base coordinates, and LiDAR terrain/canopy model measurement uncertainty while decisively removing suppressed understory stems.

>![Joint scatter plot of field-measured stem height (`height`) against co-located $1.0\text{ m}$ LiDAR Canopy Height Model (`chm_height`) elevation across ORNL, GRSM, and MLBS. Retained canopy stems (green, satisfying $\text{Height}_{\text{field}} \ge \text{CHM}_{\text{LiDAR}} - 5.0\text{ m}$) cluster tightly along the 1:1 line across canopy heights ranging from $1\text{ m}$ to $40\text{ m}$, whereas suppressed understory stems (orange, falling more than $5.0\text{ m}$ below the upper canopy surface) are systematically excluded.](data/eda_figures_ORNL_GRSM_MLBS/fig1_height_vs_chm.png)


### 3.2 Multi-Site Sample Audit & Taxonomic Class Imbalance

Following LiDAR canopy filtering, removal of pixels containing no-data reflectance flags (`-9999.0`) or non-finite values, and filtering to genera with at least $n = 5$ pooled observations, the final clean dataset consists of **$N = 1,125$ canopy trees** across **19 genera** and **82 distinct NEON field plots (`plotID`)**:

* **ORNL (Oak Ridge National Laboratory, TN):** $479$ canopy trees ($42.6\%$ of pooled dataset), dominated by *Quercus* ($n = 117$), *Liriodendron* ($n = 75$), *Pinus* ($n = 74$), *Acer* ($n = 48$), *Elaeagnus* ($n = 42$), and *Nyssa* ($n = 35$).

* **GRSM (Great Smoky Mountains National Park, TN/NC):** $75$ canopy trees ($6.7\%$ of pooled dataset), representing high-elevation and montane Appalachian stands including *Picea* ($n = 26$), *Acer* ($n = 15$), *Abies* ($n = 9$), *Betula* ($n = 8$), and *Quercus* ($n = 7$).

* **MLBS (Mountain Lake Biological Station, VA):** $571$ canopy trees ($50.8\%$ of pooled dataset), heavily dominated by *Quercus* ($n = 327$, primarily *Q. rubra* and *Q. alba*) and *Acer* ($n = 106$), alongside *Amelanchier* ($n = 27$), *Pinus* ($n = 22$), and *Fagus* ($n = 19$).

> **\[INSERT FIGURE 2 HERE: `fig2_taxonomic_distribution.jpg` — Sample Count by Genus and Top 15 Species\]**
>
> *Figure 2 Caption:* Taxonomic frequency distributions across the pooled multi-site canopy dataset, contrasting genus-level counts ($22$ total genera, left) with species-level counts ($35$ total species, right). The pronounced Pareto/long-tail imbalance—where *Quercus* ($n = 451$) accounts for $40.1\%$ of all canopy trees while rare genera contain fewer than 15 stems—directly motivates both genus-level aggregation and inverse-frequency class weighting (`class_weight="balanced"`).

### 3.3 Hyperspectral Band Masking & $\ell_2$ Brightness Normalization

Raw NEON imaging spectroscopy cubes contain 426 spectral bands, but strong atmospheric water vapor absorption around $1400\text{ nm}$ and $1900\text{ nm}$ completely attenuates solar irradiance, producing erratic noise spikes. Using each HDF5 tile's embedded metadata (`Band_Window_1_Nanometers` $\approx 1340\text{--}1445\text{ nm}$ and `Band_Window_2_Nanometers` $\approx 1790\text{--}1955\text{ nm}$), we masked both water absorption windows, discarded the final 10 noisy SWIR detector bands ($> 2460\text{ nm}$), and intersected valid band masks across all flight tiles, retaining **362 clean, contiguous spectral bands**.

In multi-site airborne campaigns, raw surface reflectance amplitude varies substantially due to differences in solar zenith angle, atmospheric haze, terrain slope/aspect, and within-crown self-shading. Two trees of the same genus—one on a sunlit south-facing slope at ORNL and another partially shaded at MLBS—exhibit nearly identical spectral curve shapes scaled by different multiplicative brightness factors. To achieve illumination invariance across sites and flight lines, each tree's 362-band reflectance spectrum $\mathbf{x}_i \in \mathbb{R}^{362}$ was projected onto the unit hypersphere via per-sample $\ell_2$ normalization:

$$
\tilde{\mathbf{x}}_i = \frac{\mathbf{x}_i}{\Vert{}\mathbf{x}_i\Vert{}_2} = \frac{\mathbf{x}_i}{\sqrt{\sum_{b=1}^{362} x_{i,b}^2}}
$$

> **\[INSERT FIGURE 3 HERE: `fig3_mean_spectral_signatures.jpg` — Mean L2-Normalized Reflectance (**$\pm 1\text{ SD}$**) by Top 5 Genera\]**
>
> *Figure 3 Caption:* Mean $\ell_2$-normalized surface reflectance spectra ($\pm 1$ standard deviation shaded envelopes) across the 362 clean wavelengths for the five most abundant canopy genera (*Quercus*, *Acer*, *Pinus*, *Liriodendron*, and *Nyssa*), with masked atmospheric water absorption regions indicated in gray. Needleleaf *Pinus* exhibits lower NIR plateau reflectance ($750\text{--}1150\text{ nm}$) and elevated green/SWIR reflectance relative to broadleaf deciduous taxa, whereas broadleaf genera show subtler inter-generic separation in the red-edge and NIR transitions.

### 3.4 Structural Niche Separation via LiDAR CHM

Because broadleaf deciduous genera (*Quercus*, *Acer*, *Liriodendron*, *Nyssa*) exhibit overlapping foliar reflectance envelopes in Figure 3, incorporating three-dimensional structural information from LiDAR provides vital orthogonal separability.

> **\[INSERT FIGURE 4 HERE: `fig4_chm_by_genus.jpg` — LiDAR CHM Height Distribution Across Retained Genera\]**
>
> *Figure 4 Caption:* Box-and-whisker distributions of $1.0\text{ m}$ LiDAR Canopy Height Model (CHM) elevation across all 19 retained genera ($n \ge 5$), ordered by median canopy height. Clear vertical niche stratification is evident: fast-growing cove and bottomland emergents (*Liriodendron*, median $\sim 29\text{ m}$; *Carya*, median $\sim 26\text{ m}$) occupy the upper canopy tier, mid-elevation and montane conifers/hardwoods (*Betula*, *Abies*, *Picea*) cluster between $12\text{ m}$ and $14\text{ m}$, and woody shrubs/small trees (*Diospyros*, *Elaeagnus*) sit below $3\text{ m}$.

### 3.5 Spectral Dimensionality Reduction via Principal Component Analysis

With 362 narrowband reflectance features and $N = 1,125$ total trees, training nonlinear classifiers directly on raw spectral bands risks severe collinearity and overfitting. Principal Component Analysis (PCA) resolves multicollinearity by projecting standardized $\ell_2$-normalized spectra onto orthogonal eigenvectors of the sample covariance matrix ordered by explained variance.

> **\[INSERT FIGURE 5 HERE: `fig5_pca_exploration.jpg` — PCA Explained Variance Scree Plot and PC1 vs. PC2 Projection\]**
>
> *Figure 5 Caption:* Scree plot of individual and cumulative variance explained across the first 10 Principal Components of standardized $\ell_2$-normalized spectra (left) alongside the 2-D projection of the top 5 genera onto PC1 ($65.9\%$ variance) and PC2 ($15.4\%$ variance) (right). The first 5 PCs capture $>96\%$ of total spectral variance (with negligible marginal gain beyond PC5), and the PC1–PC2 subspace reveals clear separation of needleleaf *Pinus* in negative PC2 coordinates.

---

## 4. Methodology: Multimodal Feature Fusion & Spatial Validation

### 4.1 Leakage-Free Preprocessing & Multimodal Feature Vector Construction

A common pitfall in remote sensing machine learning is fitting standardization or PCA transformations on the entire dataset prior to cross-validation, allowing test-set variance statistics to leak into training representations. In `multi_site_classification.py`, we encapsulated all feature transformations inside a strict fold-isolated helper function (`build_fused_features`) fit **only on the training partition** of each split:

1. **Spectral Standardization & PCA Projection:** Given $\ell_2$-normalized training spectra $\tilde{\mathbf{X}}_{\text{spec, train}}$, features are centered and scaled to unit variance (`StandardScaler`), and a 5-component PCA transformation (`PCA(n_components=5, random_state=20)`) is fit on the training matrix and applied to both training and validation/test sets, yielding $\mathbf{Z}_{\text{PCA}} \in \mathbb{R}^{n \times 5}$.

2. **Independent Structural Standardization:** Co-located LiDAR canopy height values $\mathbf{x}_{\text{CHM, train}} \in \mathbb{R}^{n \times 1}$ are standardized separately using a training-fit `StandardScaler` so that canopy height has zero mean and unit variance, preventing any single spectral component from dominating distance-based kernels purely due to physical units (meters vs. unitless PCA scores).

3. **Multimodal Feature Concatenation:** The 5 spectral principal components and 1 standardized structural feature are horizontally concatenated into a unified **6-dimensional multimodal predictor vector** per tree:

$$
\mathbf{z}_i = \left[\text{PC}_{i,1},\; \text{PC}_{i,2},\; \text{PC}_{i,3},\; \text{PC}_{i,4},\; \text{PC}_{i,5},\; z_{\text{CHM}, i}\right]^\top \in \mathbb{R}^6
$$

### 4.2 Supervised Classifier Formulations & Hyperparameters

We evaluated three supervised classification algorithms representing complementary inductive biases (tree-based partitioning, kernel margin maximization, and smooth neural function approximation):

1. **Random Forest Classifier:** An ensemble of $B = 200$ unpruned CART decision trees (`n_estimators=200`, `random_state=20`) trained on bootstrap samples with random feature subsampling at each split. To counteract the severe dominance of *Quercus* ($n = 451$) over minority genera, we enabled inverse-frequency class weighting (`class_weight="balanced"`), weighting each sample of class $c$ inversely proportional to its training frequency $N / (C \cdot N_c)$.

2. **Radial Basis Function Support Vector Machine (RBF SVM):** A maximum-margin kernel classifier mapping $\mathbf{z}_i \in \mathbb{R}^6$ into an infinite-dimensional Hilbert space via the Gaussian RBF kernel $K(\mathbf{z}_i, \mathbf{z}_j) = \exp(-\gamma \Vert{}\mathbf{z}_i - \mathbf{z}_j\Vert{}_2^2)$, configured with regularization penalty $C = 10$, kernel bandwidth $\gamma = 0.1$, inverse-frequency class weights (`class_weight="balanced"`), and Platt sigmoid probability calibration (`probability=True`) to enable multiclass ROC AUC evaluation.

3. **Multi-Layer Perceptron (MLP) Neural Network:** A feedforward neural network (`MLPClassifier`) with two hidden layers containing 32 and 16 neurons (`hidden_layer_sizes=(32, 16)`), Rectified Linear Unit (ReLU) activations $f(u) = \max(0, u)$, Adam stochastic gradient optimization, and `max_iter=1000`. *(Methodological Note: While our initial proposal suggested a 2-D Convolutional Neural Network, 2-D convolutions require gridded spatial image patches around segmented crowns; because our pipeline extracts point-sampled spectra at geolocated stem coordinates, a tabular 2-layer MLP provides the appropriate neural architecture for 6-dimensional multimodal feature vectors.)*

### 4.3 Three-Tier Spatial & Cross-Site Validation Design

In ecological remote sensing, trees situated within the same NEON field plot (`plotID`, typically $20\text{ m} \times 20\text{ m}$ or $40\text{ m} \times 40\text{ m}$) experience nearly identical micro-climate, soil chemistry, slope aspect, and airborne flight-line geometry. Evaluating classifiers with a standard random `train_test_split` distributes neighboring trees from the same plot across training and test sets, enabling models to memorize local plot signatures rather than learning generalizable genus traits.

To enforce strict spatial independence and test generalization across geographic scales, we implemented a three-tier evaluation architecture:

* **Tier 1 — Held-Out Spatial Plot Split (`GroupShuffleSplit` by `plotID`):** Prior to any model fitting or hyperparameter evaluation, $15\%$ of all field plots (**13 complete NEON plots** comprising **$n = 188$ canopy trees**) were sequestered as a completely unseen spatial test set, leaving **$n = 937$ trees across 69 plots** for model development.

* **Tier 2 — Within-Region Spatially Grouped Cross-Validation (`5-Fold GroupKFold` by `plotID`):** Across the 69 development plots ($n = 937$), models were evaluated using 5-fold cross-validation grouped strictly by `plotID`. Every tree within a given plot was assigned to the exact same fold, ensuring zero intra-plot spatial leakage between training and validation partitions.

* **Tier 3 — Cross-Site Transferability Stress Test (`LeaveOneGroupOut` by `site_ID`):** Across the full $N = 1,125$ pooled dataset, each model was iteratively trained on two NEON sites and evaluated zero-shot on the completely withheld third site (`ORNL`, `GRSM`, or `MLBS`) to quantify geographic domain shift across distinct Appalachian sub-regions.

---

## 5. Experimental Results & Comparative Analysis

### 5.1 Quantitative Performance Across All Evaluation Regimes

Across all splits and models, we evaluated classification performance using four complementary metrics: **Overall Accuracy** (micro-averaged recall), **Macro F1 Score** (unweighted arithmetic mean of per-genus F1 scores, penalizing failure on minority taxa), **Weighted F1 Score** (support-weighted F1 across classes), and **Macro One-vs-One (OvO) ROC AUC** (evaluating threshold-independent pairwise class separability across all genera present in the evaluation split).

**Table 1: Multi-Site Multimodal Classification Performance Across Spatial & Cross-Site Validation Regimes**

| Validation Regime | Classifier | Overall Accuracy | Macro F1 | Weighted F1 | Macro OvO ROC AUC | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| **Tier 2: 5-Fold `GroupKFold` (`plotID`)** *(Dev Set,* $n = 937$*, 69 Plots)* | **Neural Network (MLP)** | **48.66%** | **0.2052** | **0.4648** | 0.7676 | 
|  | **RBF SVM** | 42.79% | 0.1184 | 0.3545 | 0.6336 | 
|  | **Random Forest** | 40.66% | 0.1886 | 0.4090 | **0.7722** | 
| **Tier 1: Held-Out Spatial Plots** *(Unseen Test Set,* $n = 188$*, 13 Plots)* | **Neural Network (MLP)** | **62.77%** | **0.2101** | **0.6335** | 0.8198 | 
|  | **Random Forest** | 46.81% | 0.2098 | 0.5260 | **0.8793** | 
|  | **RBF SVM** | 39.89% | 0.1187 | 0.3794 | 0.7241 | 
| **Tier 3: Leave-One-Site-Out (`LOSO`)** *(Mean Across 3 Sites,* $N = 1,125$*)* | **RBF SVM** | **30.13%** | 0.0430 | 0.1945 | 0.5797 | 
|  | **Random Forest** | 17.00% | **0.0695** | **0.2030** | **0.7082** | 
|  | **Neural Network (MLP)** | 14.36% | 0.0594 | 0.1720 | 0.6596 | 

### 5.2 Within-Region Stand Generalization (`GroupKFold` & Held-Out Plots)

Comparing Tier 1 (held-out spatial plots) and Tier 2 (5-fold `GroupKFold` by `plotID`) reveals a consistent, informative divergence between overall classification accuracy and threshold-independent probability ranking:

1. **MLP Neural Network Leads in Overall & Weighted Accuracy:** Without inverse-frequency class weights distorting prior class probabilities, the 2-layer MLP achieves **48.66%** mean accuracy across the 5 spatial CV folds and **62.77%** accuracy (**0.6335** weighted F1) on the 13 held-out plots. By learning smooth nonlinear boundaries across the 5 spectral PCs and standardized CHM elevation, the MLP capitalizes on high-abundance overstory genera while maintaining high precision on structurally distinct taxa.

2. **Random Forest Leads in Threshold-Independent Discrimination (ROC AUC):** Despite lower overall hard-threshold accuracy (**40.66%** in `GroupKFold`, **46.81%** on held-out plots), Random Forest achieves the highest **Macro OvO ROC AUC** in every single evaluation regime (**0.7722** in `GroupKFold`, **0.8793** on held-out plots, and **0.7082** in `LOSO`). This indicates that Random Forest's ensemble probability estimates rank true genera ahead of competing genera more reliably across the entire taxonomic spectrum, even when `class_weight="balanced"` shifts decision boundaries away from majority *Quercus* trees.

3. **RBF SVM Underperforms in High-Dimensional Imbalanced Space:** With fixed hyperparameters ($C=10, \gamma=0.1$) and balanced class weights across 19 classes in a 6-D multimodal space, the RBF SVM struggles to calibrate decision boundaries for mid-frequency genera, yielding **42.79%** CV accuracy and **39.89%** held-out plot accuracy.

### 5.3 Per-Genus Classification Breakdown & Ecological Interpretation

To understand which forest genera drive model performance and where taxonomic confusion occurs, Table 2 reports per-genus Precision, Recall, F1 score, and OvO ROC AUC across the primary genera present in the 13 held-out spatial plots ($n = 188$).

**Table 2: Per-Genus Classification Metrics on Held-Out Spatial Plots (**$n = 188$**)**

| Genus | Test Support | Neural Network (MLP) Prec / Rec / F1 | Random Forest Prec / Rec / F1 | RBF SVM Prec / Rec / F1 | RF OvO ROC AUC | 
| ----- | :---: | :---: | :---: | :---: | :---: | 
| *Quercus* | 73 | 0.7108 / 0.8082 / **0.7564** | **0.9091** / 0.4110 / 0.5660 | 0.5143 / 0.7397 / 0.6067 | 0.8975 | 
| *Elaeagnus* | 34 | **0.9286** / 0.7647 / 0.8387 | 0.7778 / **1.0000** / **0.8750** | 0.0000 / 0.0000 / 0.0000 | **0.9963** | 
| *Pinus* | 19 | **0.6471** / 0.5789 / **0.6111** | 0.4286 / 0.5789 / 0.5000 | 0.3750 / **0.6316** / 0.4706 | 0.9222 | 
| *Liriodendron* | 18 | **0.8182** / 0.5000 / **0.6207** | 0.4074 / **0.6111** / 0.4889 | 0.4167 / 0.5556 / 0.4762 | 0.9173 | 
| *Acer* | 15 | **0.2500** / 0.1333 / **0.1739** | 0.1304 / **0.2000** / 0.1579 | 0.0000 / 0.0000 / 0.0000 | 0.7779 | 
| *Oxydendrum* | 10 | 0.0000 / 0.0000 / 0.0000 | **0.3333** / **0.1000** / **0.1538** | 0.0000 / 0.0000 / 0.0000 | 0.8926 | 
| *Nyssa* | 7 | 0.0000 / 0.0000 / 0.0000 | **0.1429** / **0.1429** / **0.1429** | 0.0000 / 0.0000 / 0.0000 | 0.8404 | 
| *Remaining 8 Genera* | 12 ($\le 3$ ea.) | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.0000 | 0.67–0.98 | 

Examination of Table 2 highlights four clear biophysical and statistical mechanisms:

* **Multimodal Synergy on *Elaeagnus* and *Pinus*:** Invasive autumn olive (*Elaeagnus umbellata*, $n = 34$) achieves the highest classification performance in the study (**0.8750 F1** and $100\%$ recall on Random Forest; **0.8387 F1** on MLP; **0.9963** OvO ROC AUC). Ecologically, *Elaeagnus* forms dense, low-stature thickets ($\text{CHM} < 3\text{ m}$, Figure 4) with silvery-scaled foliage that reflects strongly in visible wavelengths—allowing the fused CHM + spectral PC representation to isolate it almost perfectly. Similarly, needleleaf *Pinus* ($n = 19$) achieves **0.6111 F1** (MLP) and **0.9222** OvO ROC AUC (RF) due to its distinct NIR absorption profile (Figure 3).

* **Emergent Stature Aids *Liriodendron*:** Tulip poplar (*Liriodendron tulipifera*, $n = 18$) reaches **0.6207 F1** ($81.82\%$ precision on MLP; **0.9173** RF OvO AUC), driven by its status as the tallest emergent hardwood in Appalachian cove forests (median $\text{CHM} \approx 29\text{ m}$, Figure 4).

* **Precision–Recall Trade-Off on *Quercus* vs. Minority Hardwoods:** On *Quercus* ($n = 73$), the unweighted MLP achieves **0.7564 F1** ($80.82\%$ recall), whereas `class_weight="balanced"` causes Random Forest to become highly conservative on *Quercus* ($90.91\%$ precision, $41.10\%$ recall) in exchange for successfully recovering minority mid-canopy hardwoods (*Oxydendrum* F1 = $0.1538$, *Nyssa* F1 = $0.1429$) that receive $0.0000$ F1 under the unweighted MLP.

* **Broadleaf Spectral Overlap & Ultra-Rare Taxa:** *Acer* ($n = 15$) exhibits low F1 ($0.1739$ MLP, $0.1579$ RF) despite respectable OvO ROC AUC ($0.7779$), reflecting substantial foliar spectral and canopy-height overlap with co-occurring *Quercus* stems (Figures 3 and 4). Furthermore, the 8 ultra-rare genera with $\le 3$ stems in the held-out plots (*Amelanchier*, *Betula*, *Carya*, *Diospyros*, *Fagus*, *Juniperus*, *Liquidambar*, *Magnolia*) receive $0.0000$ thresholded F1 across all classifiers, pulling overall Macro F1 down to $\sim 0.21$ even when Random Forest ranks their probabilities accurately (e.g., *Fagus* OvO AUC = $0.9793$, *Diospyros* = $0.9675$, *Amelanchier* = $0.9465$).

### 5.4 Cross-Site Transferability Stress Test (`Leave-One-Site-Out`)

Evaluating Tier 3 (`LOSO`)—where classifiers trained on two sites predict zero-shot on an entirely unseen third site—exposes the limits of geographic transferability (Table 3).

**Table 3: Site-by-Site Leave-One-Site-Out (`LOSO`) Transferability Breakdown**

| Held-Out Site ($n$) | Dominant Site Genera | Random Forest Acc / Macro F1 / AUC | RBF SVM Acc / Macro F1 / AUC | Neural Network Acc / Macro F1 / AUC | 
| ----- | ----- | :---: | :---: | :---: | 
| **ORNL** ($n = 479$) | *Quercus* (117), *Liriodendron* (75), *Pinus* (74), *Acer* (48), *Elaeagnus* (42) | **29.23%** / **0.0970** / **0.7087** | 23.80% / 0.0439 / 0.5625 | 25.05% / 0.0715 / 0.6743 | 
| **GRSM** ($n = 75$) | *Picea* (26), *Acer* (15), *Abies* (9), *Betula* (8), *Quercus* (7) | **24.00%** / 0.0771 / **0.7077** | 9.33% / 0.0462 / 0.5608 | 13.33% / **0.0789** / 0.6776 | 
| **MLBS** ($n = 571$) | *Quercus* (327), *Acer* (106), *Amelanchier* (27), *Pinus* (22), *Fagus* (19) | 5.78% / **0.0345** / **0.7081** | **57.27%** / 0.0390 / 0.6159 | 4.73% / 0.0277 / 0.6269 | 

Three structural causes explain why zero-shot `LOSO` accuracy drops to $14.36\%\text{--}30.13\%$:

1. **Out-of-Support Site Endemics:** High-elevation spruce-fir conifers at `GRSM` (*Picea rubens*, $n = 26$; *Abies fraseri*, $n = 9$) and invasive *Elaeagnus* at `ORNL` ($n = 42$) do not occur in the training sets when those sites are withheld, making zero-shot recall mathematically impossible for site-exclusive genera.

2. **Cross-Site Canopy Height Shifts:** Site elevation, soil depth, and stand age alter genus-level height distributions across sites. For example, *Quercus* trees at `MLBS` ($n = 327$) have substantially shorter mean canopy heights than emergent *Quercus* trees at `ORNL`, causing models trained on `ORNL` + `GRSM` to misclassify shorter `MLBS` *Quercus* crowns into mid-canopy genera (dropping RF and MLP accuracy on `MLBS` to $5.78\%$ and $4.73\%$, whereas RBF SVM defaults heavily to *Quercus* and hits $57.27\%$ accuracy with $0.0390$ Macro F1).

3. **Phenological and Atmospheric Flight-Line Differences:** Even after $\ell_2$ brightness normalization, 2018 AOP flights across Tennessee, North Carolina, and Virginia occurred on different summer dates under varying leaf-maturity and solar-illumination conditions.

---

## 6. Discussion, Limitations & Practical Applications

### 6.1 Practical Ecological Applications & Operational Deployment

Our experimental results provide concrete, actionable guidance for how remote sensing pipelines like ours should be deployed in operational forestry and conservation management:

* **Wall-to-Wall Landscape Mapping Within Calibrated Regions:** When local training plots from the target forest region are included in the training pool (as modeled by `GroupKFold` by `plotID` and our 13 held-out spatial plots), fusing hyperspectral principal components with LiDAR canopy height reliably identifies dominant canopy genera (*Quercus*, *Pinus*, *Liriodendron*) and invasive understory/edge shrubs (*Elaeagnus*) across unmeasured airborne tiles. Forest managers can apply trained models across full $1\text{ km} \times 1\text{ km}$ AOP tiles to generate continuous genus distribution maps, quantify canopy dominance, and monitor invasive *Elaeagnus* encroachment without exhaustive ground cruising.

* **Confidence-Guided Field Crew Allocation:** Because Random Forest achieves a Macro OvO ROC AUC of **0.8793** on unseen spatial plots, its predicted class probabilities provide a reliable uncertainty surface. Ecological monitoring teams can prioritize limited field budgets toward stands exhibiting high predictive entropy (mixed-species transition zones or rare taxa) while relying on remote sensing classifications in high-confidence *Quercus*, *Pinus*, or *Elaeagnus* stands.

* **Requirement for Local Plot Calibration Across Ecoregions:** Our `LOSO` results demonstrate that pooling multiple NEON sites does not eliminate geographic domain shift. Practitioners should **not** deploy a classifier trained exclusively on one set of NEON sites zero-shot onto a new ecoregion; instead, transferring the pipeline to a new site requires collecting a modest baseline of locally geolocated field plots (`DP1.10098.001`) so site-specific canopy height distributions and endemic genera are represented during training.

### 6.2 Methodological Limitations & Future Work

1. **Temporal Offset Between TOS Field Releases and 2018 AOP Flights:** Our data wrangler (`NEON_TOS_Vegetation_Structure_data_wrangler.py`) pulls from `RELEASE-2024` and retains the most recent living stem survey per `individualID`, whereas the AOP reflectance and CHM tiles were acquired during the **2018** flight campaign. Trees measured between 2019 and 2023 may have grown taller than their 2018 LiDAR CHM elevation or experienced canopy mortality/storm damage after 2018. Future iterations should filter `vst_apparentindividual` to select survey dates closest to the 2018 AOP acquisition window.

2. **Single-Pixel Stem Extraction vs. LiDAR Crown Segmentation:** Currently, spectral vectors are extracted from the single $1.0\text{ m}$ pixel nearest to each tree's adjusted UTM stem coordinate (`np.argmin`). Because stem coordinates carry GPS and polar-offset uncertainty ($\pm 0.6\text{ m}$ plus monument uncertainty) and tree boles are frequently offset from sunlit crown centroids, single-pixel sampling introduces crown-edge mixing. Implementing Individual Tree Detection (ITD) / marker-controlled watershed crown segmentation on the LiDAR CHM—as proposed in our initial workflow—would enable multi-pixel crown averaging and spatial texture features (allowing 2-D CNN architectures to be evaluated alongside tabular models).

3. **Hierarchical Classification for Long-Tail Taxa:** Flat 19-class classification struggles to assign hard decision thresholds to ultra-rare genera ($n < 15$). A two-stage hierarchical classifier—first separating functional plant groups (needleleaf conifer vs. broadleaf canopy tree vs. low-stature shrub) using CHM + broad spectral indices, and subsequently classifying genera within each functional group—would reduce cross-guild confusion and improve minority recall.

---

## 7. Conclusion

In this study, we designed, implemented, and rigorously evaluated an end-to-end multimodal machine-learning pipeline integrating NEON TOS field vegetation surveys, AOP imaging spectroscopy, and LiDAR Canopy Height Models across ORNL, GRSM, and MLBS. By combining $\ell_2$ spectral brightness normalization, training-isolated Principal Component Analysis, and standardized LiDAR canopy height under a three-tier spatial validation framework (`GroupKFold` by `plotID`, held-out spatial plots, and Leave-One-Site-Out cross-site testing), we demonstrated that spectral-structural fusion achieves strong within-region canopy discrimination (**62.77%** held-out accuracy and **0.6335** weighted F1 for MLP; **0.8793** Macro OvO ROC AUC for Random Forest) while empirically quantifying the necessity of spatial plot grouping and local plot calibration when scaling automated ecological monitoring across landscapes.

---

## 8. References

1. National Ecological Observatory Network (NEON). *Vegetation structure (DP1.10098.001), RELEASE-2024*. Battelle, Boulder, CO, USA. https://doi.org/10.48443/7322-9418

2. National Ecological Observatory Network (NEON). *Spectrometer orthorectified surface directional reflectance - mosaic (DP3.30006.001)*. Battelle, Boulder, CO, USA.

3. National Ecological Observatory Network (NEON). *Ecosystem structure / Canopy Height Model (DP3.30015.001)*. Battelle, Boulder, CO, USA.

4. Dalponte, M., Bruzzone, L., & Gianelle, D. (2012). Tree species classification in the Southern Alps based on the fusion of very high geometrical resolution multispectral/hyperspectral images and LiDAR data. *Remote Sensing of Environment*, 123, 258–270.

5. Marconi, S., Graves, S. J., Gong, D., Nia, M. S., Le Bras, M., Dorr, B. J., ... & White, E. P. (2019). A data science challenge for converting airborne remote sensing data into ecological information. *PeerJ*, 6, e5843.

6. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

7. Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., ... & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography*, 40(8), 913–929.