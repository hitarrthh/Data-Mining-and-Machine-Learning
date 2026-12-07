# Data Mining Analysis of Energy Performance in Irish Residential Buildings

**Module:** Data Mining and Machine Learning (H9DMML), National College of Ireland
**Authors:** Hitarth Prashant Bhatt (25223721) and Ketulkumar Parmar (25248740)

This project analyses the SEAI Building Energy Rating (BER) research dataset. It applies data mining (PCA, K-means, anomaly detection, trend analysis) and machine learning (Ridge/Lasso, XGBoost, SVR, Random Forest) to find what drives the energy performance of Irish homes. All analysis is done with `pandas` and scikit-learn, as required by the supervisor.

---

## 1. Project structure

```
PROJECT/
├── README.md                                    This file
├── requirements.txt                             Python dependencies
├── dataset_preperation.py                       Helper script for the dataset
├── data_preprocessing.ipynb                     Shared cleaning, creates Final Dataset.csv
├── Exploratory_Data_Analysis.ipynb              EDA on the cleaned data
├── PCA.ipynb                                    Data mining: PCA, creates the train/test split
├── K_Means_Clustering.ipynb                     Data mining: K-means clustering
├── Anomaly_Detection.ipynb                      Data mining: Isolation Forest
├── Trend_Analysis.ipynb                         Data mining: trends by era, dwelling type, county
├── Ridge_and_Lasso_Regression_on_BerRating.ipynb   ML: regression on BerRating
├── XGBoost_On_EnergyRating.ipynb                ML: classification of EnergyRating
├── Support_Vector_Regressor.ipynb               ML: regression on CO2Rating
├── Random_Forest_for_MainSpaceHeatingFuel.ipynb ML: classification of MainSpaceHeatingFuel
├── Dataset/                                     Raw data, cleaned data and split indices
├── Figures/                                     Figures saved by the notebooks
├── Outputs/                                     Tables, metrics, labels, parameters (CSV/JSON)
└── Models/                                      Saved models and pipelines
```

`Figures/`, `Outputs/` and `Models/` are created automatically by the notebooks if they do not exist.

### Who did what

| Task | Notebook | Author |
|---|---|---|
| Preprocessing, EDA | `data_preprocessing`, `Exploratory_Data_Analysis` | Shared |
| PCA | `PCA` | Hitarth |
| K-means clustering | `K_Means_Clustering` | Hitarth |
| Ridge/Lasso (BerRating) | `Ridge_and_Lasso_Regression_on_BerRating` | Hitarth |
| XGBoost (EnergyRating) | `XGBoost_On_EnergyRating` | Hitarth |
| Anomaly detection | `Anomaly_Detection` | Ketulkumar |
| Trend analysis | `Trend_Analysis` | Ketulkumar |
| SVR (CO2Rating) | `Support_Vector_Regressor` | Ketulkumar |
| Random Forest (MainSpaceHeatingFuel) | `Random_Forest_for_MainSpaceHeatingFuel` | Ketulkumar |

---

## 2. Data

The data is the **SEAI BER research dataset** (open data; not from Kaggle).

- National BER Research Tool: https://ndber.seai.ie/BERResearchTool/ber/search.aspx
- Data portal listing: https://data.gov.ie/dataset/ber-research-tool

1. Download the BER public search data from the research tool (registration is required).
2. Save the file as **`Dataset/BERPublicsearch.csv`**.

The raw file has about 1.45 million rows and more than 250 columns. It is too large to include in the submission. `data_preprocessing.ipynb` reduces it to the 2024-09-30 to 2026-09-30 window and 42 modelling columns.

Files created in `Dataset/`:

| File | Created by | Purpose |
|---|---|---|
| `Final Dataset.csv` | `data_preprocessing.ipynb` | Cleaned dataset used by all tasks |
| `train_idx.csv`, `test_idx.csv` | `PCA.ipynb` | Shared stratified 80/20 split (stratified by EnergyRating) |

---

## 3. Setup

**Python 3.10 or newer** is recommended.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Main libraries: `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, `joblib`.

**Random seed.** Every notebook uses `SEED = 25223721`, so results are reproducible.

**GPU note.** `XGBoost_On_EnergyRating.ipynb` sets `DEVICE = "cuda"`. If you do not have an NVIDIA GPU, change it to `DEVICE = "cpu"` in the setup cell. It will run, but more slowly.

---

## 4. How to run

Run the notebooks **in the order below**, each from the first cell to the last (*Kernel > Restart & Run All*). All notebooks expect to be run from the project root folder, so that relative paths such as `Dataset/Final Dataset.csv` resolve.

| Step | Notebook | Needs | Produces |
|---|---|---|---|
| 1 | `data_preprocessing.ipynb` | `Dataset/BERPublicsearch.csv` | `Dataset/Final Dataset.csv` |
| 2 | `Exploratory_Data_Analysis.ipynb` | `Final Dataset.csv` | EDA figures |
| 3 | `PCA.ipynb` | `Final Dataset.csv` | `train_idx.csv`, `test_idx.csv`, PCA figures |
| 4 | `K_Means_Clustering.ipynb` | Final dataset, split | Cluster labels, profiles, `Models/kmeans_pipeline.joblib` |
| 5 | `Anomaly_Detection.ipynb` | Final dataset | Anomaly flags and tables |
| 6 | `Trend_Analysis.ipynb` | Final dataset | Trend tables and figures |
| 7 | `XGBoost_On_EnergyRating.ipynb` | Final dataset, split | `Models/xgb_energyrating.json`, `Outputs/xgb_*` |
| 8 | `Ridge_and_Lasso_Regression_on_BerRating.ipynb` | Final dataset, split | `Models/ridge_lasso_ber.joblib`, `Outputs/linear_*` |
| 9 | `Support_Vector_Regressor.ipynb` | Final dataset, split | CO2Rating model outputs |
| 10 | `Random_Forest_for_MainSpaceHeatingFuel.ipynb` | Final dataset, split | Fuel classification outputs |

Steps 4 to 10 are independent of each other once steps 1 and 3 have run, so they can be run in any order.

**Approximate run times** (typical laptop): preprocessing a few minutes; PCA, K-means, Ridge/Lasso and trend analysis a few minutes each; XGBoost, SVR and Random Forest 10 to 40 minutes each because of hyperparameter search.

---

## 5. Method summary

**Preprocessing (shared).** Keep assessments from 30 Sep 2024 to 30 Sep 2026; remove exact duplicates; drop columns with more than 50% missing values; drop calculated outputs that would leak the targets (primary energy, RER, CPC, EPC, energy-type blocks); standardise county names (Dublin postal districts and cities mapped to counties); fix data types; flag implausible values (two tiers); keep 42 task-relevant columns; remove records without an EnergyRating.

**Split.** One stratified 80/20 split, shared by all models. All fitted transformers (imputation, scaling, encoding) are fitted on the training data only.

**Data mining tasks.** PCA (standardised, log-transformed, KMO/Bartlett check); K-means (K chosen from inertia, silhouette, Calinski-Harabasz, Davies-Bouldin; stability by ARI); Isolation Forest anomaly detection; trend analysis with Kruskal-Wallis tests.

**Machine learning tasks.**

| Target | Model | Main metric |
|---|---|---|
| BerRating | Ridge / Lasso (RidgeCV, LassoCV) | RMSE, R² |
| EnergyRating | XGBoost (RandomizedSearchCV) | Accuracy, macro-F1, within-one-band accuracy |
| CO2Rating | Support Vector Regression (RBF) | RMSE, R² |
| MainSpaceHeatingFuel | Random Forest | Accuracy, macro-F1 |

Target columns (`BerRating`, `CO2Rating`, `EnergyRating`) are always excluded from the predictors of the task that predicts them or derives from them.

---

## 6. Notes and known limitations

- BER values are calculated from standard assumptions, not metered energy use.
- Only two years of assessments are used.
- Hyperparameter searches use small candidate budgets because of computing limits.
- Results may differ slightly between library versions. The versions used are listed in `requirements.txt`.
- The raw data is not included; see Section 2 to obtain it.