# Project Instructions (`AGENTS.md`)

## Objective

Use a Random Forest Regressor (`sklearn.ensemble.RandomForestRegressor`) to predict the numeric `quality` target across red and white wines and determine which physicochemical features distinguish **excellent** (`quality >= 7`) from **poor** (`quality <= 4`) wines.

- **Modeling approach:** Combine the red and white wine datasets with a `wine_type` feature into a single unified model, and include separate red vs. white breakdowns during exploratory analysis, evaluation, and interpretation.
- **Quality cutoffs (for interpretation & subgroup analysis):**
  - **Poor wine:** `quality <= 4`
  - **Excellent wine:** `quality >= 7`

------------------------------------------------------------------------

## Repository & Data

- **Split analysis notebooks (executable pipeline via `run_all.py`):**
  - `01_Import_and_EDA.qmd` (Steps 1–2: import & exploratory data analysis; saves `artifacts/wine_data.joblib`)
  - `02_Model_Training_and_Tuning.qmd` (Steps 3–6: cleaning, grouped split/CV, baseline & tuned RF; saves `artifacts/rf_bundle.joblib`)
  - `03_XAI_Analysis.qmd` (Steps 7–13: feature importance, PDP, ICE, SHAP, ALE, counterfactuals, global surrogate tree)
- **Unified reference notebook:** `Final_Project.qmd` (complete combined narrative and code; kept in sync as the full single-file reference).
- **Pipeline runner & artifacts:** `run_all.py` runs the 3 split notebooks sequentially in isolated Python processes; `artifacts/` holds intermediate `.joblib` handoff bundles (gitignored).
- **Datasets (local only, gitignored under `Data/`):**
  - `Data/winequality-red.csv` (semicolon-delimited, `sep=";"`)
  - `Data/winequality-white.csv` (semicolon-delimited, `sep=";"`)
  - `Data/winequality.names` (dataset documentation and attribute descriptions)

------------------------------------------------------------------------

## Environment & Tech Stack

- **Environment management:** Use `uv` and the repository virtual environment (`.venv`) via `uv run` (e.g., `uv run python ...`, `uv run ruff check ...`).
- **Quarto rendering:** Keep Quarto's Jupyter kernel dependencies (`ipykernel`, `jupyter-client`, `nbclient`, `nbformat`, `pyyaml`) in `pyproject.toml` and always render notebooks inside the `.venv` via `uv run quarto render <notebook>.qmd`.
- **Required packages:**
  - `scikit-learn` (`sklearn.ensemble`, `sklearn.model_selection`, `sklearn.inspection`, `sklearn.metrics`)
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `shap`
  - `ruff`
  - `ipykernel`, `jupyter-client`, `nbclient`, `nbformat`, `pyyaml` (Quarto Jupyter execution inside `.venv`)

------------------------------------------------------------------------

## Coding & Verification Standards

- **1 chunk = 1 specific task:** Keep each Python code chunk focused on a single specific task (e.g., one summary table, one visualization, or one data audit check). Preceding each chunk, write a concise `###` heading and a short, plain-English description (1–2 sentences) explaining what that chunk does.
- **Linting after every chunk:** `ruff` cannot lint `.qmd` files directly. After creating or modifying Python code chunks in `Final_Project.qmd` or the split `.qmd` notebooks (and `run_all.py`), extract the Python chunks (e.g., to a temporary script or stdin) and verify they pass `uv run ruff check`.
- **Avoid nested `joblib`/`loky` parallelism:** When `RandomForestRegressor` uses `n_jobs=-1`, keep `n_jobs=None` on outer `sklearn.inspection` calls (`PartialDependenceDisplay.from_estimator`, `permutation_importance`) to prevent Windows `TerminatedWorkerError` memory/process contention.
- **Fast SHAP on deep trees:** Use `approximate=True` when calling `shap.TreeExplainer` on deep random forests (`explainer(X_shap, approximate=True)`) so Quarto renders complete promptly.
- **Reproducibility:** Set an explicit `random_state` across train/test splits, cross-validation, Random Forest training/tuning, permutation importance, and SHAP sampling.
- **Prevent data leakage:** Retain repeated wine rows in the dataset and keep identical physicochemical + `wine_type` profiles in the same split/fold using `GroupShuffleSplit` and `GroupKFold`. Perform any cleaning, encoding, or transformations that estimate statistics inside the training pipeline / cross-validation folds rather than fitting on the held-out test set.
- **Clarity & focused plots:** Keep code chunks modular, readable, and well-commented; label all figure axes, titles, and legends clearly; avoid adding unrequested extra panels or redundant node statistics, and keep `Final_Project.qmd` and the split `.qmd` notebooks in sync.

------------------------------------------------------------------------

## Analysis Workflow

Carry out the following steps sequentially across the split notebooks (and `Final_Project.qmd`):

1.  **Import Data**
    - Load `Data/winequality-red.csv` and `Data/winequality-white.csv` using `sep=";"`.
    - Add a `wine_type` column (`"red"` / `"white"`) to each and concatenate into a combined DataFrame.
2.  **Exploratory Data Analysis (EDA)**
    - Inspect shapes, data types, summary statistics, and class/quality distributions (overall and by `wine_type`).
    - Generate exploratory plots (histograms, boxplots/violin plots, skewness summaries) to check for feature and target skew across red and white wines.
3.  **Data Cleaning & Transformations**
    - Check for missing values, duplicate rows (keep genuine duplicates and create a deterministic group ID for identical physicochemical + `wine_type` rows so copies stay together during splitting), and extreme outliers.
    - Encode `wine_type` numerically and apply any justified feature transformations without introducing data leakage.
4.  **Train/Test Split & 5-Fold Cross-Validation**
    - Split the combined dataset into an 80% training set and a 20% held-out test set using `GroupShuffleSplit` (with fixed `random_state`), grouping by identical wine profiles so duplicates never span train and test.
    - Configure 5-fold cross-validation using `GroupKFold` on the training set (with the same group IDs) for model evaluation and tuning.
5.  **Baseline Random Forest Regressor**
    - Fit a baseline `RandomForestRegressor` on the training set and record 5-fold `GroupKFold` CV regression metrics (e.g., RMSE, MAE, $R^2$).
6.  **Hyperparameter Tuning & Test Evaluation**
    - Tune the `RandomForestRegressor` (e.g., `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`) using 5-fold `GroupKFold` CV on the training set.
    - Evaluate the tuned model on the held-out 20% test set overall and separately for red vs. white wines.
7.  **Feature Importance**
    - Compute and visualize feature importances (e.g., permutation importance on the test set and/or model impurity importance), comparing overall vs. red/white findings.
8.  **Partial Dependence Plots (PDP)**
    - Plot partial dependence for the most influential features to examine their average marginal effect on predicted `quality` (including `wine_type` comparisons where helpful).
9.  **Individual Conditional Expectation (ICE) Curves**
    - Generate ICE curves alongside PDPs for key features to inspect heterogeneous effects across individual wines, highlighting poor (`quality <= 4`) and excellent (`quality >= 7`) examples.
10. **SHAP (Shapley) Values**
    - Compute SHAP values (`shap.TreeExplainer`) on the tuned Random Forest model.
    - Examine global feature attributions (beeswarm/summary plots) and local explanations contrasting **excellent** (`quality >= 7`) vs. **poor** (`quality <= 4`) wines, with red vs. white breakdowns.
11. **Accumulated Local Effects (ALE) Plots**
    - Compute and plot 1st-order ALE curves for key features (starting with `alcohol`) on the held-out test set to examine local marginal effects without unrealistic extrapolation across correlated features.
12. **Counterfactual Explanations**
    - Generate counterfactual explanations on held-out test wines (contrasting poor `quality <= 4` vs. excellent `quality >= 7` profiles) to identify minimal physicochemical changes that shift predicted quality across tiers.
13. **Global Surrogate Decision Tree**
    - Train an interpretable shallow `DecisionTreeRegressor` surrogate on the tuned Random Forest's predictions and visualize the tree structure for reporting.