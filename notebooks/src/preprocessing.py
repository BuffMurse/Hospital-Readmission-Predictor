"""Preprocessing for the 30-day hospital readmission project.

This module is the single source of truth for data preparation. The
preprocessing notebook explains and justifies each step; the modeling
notebook imports from here so both use identical preprocessing.

Typical use in the modeling notebook::

    from src.preprocessing import load_dataset, split_train_test, build_preprocessing_pipeline

    X, y, groups = load_dataset("data.csv")
    X_train, X_test, y_train, y_test, groups_train = split_train_test(X, y, groups)

    model = Pipeline([
        ("prep", build_preprocessing_pipeline()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])

    # Grouped CV inside the training set: preprocessing is refit on each fold
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    cross_validate(model, X_train, y_train, groups=groups_train, cv=cv,
                   scoring=["recall", "precision", "f1", "average_precision"])
"""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
SEED = 42
N_SPLITS = 5                  # 1 of 5 folds held out -> 80% train / 20% test
TARGET = "readmitted_30d"

MIN_CATEGORY_SHARE = 0.01     # categorical levels in < 1% of training rows are pooled
MIN_PREVALENCE = 0.001        # output columns in < 0.1% of training rows are dropped

# Discharge codes for patients who died or went to hospice (IDs_mapping.csv).
# They cannot meaningfully be readmitted, so they are outside the study population.
EXCLUDE_DISPOSITIONS = {
    11: "Expired",
    19: "Expired at home (hospice)",
    20: "Expired in medical facility (hospice)",
    21: "Expired, place unknown (hospice)",
    13: "Hospice / home",
    14: "Hospice / medical facility",
}

DROP_COLS = ["weight"]        # ~97% missing in the training set

CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
DIAG_COLS = ["diag_1", "diag_2", "diag_3"]
LAB_COLS = ["max_glu_serum", "A1Cresult"]
MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]
COUNT_COLS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]
ENGINEERED_COLS = ["total_visits", "meds_per_day", "labs_per_day"]

# Chosen in the preprocessing notebook (Section 10): features whose skewness
# on the TRAINING set exceeds 2. Fixed here so it is never recomputed on other data.
LOG_COLS = ["number_outpatient", "number_emergency", "number_inpatient",
            "total_visits", "meds_per_day"]

NUMERIC_FEATURES = ["age"] + COUNT_COLS + ENGINEERED_COLS + ["prior_admission_flag"]
CATEGORICAL_FEATURES = (
    ["race", "gender", "payer_code", "medical_specialty"]
    + CODE_COLS + DIAG_COLS + LAB_COLS + MED_COLS
    + ["change", "diabetesMed"]
)

AGE_MIDPOINT = {f"[{lo}-{lo + 10})": lo + 5 for lo in range(0, 100, 10)}


# ---------------------------------------------------------------------------
# Loading, population rules and the split (done once, before any fitting)
# ---------------------------------------------------------------------------
def load_raw(path="data.csv"):
    """Read the CSV. Only "?" is missing; "None" (= lab test not performed) is kept."""
    return pd.read_csv(path, na_values=["?"], keep_default_na=False, low_memory=False)


def load_dataset(path="data.csv"):
    """Load data, build the 0/1 target, apply the population rules.

    Returns X (indexed by encounter_id, without IDs or label columns),
    y (0/1) and groups (patient_nbr, for grouped splitting only).
    """
    df = load_raw(path)
    df[TARGET] = (df["readmitted"] == "<30").astype(int)

    # Fixed per-row rules: nothing is learned from the data, so no leakage
    keep = (~df["discharge_disposition_id"].isin(EXCLUDE_DISPOSITIONS)
            & (df["gender"] != "Unknown/Invalid"))
    df = df[keep].set_index("encounter_id")

    y = df[TARGET]
    groups = df["patient_nbr"]
    X = df.drop(columns=[TARGET, "readmitted", "patient_nbr"])
    return X, y, groups


def split_train_test(X, y, groups, seed=SEED, n_splits=N_SPLITS):
    """80/20 split, grouped by patient and stratified on the target.

    Returns X_train, X_test, y_train, y_test, groups_train.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    shared = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert not shared, f"{len(shared)} patients appear in both train and test"

    return (X.iloc[train_idx], X.iloc[test_idx],
            y.iloc[train_idx], y.iloc[test_idx],
            groups.iloc[train_idx])


# ---------------------------------------------------------------------------
# Row-by-row transformations (nothing learned from data)
# ---------------------------------------------------------------------------
def icd9_group(code):
    """Map one ICD-9 code to a clinical chapter group (Strack et al., 2014)."""
    if pd.isna(code):
        return "Missing"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    n = int(float(code))
    if 390 <= n <= 459 or n == 785:
        return "Circulatory"
    if 460 <= n <= 519 or n == 786:
        return "Respiratory"
    if 520 <= n <= 579 or n == 787:
        return "Digestive"
    if n == 250:
        return "Diabetes"
    if 800 <= n <= 999:
        return "Injury"
    if 710 <= n <= 739:
        return "Musculoskeletal"
    if 580 <= n <= 629 or n == 788:
        return "Genitourinary"
    if 140 <= n <= 239:
        return "Neoplasms"
    return "Other"


def add_engineered_features(X_in):
    """Total visits, medication/lab intensity per day, prior-admission flag."""
    X_out = X_in.copy()
    X_out["total_visits"] = (
        X_out["number_outpatient"] + X_out["number_emergency"] + X_out["number_inpatient"]
    )
    # time_in_hospital is always 1-14 days, so these never divide by zero
    X_out["meds_per_day"] = X_out["num_medications"] / X_out["time_in_hospital"]
    X_out["labs_per_day"] = X_out["num_lab_procedures"] / X_out["time_in_hospital"]
    X_out["prior_admission_flag"] = (X_out["number_inpatient"] > 0).astype(int)
    return X_out


def prepare_features(X_in, log_cols=LOG_COLS):
    """All stateless steps: engineered features, code columns -> strings,
    age -> bracket midpoint, ICD-9 grouping, "None" -> "Not measured", log1p."""
    X_out = add_engineered_features(X_in)
    for col in CODE_COLS:
        X_out[col] = X_out[col].astype(str)
    X_out["age"] = X_out["age"].map(AGE_MIDPOINT)
    for col in DIAG_COLS:
        X_out[col] = X_out[col].map(icd9_group)
    for col in LAB_COLS:
        X_out[col] = X_out[col].replace("None", "Not measured")
    for col in log_cols:
        X_out[col] = np.log1p(X_out[col])
    return X_out


# ---------------------------------------------------------------------------
# The fitted pipeline
# ---------------------------------------------------------------------------
def build_preprocessing_pipeline(log_cols=LOG_COLS, dense=False):
    """Return an UNFITTED pipeline. Fit it on training data only
    (or put it inside a model Pipeline so CV refits it on each fold).

    dense=True returns a dense array instead of a sparse matrix. Needed for
    HistGradientBoostingClassifier and much faster for RandomForestClassifier.
    """
    numeric_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", drop="if_binary",
                                 min_frequency=MIN_CATEGORY_SHARE)),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",   # drops DROP_COLS
        sparse_threshold=0.0 if dense else 0.3,
    )
    return Pipeline([
        ("prepare", FunctionTransformer(prepare_features, kw_args={"log_cols": log_cols})),
        ("preprocess", preprocessor),
        ("drop_constant", VarianceThreshold(threshold=MIN_PREVALENCE * (1 - MIN_PREVALENCE))),
    ])


def get_feature_names(fitted_pipeline):
    """Names of the output columns of a FITTED preprocessing pipeline."""
    names = fitted_pipeline.named_steps["preprocess"].get_feature_names_out()
    return names[fitted_pipeline.named_steps["drop_constant"].get_support()]
