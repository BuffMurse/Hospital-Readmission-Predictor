numeric_transformer = Pipeline([
    ("imputer",
     SimpleImputer(strategy="median")),

    ("scaler",
     StandardScaler())
])
categorical_transformer = Pipeline([
("imputer",
SimpleImputer(strategy="constant",
fill_value="Missing")),

("encoder",
OneHotEncoder(
handle_unknown="ignore"
))
])
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)
from sklearn.preprocessing import FunctionTransformer

def add_engineered_features(df_in):
    df_out = df_in.copy()

    # Total healthcare visits
    df_out["total_visits"] = (
        df_out["number_outpatient"]
        + df_out["number_emergency"]
        + df_out["number_inpatient"]
    )

    # Medication intensity
    df_out["meds_per_day"] = (
        df_out["num_medications"]
        / df_out["time_in_hospital"]
    )

    # Lab intensity
    df_out["labs_per_day"] = (
        df_out["num_lab_procedures"]
        / df_out["time_in_hospital"]
    )

    # Prior admission flag
    df_out["prior_admission_flag"] = (
        df_out["number_inpatient"] > 0
    ).astype(int)

    return df_out

feature_engineer = FunctionTransformer(add_engineered_features)
raw_X = df.drop(columns=["readmitted", "readmitted_30days", "total_visits", "meds_per_day", "labs_per_day", "prior_admission_flag"], errors="ignore")
raw_X = raw_X.drop(columns=["weight"], errors="ignore")

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    raw_X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

engineered_numeric_cols = ["total_visits", "meds_per_day", "labs_per_day", "prior_admission_flag"]
full_numeric_features = numeric_features + [col for col in engineered_numeric_cols if col not in numeric_features]

preprocessor_with_engineering = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, full_numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

full_pipeline = Pipeline([
    ("feature_engineering", feature_engineer),
    ("preprocessing", preprocessor_with_engineering)
])

X_train_clean_processed = full_pipeline.fit_transform(X_train_raw)
X_test_clean_processed = full_pipeline.transform(X_test_raw)

print("Fully pipeline-processed shape:", X_train_clean_processed.shape)
