"""Shared model code: pipeline, training, evaluation, retraining.
Mirrors the notebook: drop leaky columns, one-hot encode nominal features,
standardize numeric features, Logistic Regression, 80/20 stratified split (seed 42).
Label encoding matches the notebook: Pass = 1, Fail = 0 (Fail is the positive class for F1)."""
import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = os.path.dirname(os.path.abspath(__file__))        # paths work from any working directory
DATA_PATH = os.path.join(BASE, "data", "student_performance_prediction.csv")   # the RAW csv
MODEL_PATH = os.path.join(BASE, "artifacts", "student_risk_model.joblib")
TARGET = "pass_fail"
NUMERIC = ["age", "study_hours", "attendance", "sleep_hours", "previous_grade",
           "assignments_completed", "practice_tests_taken", "group_study_hours",
           "notes_quality_score", "time_management_score", "motivation_level",
           "mental_health_score", "screen_time", "social_media_hours"]
CATEGORICAL = ["gender", "device_type", "school_type", "extracurriculars",
               "family_income", "parent_education", "internet_access"]
FEATURES = NUMERIC + CATEGORICAL
# dropped from the dataset as leaky / useless: final_grade, grade_category, student_id
SEED = 42

# Valid input ranges: shown in the form and enforced by the API. Adjust if your data differs
# (train_model.py prints the observed min/max next to these so you can check).
HOUR_FEATURES = ["study_hours", "sleep_hours", "group_study_hours", "screen_time", "social_media_hours"]
RANGES = {"age": (10, 100), "attendance": (0, 100), "previous_grade": (0, 100),
          **{f: (0, 24) for f in HOUR_FEATURES}}      # hours: up to 24 per day
DEFAULT_RANGE = (0, 10)      # remaining features: scores and counts


def range_of(feature):
    return RANGES.get(feature, DEFAULT_RANGE)


def build_pipeline():
    # Imputers never change training (rows with missing values are dropped there);
    # they fill blank fields at prediction time with the typical training value.
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUMERIC),
        # drop="first" = same dummy columns as pd.get_dummies(drop_first=True)
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(drop="first", handle_unknown="ignore"))]),
         CATEGORICAL),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])


def encode_labels(series):
    """Pass -> 1, Fail -> 0 (same as the notebook)."""
    return series.astype(str).str.strip().str.lower().map({"pass": 1, "fail": 0})


def load_data():
    # keep_default_na=False: the club value "None" is a real category, not a missing value
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[""])
    df.columns = df.columns.str.strip().str.lower()
    df = df[FEATURES + [TARGET]].dropna()
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).str.strip()
    return df


def split(df):
    return train_test_split(df, test_size=0.2, random_state=SEED,
                            stratify=encode_labels(df[TARGET]))


def evaluate(model, test_df):
    y = encode_labels(test_df[TARGET])
    pred = model.predict(test_df[FEATURES])
    return {"accuracy": accuracy_score(y, pred),
            "precision_fail": precision_score(y, pred, pos_label=0, zero_division=0),
            "recall_fail": recall_score(y, pred, pos_label=0, zero_division=0),
            "f1_fail": f1_score(y, pred, pos_label=0, zero_division=0)}


def save_model(model):
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    tmp = MODEL_PATH + ".tmp"
    joblib.dump(model, tmp)
    os.replace(tmp, MODEL_PATH)  # atomic swap


def load_model():
    return joblib.load(MODEL_PATH)


def train_initial():
    train_df, test_df = split(load_data())
    model = build_pipeline().fit(train_df[FEATURES], encode_labels(train_df[TARGET]))
    metrics = evaluate(model, test_df)
    save_model(model)
    return metrics


def retrain(feedback_df):
    """Original train split + confirmed feedback -> candidate model.
    Candidate replaces the current model only if its Fail-F1 on the fixed test set
    is not more than 0.01 worse."""
    if feedback_df is None or feedback_df.empty:
        return {"accepted": False, "reason": "no feedback yet"}
    train_df, test_df = split(load_data())
    combined = pd.concat([train_df, feedback_df[FEATURES + [TARGET]]], ignore_index=True)
    candidate = build_pipeline().fit(combined[FEATURES], encode_labels(combined[TARGET]))
    new, old = evaluate(candidate, test_df), evaluate(load_model(), test_df)
    accepted = new["f1_fail"] >= old["f1_fail"] - 0.01
    if accepted:
        save_model(candidate)
    result = {"accepted": accepted, "saved": accepted,
              "message": "new model saved and loaded" if accepted else
                         "candidate rejected: its Fail-F1 on the test set dropped by more than 0.01, kept the old model",
              "feedback_rows": len(feedback_df)}
    for k in new:                         # flat keys so PowerShell shows every value
        result[f"{k}_old"] = round(float(old[k]), 10)
        result[f"{k}_new"] = round(float(new[k]), 10)
    return result
