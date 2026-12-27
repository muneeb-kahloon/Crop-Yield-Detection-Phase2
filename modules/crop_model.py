"""Train and use a crop classifier on the cleaned repository CSV."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from csv_pipeline import run_csv_pipeline

NUMERIC_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CATEGORICAL_FEATURES = ["soil_texture"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "label"
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "crop_recommendation_model.joblib"


def train_crop_model(dataframe=None, metadata=None):
    """Train on Phase 1's cleaned dataframe; fetch it through FastAPI if not supplied."""
    if dataframe is None:
        from api_client import run_csv_pipeline_via_api
        dataframe, metadata = run_csv_pipeline_via_api()
    df = dataframe.copy()
    metadata = metadata or {"source": "Phase 1 cleaned dataset", "clean_rows": len(df)}
    df = df.dropna(subset=[TARGET]).copy()
    X = df[FEATURES].copy()
    # Normalize pandas nullable strings to ordinary object/np.nan for sklearn imputers.
    X["soil_texture"] = X["soil_texture"].astype(object)
    X["soil_texture"] = X["soil_texture"].where(pd.notna(X["soil_texture"]), float("nan"))
    y = df[TARGET].astype(str)

    if y.nunique() < 2:
        raise ValueError("At least two crop classes are required for model training.")

    numeric = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    pipeline = Pipeline([
        ("preprocess", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced", n_jobs=-1
        )),
    ])

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    metrics = {
        "accuracy": float(accuracy),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURES,
        "classes": sorted(y.unique().tolist()),
        "report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        "source": metadata["source"],
        "clean_rows": metadata["clean_rows"],
    }
    return pipeline, metrics, df


def predict_crop(model, values):
    row = pd.DataFrame([values], columns=FEATURES)
    probabilities = model.predict_proba(row)[0]
    classes = model.named_steps["classifier"].classes_
    ranked = sorted(zip(classes, probabilities), key=lambda item: item[1], reverse=True)
    return [{"crop": str(name), "confidence": float(score)} for name, score in ranked[:5]]
