"""Модельді оқыту және сақтау.

Іске қосу:  python -m src.train
Нәтиже:     models/model.joblib және models/model_meta.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "insurance.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "model_meta.json"

# «Қиын жер»: sex (жыныс) модельге әдейі берілмейді — жыныс бойынша кемсітпеу үшін
NUM_FEATURES = ["age", "bmi", "children"]
CAT_FEATURES = ["smoker", "region"]
FEATURES = NUM_FEATURES + CAT_FEATURES
TARGET = "charges"
RANDOM_STATE = 42

# GridSearchCV нәтижесінде таңдалған ең жақсы параметрлер (notebooks/eda_model.ipynb)
BEST_PARAMS = {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 5}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    return df.drop_duplicates().reset_index(drop=True)      # 1 қайталанған жол бар


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUM_FEATURES),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CAT_FEATURES),
    ])


def build_pipeline(model=None) -> Pipeline:
    if model is None:
        model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **BEST_PARAMS)
    return Pipeline([("pre", build_preprocessor()), ("model", model)])


def train_and_save(verbose: bool = True) -> dict:
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    pipe = build_pipeline().fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    metrics = {
        "MAE": round(float(mean_absolute_error(y_te, pred)), 1),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_te, pred))), 1),
        "R2": round(float(r2_score(y_te, pred)), 4),
    }

    # соңғы модель барлық деректерде оқытылады
    pipe = build_pipeline().fit(X, y)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    meta = {
        "model": "RandomForestRegressor",
        "params": BEST_PARAMS,
        "features": FEATURES,
        "excluded_features": ["sex"],
        "test_metrics": metrics,
        "n_rows": int(len(df)),
        "sklearn_version": sklearn.__version__,
        # түсіндіру үшін «орташа клиент» (медиана / мода)
        "reference": {
            "age": float(df["age"].median()),
            "bmi": float(df["bmi"].median()),
            "children": float(df["children"].median()),
            "smoker": "no",
            "region": str(df["region"].mode()[0]),
        },
    }
    META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print("Модель сақталды:", MODEL_PATH)
        print("Тест метрикалары:", metrics)
    return meta


if __name__ == "__main__":
    train_and_save()
