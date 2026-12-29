"""Reproduce the local classifier and export count data for the static demo."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocess import FEATURES
from src.predict import MODEL_PATH

ROOT = Path(__file__).resolve().parent


def make_split(data):
    samples = data[FEATURES + ["target"]].apply(pd.to_numeric).drop_duplicates()
    if not np.isfinite(samples.values).all() or set(samples.target) != {0, 1}:
        raise ValueError("Expected finite feature values and binary targets.")
    if samples.duplicated(FEATURES).any():
        raise ValueError("Some matching feature vectors have conflicting labels.")
    return train_test_split(
        samples[FEATURES], samples.target, test_size=0.2,
        stratify=samples.target, random_state=42
    )


def evaluate(data):
    train_x, test_x, train_y, test_y = make_split(data)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(train_x, train_y)
    scores = model.predict_proba(test_x)[:, 1]
    rows = []
    for percent in range(5, 100, 5):
        tn, fp, fn, tp = confusion_matrix(
            test_y, scores >= percent / 100, labels=[0, 1]
        ).ravel().tolist()
        rows.append(dict(percent=percent, tn=tn, fp=fp, fn=fn, tp=tp))
    return model, dict(source=len(data), train=len(train_y), test=len(test_y), rows=rows)


if __name__ == "__main__":
    estimator, summary = evaluate(pd.read_csv(ROOT / "heart.csv"))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(estimator, MODEL_PATH)
    out = ROOT / "demo" / "counts.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Training rows", summary["train"], "test rows", summary["test"])
    print("Counts at 50%", summary["rows"][9])
