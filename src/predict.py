from functools import lru_cache
from pathlib import Path

import joblib

from src.preprocess import preprocess_input

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best_model.pkl"

@lru_cache(maxsize=1)
def get_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Train the notebook and export models/best_model.pkl first.")
    return joblib.load(MODEL_PATH)


def predict_heart_disease(patient_data):

    model = get_model()
    processed_data = preprocess_input(patient_data)

    prediction = model.predict(processed_data)[0]

    probability = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(processed_data)[0][1]

    return prediction, probability
