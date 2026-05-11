#Sirve para hacer predicciones con un modelo ya entrenado.

# src/predictor.py

import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH


def load_model():
    """
    Carga el mejor modelo entrenado.
    """
    model = joblib.load(BEST_MODEL_PATH)
    return model


def predict_reservation(data):
    """
    Predice si una reserva será cancelada.
    """

    model = load_model()

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    prediction = model.predict(data)
    probability = model.predict_proba(data)[:, 1]

    return prediction, probability