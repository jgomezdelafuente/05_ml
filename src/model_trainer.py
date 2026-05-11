#Sirve para entrenar los modelos.
#Aquí pondrías funciones para:

#Entrenar regresión logística
#Entrenar árbol de decisión
#Entrenar Random Forest
#Entrenar XGBoost
#Entrenar red neuronal


# src/model_trainer.py

import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_loader import prepare_data
from src.config import LOGISTIC_MODEL_PATH, BEST_MODEL_PATH, RANDOM_STATE


def train_logistic_regression():
    """
    Entrena un modelo de regresión logística para predecir cancelaciones.
    """

    X_train, X_test, y_train, y_test, preprocessor = prepare_data()

    model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    joblib.dump(pipeline, LOGISTIC_MODEL_PATH)
    joblib.dump(pipeline, BEST_MODEL_PATH)

    return pipeline, X_test, y_test


if __name__ == "__main__":
    train_logistic_regression()
    print("Modelo de regresión logística entrenado y guardado correctamente.")  


