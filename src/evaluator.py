#irve para evaluar los modelos.
#Calcularías métricas como:

#Accuracy
#Precision
#Recall
#F1-score
#ROC-AUC
#Matriz de confusión


# src/evaluator.py

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from src.data_loader import prepare_data
from src.config import (
    LOGISTIC_MODEL_PATH,
    METRICS_OUTPUT_PATH,
    CONFUSION_MATRIX_PATH
)


def evaluate_model():
    """
    Evalúa el modelo entrenado.
    """

    _, X_test, _, y_test, _ = prepare_data()

    model = joblib.load(LOGISTIC_MODEL_PATH)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba)
    }

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(METRICS_OUTPUT_PATH, index=False)

    print("Métricas del modelo:")
    print(metrics_df)

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No cancelada", "Cancelada"],
        yticklabels=["No cancelada", "Cancelada"]
    )

    plt.title("Matriz de confusión - Regresión logística")
    plt.xlabel("Predicción")
    plt.ylabel("Valor real")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.show()

    return metrics_df


if __name__ == "__main__":
    evaluate_model()