#Parametros y configuraciones generales del proyecto

RANDOM_STATE = 42
TEST_SIZE = 0.2

RAW_DATA_PATH = "data/raw/dataset_original.csv"
PROCESSED_DATA_PATH = "data/processed/dataset_limpio.csv"

MODELS_PATH = "models/tests/"
BEST_MODEL_PATH = "models/best_model.pkl"
OUTPUTS_PATH = "outputs/"

DROP_COLUMNS = [
    "reservation_status",
    "reservation_status_date"
]

TARGET = "is_canceled"