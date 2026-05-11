# src/data_loader.py
#Función para cargar y transformar los datos.  

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from src.config import RAW_DATA_PATH, TARGET, DROP_COLUMNS, TEST_SIZE, RANDOM_STATE


def load_data(path=RAW_DATA_PATH):
    """
    Carga el dataset original.
    """
    df = pd.read_csv(path)
    return df


def clean_data(df):
    """
    Objetivo:  convertir los datos originales en datos limpios, coherentes y útiles para el modelo.
    Pasos a seguir:
        1. Limpiar valores nulos. 
            children      4 --> Rellenar con 0's
            country       488 --> No tengo claro que este campo lo usemos. Rellenar con "Unknown" o eliminarlo
            agent         16340 --> Tiene muchos nulos, pero puede significar que la reserva no vino por agencia. Se puede rellenar con 0:
            company       112593 --> Tiene muchísimos nulos. Puede ser que la mayoría de las reservas no vengan por empresa, así que se puede crear una nueva variable binaria "has_company" y eliminar esta columna.
            
        2. Eliminar columnas que causan data leakage: El data leakage ocurre cuando usas columnas que contienen información del futuro o información que ya revela la respuesta
            variables dependiente: is_canceled
            reservation_status: Contiene el estado final de la reserva, por lo que revela si la reserva fue cancelada o no. 
            reservation_status_date: Contiene la fecha del último cambio de estado, lo que también puede revelar información sobre cancelaciones.

        3. Validar si hay lineas duplicadas
        4. Revisar valores imposibles o incoherentes, como por ejemplo:
            adults = 0
            children < 0
            babies < 0
            adr < 0
            lead_time < 0
            stays_in_week_nights < 0
        5. Convertir tipos de datos
            Algunas columnas pueden venir como float aunque representen enteros. Por ejemplo, "children" puede venir como float debido a los valores nulos, pero en realidad representa un conteo de niños, por lo que se puede convertir a int después de rellenar los nulos.
            Columnas catetgoricas: country, market_segment, distribution_channel, reserved_room_type, assigned_room_type, deposit_type, customer_type. Se pueden convertir a tipo "category" para optimizar memoria y facilitar el preprocesamiento.
                Transformarlas a números. Para detectarlas: df_reservation_full.select_dtypes(include="object").columns y df_reservation_full.describe(include="object").transpose()
                NO TENGO CLARO QUE VALORES PUEDAN TOMAR ALGUNAS DE ESTAS COLUMNAS, POR LO QUE HAY QUE REVISARLAS CON DETALLE. POR EJEMPLO, "country" TIENE MUCHOS VALORES DISTINTOS, POR LO QUE
        6. Escalar variables numéricas: Para que el modelo no se vea sesgado por la escala de las variables, es recomendable escalar las variables numéricas. Se puede usar StandardScaler para esto.
        7. Analizar con boxplot los outlier de las variables numéricas. Se pueden eliminar o transformar dependiendo del caso. Por ejemplo,
            se pueden eliminar filas con valores extremos en "lead_time" o "adr", o se pueden aplicar transformaciones como logaritmo
            para reducir el impacto de los outliers.
            ** ver resultado en .ypnb
    """

    df = df.copy()

    # Tratamiento de valores nulos
    df["children"] = df["children"].fillna(0)
    df["country"] = df["country"].fillna("Unknown")
    df["agent"] = df["agent"].fillna(0)

    # Transformar company en variable binaria
    df["has_company"] = df["company"].notna().astype(int)

    # Eliminar columnas problemáticas
    columns_to_drop = DROP_COLUMNS + ["company"]

    df = df.drop(columns=columns_to_drop, errors="ignore")

    return df


def split_features_target(df):
    """
    Separa variables predictoras X y variable objetivo y.
    """

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return X, y

#X son las variables predictoras del modelo:lead_time, stays_in_week_nights, etc.
#y es la variable objetivo: is_canceled
def get_preprocessor(X):
    """
    Crea el preprocesador para variables numéricas y categóricas.
    1. A las variables numéricas les aplica escalado.
    2. A las variables categóricas les aplica One-Hot Encoding.
    """
    #Detecta las columnas numéricas. Estas columnas ya son números, pero pueden estar en escalas muy distintas.
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
    #Esta línea busca las columnas de texto o categorías. Estas variables no se pueden usar directamente en el modelo, por lo que hay que transformarlas a números. Por ejemplo, "country" tiene valores como "Portugal", "Spain", etc. que no se pueden usar directamente, pero se pueden transformar a números con One-Hot Encoding.
    categorical_features = X.select_dtypes(include=["object"]).columns

    #pipeline para las columnas numéricas. StandardScaler sirve para escalar las variables numéricas, de manera que tengan media 0 y desviación estándar 1. 
    # Esto es importante para que el modelo no se vea sesgado por la escala de las variables.
    #Esto ayuda especialmente a modelos como: regresión logística, SVM, redes neuronales, etc. que son sensibles a la escala de las variables.
    #Por ejemplo, evita que una variable como lead_time, que puede tener valores grandes, pese demasiado frente a una variable como adults, que suele tener valores pequeños.
    
    numeric_transformer = Pipeline(
        steps=[
            ("scaler", StandardScaler())
        ]
    )
    #Crea el transformador para variables categóricas. 
    # OneHotEncoder convierte cada categoría en una columna binaria. Por ejemplo, si "country" tiene las categorías "Portugal", "Spain" y "France", OneHotEncoder creará tres columnas: "country_Portugal", "country_Spain" y "country_France", donde cada columna tendrá un valor de 1 si la reserva es de ese país, y 0 en caso contrario.
    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")) #handle_unknown="ignore" : i en el futuro aparece una categoría nueva que no estaba en entrenamiento, el modelo no se rompe
        ]
    )

    #Unir ambos transformadores en un ColumnTransformer. Esto permite aplicar el preprocesamiento adecuado a cada tipo de variable.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def prepare_data():
    """
    Función principal para cargar, limpiar, separar y dividir los datos.
    """

    df = load_data()
    df = clean_data(df)

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    preprocessor = get_preprocessor(X)

    return X_train, X_test, y_train, y_test, preprocessor