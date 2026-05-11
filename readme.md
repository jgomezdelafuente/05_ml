#Comandos lanzados para empezar la práctica
uv run --active --with jupyter jupyter kernelspec list
uv venv env-pontia-ml
env-pontia-ml\Scripts\activate
uv pip install ipython ipykernel jupyter
uv run --active ipython kernel install --user --env VIRTUAL_ENV env-pontia-ml --name=env-pontia-ml
uv run --active --with jupyter jupyter lab


Para poder probar el notebook, instalar
uv pip install nbformat
uv pip install statsmodels
uv pip install matplotlib numpy pandas seaborn scikit-learn scipy plotly



Ejemplo de uso:
from src.predictor import predict_reservation

nueva_reserva = {
    "hotel": "City Hotel",
    "lead_time": 120,
    "arrival_date_year": 2017,
    "arrival_date_month": "July",
    "arrival_date_week_number": 27,
    "arrival_date_day_of_month": 3,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 3,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "reserved_room_type": "A",
    "assigned_room_type": "A",
    "booking_changes": 0,
    "deposit_type": "No Deposit",
    "agent": 9,
    "days_in_waiting_list": 0,
    "customer_type": "Transient",
    "adr": 90.0,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 1,
    "has_company": 0
}

prediccion, probabilidad = predict_reservation(nueva_reserva)

print(prediccion)
print(probabilidad)