"""
API de predicción de cancelaciones de reservas de hotel.

Modelo dual:
  1. Supervisado (Árbol de Decisión): probabilidad de que la reserva se cancele.
  2. No supervisado (K-Means, K = 4): perfil de cliente al que pertenece la reserva.

Ejecutar en local:  uvicorn app:app --reload
Documentación:      http://localhost:8000/docs
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────
# 1. CARGA DE ARTEFACTOS (se hace una sola vez al encender la API)
# ─────────────────────────────────────────────────────────────
ARTEFACTOS = Path(__file__).parent / "artefactos"

sup = joblib.load(ARTEFACTOS / "modelo_supervisado.joblib")   # dict con modelo + configuración
nosup = joblib.load(ARTEFACTOS / "modelo_kmeans.joblib")      # dict con kmeans + scaler + configuración

ORDEN_MESES = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
               'August', 'September', 'October', 'November', 'December']

app = FastAPI(
    title="API Hotel Booking – Cancelaciones y Perfiles",
    description="Predice si una reserva se cancelará (Árbol de Decisión) "
                "y a qué perfil de cliente pertenece (K-Means).",
    version="1.0.0",
)


# ─────────────────────────────────────────────────────────────
# 2. DATOS DE ENTRADA: una reserva (mismos campos del dataset original)
# ─────────────────────────────────────────────────────────────
class Reserva(BaseModel):
    hotel: str = Field("City Hotel", description="'City Hotel' o 'Resort Hotel'")
    lead_time: int = Field(120, ge=0, description="Días entre la reserva y la llegada")
    arrival_date_month: str = Field("July", description="Mes de llegada en inglés (January…December)")
    arrival_date_day_of_month: int = Field(15, ge=1, le=31)
    stays_in_weekend_nights: int = Field(1, ge=0)
    stays_in_week_nights: int = Field(3, ge=0)
    adults: int = Field(2, ge=0)
    children: int = Field(0, ge=0)
    babies: int = Field(0, ge=0)
    meal: str = Field("BB", description="BB, HB, FB, SC o Undefined")
    country: str = Field("PRT", description="Código ISO de 3 letras (PRT, ESP, FRA…)")
    market_segment: str = Field("Online TA")
    distribution_channel: str = Field("TA/TO")
    is_repeated_guest: int = Field(0, ge=0, le=1)
    previous_cancellations: int = Field(0, ge=0)
    previous_bookings_not_canceled: int = Field(0, ge=0)
    reserved_room_type: str = Field("A")
    booking_changes: int = Field(0, ge=0)
    deposit_type: str = Field("No Deposit", description="'No Deposit', 'Non Refund' o 'Refundable'")
    has_agent: int = Field(1, ge=0, le=1, description="1 si la reserva vino por agencia")
    has_company: int = Field(0, ge=0, le=1, description="1 si la reserva vino por empresa")
    days_in_waiting_list: int = Field(0, ge=0)
    customer_type: str = Field("Transient")
    adr: float = Field(110.0, ge=0, description="Tarifa promedio por noche (€)")
    required_car_parking_spaces: int = Field(0, ge=0)
    total_of_special_requests: int = Field(0, ge=0)


# ─────────────────────────────────────────────────────────────
# 3. MISMA INGENIERÍA DE VARIABLES QUE EN LOS NOTEBOOKS
# ─────────────────────────────────────────────────────────────
def crear_variables(r: Reserva) -> pd.DataFrame:
    df = pd.DataFrame([r.model_dump()])
    mes = ORDEN_MESES.index(df.loc[0, 'arrival_date_month']) + 1 \
        if df.loc[0, 'arrival_date_month'] in ORDEN_MESES else 7
    df['total_nights'] = df['stays_in_weekend_nights'] + df['stays_in_week_nights']
    df['total_guests'] = df['adults'] + df['children'] + df['babies']
    df['has_kids'] = int((df.loc[0, 'children'] + df.loc[0, 'babies']) > 0)
    df['month_sin'] = np.sin(2 * np.pi * mes / 12)
    df['month_cos'] = np.cos(2 * np.pi * mes / 12)
    df['children'] = df['children'].astype(float)
    return df


def predecir_cancelacion(df: pd.DataFrame) -> float:
    """Proyecto supervisado: mismas transformaciones que en el split del notebook."""
    X = df.copy()
    if X.loc[0, 'country'] not in sup['top_paises']:
        X['country'] = 'Otros'
    X['adr'] = X['adr'].clip(upper=sup['limite_adr'])
    X = X[sup['columnas']]                      # mismo orden de columnas que X_train
    return float(sup['modelo'].predict_proba(X)[0, 1])


def asignar_perfil(df: pd.DataFrame) -> dict:
    """Proyecto no supervisado: mismas transformaciones que antes del K-Means."""
    if df.loc[0, 'adr'] < 1:                    # reservas casi gratis: se analizaron aparte
        return {"cluster": None,
                "perfil": "Tarifa ≈ 0 (cortesía o error): revisión manual",
                "tasa_cancelacion_perfil_%": nosup['tasa_tarifa_cero']}
    X = df[nosup['variables']].astype(float).copy()
    for col in nosup['cols_sesgadas']:
        X[col] = X[col].clip(upper=nosup['limites_p99'][col])
    X[nosup['cols_sesgadas']] = np.log1p(X[nosup['cols_sesgadas']])
    X_scaled = nosup['scaler'].transform(X)
    c = int(nosup['kmeans'].predict(X_scaled)[0])
    return {"cluster": c,
            "perfil": nosup['nombres'].get(c, f"Clúster {c}"),
            "tasa_cancelacion_perfil_%": nosup['tasas'].get(c)}


# ─────────────────────────────────────────────────────────────
# 4. ENDPOINTS
# ─────────────────────────────────────────────────────────────
@app.get("/")
def inicio():
    return {"mensaje": "API Hotel Booking activa. Documentación en /docs",
            "modelo_supervisado": sup['nombre'],
            "modelo_no_supervisado": f"K-Means (K = {nosup['kmeans'].n_clusters})"}


@app.post("/predecir")
def predecir(reserva: Reserva):
    df = crear_variables(reserva)
    prob = predecir_cancelacion(df)
    riesgo = "Alto" if prob >= 0.7 else "Medio" if prob >= 0.5 else "Bajo"
    return {
        "probabilidad_cancelacion": round(prob, 4),
        "prediccion": "Cancela" if prob >= 0.5 else "No cancela",
        "riesgo": riesgo,
        **asignar_perfil(df),
    }
