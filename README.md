# Predicción de cancelaciones de reservas de hotel

**Módulo 8: Machine Learning – Aprendizaje Supervisado**
Estudiante: Deisy Sanchez Soto · Facilitador: Franklin Riabani Mercado

## Objetivo
Predecir, en el momento de la reserva, si un cliente la va a cancelar (`is_canceled`: 1 = cancela, 0 = no cancela).

## Datos
Dataset **Hotel Booking Demand** (Antonio, Almeida y Nunes, 2019): reservas de dos hoteles de Portugal, 2015–2017.
119.390 reservas originales → 85.982 después de la limpieza.

## Resultado
| Modelo elegido | F1 (val. cruzada) | Recall | Precision | ROC-AUC |
|---|---|---|---|---|
| Árbol de Decisión | 0,654 | 80,5 % | 55,1 % | 0,857 |

El modelo detecta **8 de cada 10 cancelaciones**.

## API (FastAPI + Docker)
Predice si una reserva se cancelará (Árbol de Decisión) y su perfil de cliente (K-Means, K = 4).

```bash
docker build -t hotel-api .
docker run -p 8000:8000 hotel-api
```
Documentación interactiva: http://localhost:8000/docs → `POST /predecir`

## Archivos
# Predicción de cancelaciones de reservas de hotel

**Módulo 8: Machine Learning – Aprendizaje Supervisado**
Estudiante: Deisy Sanchez Soto · Facilitador: Franklin Riabani Mercado

## Objetivo
Predecir, en el momento de la reserva, si un cliente la va a cancelar (`is_canceled`: 1 = cancela, 0 = no cancela).

## Datos
Dataset **Hotel Booking Demand** (Antonio, Almeida y Nunes, 2019): reservas de dos hoteles de Portugal, 2015–2017.
119.390 reservas originales → 85.982 después de la limpieza.

## Resultado
| Modelo elegido | F1 (val. cruzada) | Recall | Precision | ROC-AUC |
|---|---|---|---|---|
| Árbol de Decisión | 0,654 | 80,5 % | 55,1 % | 0,857 |

El modelo detecta **8 de cada 10 cancelaciones**.

## API (FastAPI + Docker)
Predice si una reserva se cancelará (Árbol de Decisión) y su perfil de cliente (K-Means, K = 4).

```bash
docker build -t hotel-api .
docker run -p 8000:8000 hotel-api
```
Documentación interactiva: http://localhost:8000/docs → `POST /predecir`

## Archivos
- `Proyecto_Supervisado_Hotel_Booking.ipynb`: predicción de cancelaciones (Regresión Logística, Árbol de Decisión, KNN y SVM).
- `Proyecto_No_Supervisado_Hotel_Booking.ipynb`: segmentación de reservas con K-Means (K = 4), Ward y DBSCAN.
- `app.py`: API FastAPI.
- `Dockerfile` y `requirements.txt`: para construir el contenedor.
- `artefactos/`: modelos entrenados (Árbol de Decisión y K-Means).

