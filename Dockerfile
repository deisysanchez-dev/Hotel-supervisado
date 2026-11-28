# 1. Imagen oficial ligera de Python 3.11 sobre Linux Debian Slim
FROM python:3.11-slim

# 2. Variables para evitar archivos .pyc temporales y ver logs en vivo
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. Carpeta raíz dentro del contenedor
WORKDIR /app

# 4. Copiamos e instalamos primero las librerías (aprovecha la caché de Docker)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copiamos la API y la carpeta artefactos con el modelo dual
#    (Árbol de Decisión para cancelaciones + K-Means para perfiles)
COPY app.py .
COPY artefactos/ ./artefactos/

# 6. Documentamos el puerto interno del servidor
EXPOSE 8000

# 7. Comando de encendido de FastAPI
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
