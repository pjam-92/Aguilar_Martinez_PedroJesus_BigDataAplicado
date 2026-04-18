# 04_consumidor_ml.py
# ------------------------------------------------------------
# Consumidor que lee del topic de Kafka y aplica el modelo
# Random Forest para detectar anomalias predictivas
# (quinta alerta del sistema).
# Si el modelo clasifica una lectura como 'fallo', guarda la
# prediccion en un indice distinto de Elasticsearch para
# poder mostrarla en el cuadro de mando.
# ------------------------------------------------------------

import os
import sys
import json
import pickle
import numpy as np
from kafka import KafkaConsumer
from elasticsearch import Elasticsearch

# Configuracion de Hadoop para Windows (necesario aunque no usemos
# Spark directamente, por si se importa en el mismo entorno)
if sys.platform == "win32":
    hadoop_home = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hadoop")
    os.environ["HADOOP_HOME"] = hadoop_home
    os.environ["PATH"] += os.pathsep + os.path.join(hadoop_home, "bin")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

# --- Configuracion ---
KAFKA_SERVER = "localhost:9092"
TOPIC = "sensores_maquinas"
ES_HOST = "http://localhost:9200"
INDICE_ALERTAS_ML = "alertas_ml"
RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "modelo_rf_anomalias.pkl")


def main():
    # Cargar el modelo entrenado
    print(f"Cargando modelo desde {RUTA_MODELO}...")
    if not os.path.exists(RUTA_MODELO):
        print("ERROR: No se encuentra el modelo. Ejecuta primero 03_entrenar_modelo.py")
        return
    with open(RUTA_MODELO, "rb") as f:
        modelo = pickle.load(f)
    print("Modelo cargado correctamente.")

    # Elasticsearch
    print(f"Conectando con Elasticsearch en {ES_HOST}...")
    es = Elasticsearch(ES_HOST)
    if not es.ping():
        print("ERROR: No se puede conectar con Elasticsearch.")
        return
    print("Conectado a Elasticsearch.")

    # Kafka
    print(f"Conectando con Kafka en {KAFKA_SERVER}...")
    consumidor = KafkaConsumer(
        TOPIC,
        bootstrap_servers=[KAFKA_SERVER],
        auto_offset_reset="latest",
        group_id="grupo_ml",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    print("Esperando lecturas...\n")

    contador = 0
    contador_ml = 0
    for mensaje in consumidor:
        lectura = mensaje.value

        # Preparamos las features como array numpy
        X = np.array([[
            lectura["temperatura"],
            lectura["vibracion"],
            lectura["velocidad"],
            lectura["consumo"],
        ]])

        # Prediccion con el modelo
        prediccion = int(modelo.predict(X)[0])
        probabilidad = float(modelo.predict_proba(X)[0][1])

        contador += 1

        # Si el modelo predice fallo, registramos la alerta ML
        if prediccion == 1:
            contador_ml += 1
            alerta = {
                "timestamp": lectura["timestamp"],
                "maquina": lectura["maquina"],
                "temperatura": lectura["temperatura"],
                "vibracion": lectura["vibracion"],
                "velocidad": lectura["velocidad"],
                "consumo": lectura["consumo"],
                "probabilidad_fallo": round(probabilidad, 4),
                "tipo_alerta": "ANOMALIA_MODELO_ML",
            }
            es.index(index=INDICE_ALERTAS_ML, document=alerta)
            print(f"[ML] Anomalia en {lectura['maquina']} "
                  f"(prob={probabilidad:.2%})")

        if contador % 50 == 0:
            print(f"--- Procesadas {contador} lecturas, "
                  f"{contador_ml} alertas predictivas ---")


if __name__ == "__main__":
    main()
