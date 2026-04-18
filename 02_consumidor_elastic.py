# 02_consumidor_elastic.py
# ------------------------------------------------------------
# Lee las lecturas de los sensores desde Kafka, aplica reglas
# simples de alerta (umbrales) y almacena cada lectura en
# Elasticsearch para poder consultarla luego desde Grafana.
# ------------------------------------------------------------

import json
from kafka import KafkaConsumer
from elasticsearch import Elasticsearch

# --- Configuracion ---
KAFKA_SERVER = "localhost:9092"
TOPIC = "sensores_maquinas"
ES_HOST = "http://localhost:9200"
INDICE = "lecturas_maquinas"

# Umbrales para las alertas por reglas (los 4 primeros avisos)
# La quinta alerta es la de anomalia del modelo ML (ver script 04)
UMBRAL_TEMPERATURA = 80      # por encima -> sobrecalentamiento
UMBRAL_VIBRACION = 2.0       # por encima -> desgaste mecanico
UMBRAL_VELOCIDAD_MIN = 75    # por debajo -> cuello de botella
UMBRAL_CONSUMO = 650         # por encima -> pico energetico


def comprobar_alertas(lectura):
    """Devuelve una lista con los tipos de alerta activados."""
    alertas = []
    if lectura["temperatura"] > UMBRAL_TEMPERATURA:
        alertas.append("TEMPERATURA_ALTA")
    if lectura["vibracion"] > UMBRAL_VIBRACION:
        alertas.append("VIBRACION_EXCESIVA")
    if lectura["velocidad"] < UMBRAL_VELOCIDAD_MIN:
        alertas.append("VELOCIDAD_BAJA")
    if lectura["consumo"] > UMBRAL_CONSUMO:
        alertas.append("CONSUMO_ELEVADO")
    return alertas


def main():
    # Conexion a Elasticsearch
    print(f"Conectando con Elasticsearch en {ES_HOST}...")
    es = Elasticsearch(ES_HOST, verify_certs=False)
    try:
        es.info()
        print("Conectado a Elasticsearch.")
    except Exception as e:
        print(f"No se ha podido conectar con Elasticsearch: {e}")
        return
    print("Conectado a Elasticsearch.")

    # Nos suscribimos al topic de Kafka
    print(f"Conectando con Kafka en {KAFKA_SERVER}...")
    consumidor = KafkaConsumer(
        TOPIC,
        bootstrap_servers=[KAFKA_SERVER],
        auto_offset_reset="latest",
        group_id="grupo_elastic",
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
    )
    print(f"Consumidor suscrito al topic '{TOPIC}'.\n")

    contador = 0
    contador_alertas = 0
    for mensaje in consumidor:
        lectura = mensaje.value

        # Aplicamos las reglas de alerta
        alertas = comprobar_alertas(lectura)
        lectura["alertas"] = alertas
        lectura["tiene_alerta"] = len(alertas) > 0

        # Guardamos en Elasticsearch
        es.index(index=INDICE, document=lectura)

        contador += 1
        if alertas:
            contador_alertas += 1
            print(f"ALERTA en {lectura['maquina']}: {alertas} "
                  f"(T={lectura['temperatura']}, V={lectura['vibracion']}, "
                  f"Vel={lectura['velocidad']}, C={lectura['consumo']})")

        if contador % 50 == 0:
            print(f"--- Procesadas {contador} lecturas, "
                  f"{contador_alertas} con alertas ---")


if __name__ == "__main__":
    main()
