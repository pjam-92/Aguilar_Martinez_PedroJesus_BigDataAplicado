# 01_productor_sensores.py
# ------------------------------------------------------------
# Simula los sensores IoT de las maquinas de SmartManuTech y
# envia las lecturas a un topic de Kafka en tiempo real.
# Cada maquina reporta: temperatura, vibracion, velocidad de
# produccion y consumo de energia.
# ------------------------------------------------------------

import json
import random
import time
from datetime import datetime
from kafka import KafkaProducer

# --- Configuracion ---
KAFKA_SERVER = "localhost:9092"
TOPIC = "sensores_maquinas"

# Las 5 maquinas que tiene SmartManuTech en su planta
MAQUINAS = ["M-01", "M-02", "M-03", "M-04", "M-05"]

# Valores normales aproximados de cada sensor (basado en rangos
# tipicos para maquinaria industrial)
RANGOS_NORMALES = {
    "temperatura": (55, 75),      # grados Celsius
    "vibracion": (0.2, 1.5),      # mm/s
    "velocidad": (80, 120),       # piezas/minuto
    "consumo": (400, 600),        # kWh
}

# Probabilidad de generar una lectura anomala (simula fallos)
PROB_ANOMALIA = 0.05


def generar_lectura(maquina):
    """Genera una lectura de los 4 sensores para una maquina."""
    # De vez en cuando metemos una anomalia para que el sistema
    # tenga algo que detectar
    es_anomalia = random.random() < PROB_ANOMALIA

    if es_anomalia:
        # Salimos del rango normal a proposito
        temperatura = round(random.uniform(85, 105), 2)
        vibracion = round(random.uniform(2.5, 4.0), 2)
        velocidad = round(random.uniform(40, 70), 2)
        consumo = round(random.uniform(700, 900), 2)
    else:
        t_min, t_max = RANGOS_NORMALES["temperatura"]
        v_min, v_max = RANGOS_NORMALES["vibracion"]
        p_min, p_max = RANGOS_NORMALES["velocidad"]
        c_min, c_max = RANGOS_NORMALES["consumo"]
        temperatura = round(random.uniform(t_min, t_max), 2)
        vibracion = round(random.uniform(v_min, v_max), 2)
        velocidad = round(random.uniform(p_min, p_max), 2)
        consumo = round(random.uniform(c_min, c_max), 2)

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "maquina": maquina,
        "temperatura": temperatura,
        "vibracion": vibracion,
        "velocidad": velocidad,
        "consumo": consumo,
        # Flag interno, util para entrenar el modelo luego
        "fallo_real": 1 if es_anomalia else 0,
    }


def main():
    print(f"Conectando con Kafka en {KAFKA_SERVER}...")
    productor = KafkaProducer(
        bootstrap_servers=[KAFKA_SERVER],
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    print(f"Productor listo. Enviando al topic '{TOPIC}'.")
    print("Pulsa Ctrl+C para parar.\n")

    contador = 0
    try:
        while True:
            # En cada iteracion enviamos una lectura de cada maquina
            for maquina in MAQUINAS:
                lectura = generar_lectura(maquina)
                productor.send(TOPIC, value=lectura)
                contador += 1
                if contador % 20 == 0:
                    print(f"Enviadas {contador} lecturas. Ultima: {lectura}")

            productor.flush()
            time.sleep(1)  # una tanda por segundo
    except KeyboardInterrupt:
        print(f"\nFinalizado. Total de lecturas enviadas: {contador}")
        productor.close()


if __name__ == "__main__":
    main()
