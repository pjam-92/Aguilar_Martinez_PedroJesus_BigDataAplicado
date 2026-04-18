# 03_entrenar_modelo.py
# ------------------------------------------------------------
# Entrena un modelo de clasificacion con Spark MLlib para
# detectar anomalias (fallos) en las maquinas a partir de las
# lecturas de los sensores.
# Se usa un Random Forest Classifier.
# El dataset lo generamos sinteticamente aqui mismo (con los
# mismos rangos que usa el productor) porque no tenemos acceso
# a datos reales de SmartManuTech.
# ------------------------------------------------------------

import os
import sys
import pickle
import numpy as np

# Configuracion de Hadoop para Windows
if sys.platform == "win32":
    hadoop_home = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hadoop")
    os.environ["HADOOP_HOME"] = hadoop_home
    os.environ["PATH"] += os.pathsep + os.path.join(hadoop_home, "bin")
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import random
from pyspark.sql import SparkSession
from pyspark.sql.types import (StructType, StructField, DoubleType,
                                IntegerType, StringType)
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import (BinaryClassificationEvaluator,
                                    MulticlassClassificationEvaluator)

# --- Inicializar Spark ---
spark = (SparkSession.builder
         .appName("SmartManuTech - Entrenamiento deteccion anomalias")
         .master("local[*]")
         .config("spark.driver.memory", "2g")
         .getOrCreate())

spark.sparkContext.setLogLevel("WARN")
print("Spark inicializado.")


# --- Generacion de datos historicos sinteticos ---
# La empresa no nos cede datos reales. Generamos un dataset
# representativo de 30.000 lecturas con un 7% de fallos reales.
def generar_dataset(n=30000, prob_fallo=0.07):
    datos = []
    maquinas = ["M-01", "M-02", "M-03", "M-04", "M-05"]
    for _ in range(n):
        es_fallo = random.random() < prob_fallo
        maquina = random.choice(maquinas)
        if es_fallo:
            # Los fallos tienen valores mas altos pero con cierto solape
            temp = random.gauss(82, 8)
            vib = random.gauss(2.3, 0.6)
            vel = random.gauss(72, 10)
            con = random.gauss(670, 70)
        else:
            temp = random.gauss(65, 6)
            vib = random.gauss(0.9, 0.4)
            vel = random.gauss(100, 10)
            con = random.gauss(500, 50)
        datos.append((maquina, temp, vib, vel, con, 1 if es_fallo else 0))
    return datos


random.seed(42)
datos = generar_dataset()

esquema = StructType([
    StructField("maquina", StringType(), True),
    StructField("temperatura", DoubleType(), True),
    StructField("vibracion", DoubleType(), True),
    StructField("velocidad", DoubleType(), True),
    StructField("consumo", DoubleType(), True),
    StructField("fallo", IntegerType(), True),
])

df = spark.createDataFrame(datos, schema=esquema)
print(f"Dataset generado: {df.count()} registros.")
df.groupBy("fallo").count().show()


# --- Preparacion de features ---
# Juntamos las 4 variables numericas en un unico vector para MLlib
ensamblador = VectorAssembler(
    inputCols=["temperatura", "vibracion", "velocidad", "consumo"],
    outputCol="features",
)
df_preparado = ensamblador.transform(df).select("features", "fallo")

# Division train/test
train, test = df_preparado.randomSplit([0.8, 0.2], seed=42)
print(f"Train: {train.count()} | Test: {test.count()}")


# --- Entrenamiento Random Forest con Spark MLlib ---
rf = RandomForestClassifier(
    labelCol="fallo",
    featuresCol="features",
    numTrees=50,
    maxDepth=8,
    seed=42,
)
print("Entrenando Random Forest...")
modelo = rf.fit(train)


# --- Evaluacion ---
predicciones = modelo.transform(test)

evaluador_auc = BinaryClassificationEvaluator(
    labelCol="fallo",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC",
)
auc = evaluador_auc.evaluate(predicciones)

evaluador_acc = MulticlassClassificationEvaluator(
    labelCol="fallo",
    predictionCol="prediction",
    metricName="accuracy",
)
accuracy = evaluador_acc.evaluate(predicciones)

evaluador_f1 = MulticlassClassificationEvaluator(
    labelCol="fallo",
    predictionCol="prediction",
    metricName="f1",
)
f1 = evaluador_f1.evaluate(predicciones)

print("\n--- Resultados del modelo ---")
print(f"Accuracy: {accuracy:.4f}")
print(f"F1 score: {f1:.4f}")
print(f"AUC:      {auc:.4f}")

# Matriz de confusion
print("\nMatriz de confusion:")
(predicciones.groupBy("fallo", "prediction").count()
 .orderBy("fallo", "prediction").show())

# Importancia de variables
print("Importancia de las variables:")
nombres = ["temperatura", "vibracion", "velocidad", "consumo"]
for nombre, imp in zip(nombres, modelo.featureImportances):
    print(f"  {nombre}: {imp:.4f}")


# --- Guardar el modelo ---
# Extraemos los datos de train para reentrenar con scikit-learn y
# poder guardar con pickle, que es compatible con Windows sin
# necesitar permisos especiales del sistema de ficheros de Hadoop.
print("\nExtrayendo datos para guardar el modelo...")
datos_train = train.collect()
X_tr = np.array([row.features.toArray() for row in datos_train])
y_tr = np.array([row.fallo for row in datos_train])

from sklearn.ensemble import RandomForestClassifier as SklearnRF
modelo_pkl = SklearnRF(n_estimators=50, max_depth=8, random_state=42)
modelo_pkl.fit(X_tr, y_tr)

ruta_modelo = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "modelo_rf_anomalias.pkl")
with open(ruta_modelo, "wb") as f:
    pickle.dump(modelo_pkl, f)

print(f"Modelo guardado en: {ruta_modelo}")

spark.stop()
print("Proceso completado.")
