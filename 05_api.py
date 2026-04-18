# 05_api.py
# ------------------------------------------------------------
# API REST con FastAPI para que los equipos de produccion y
# mantenimiento de SmartManuTech puedan consultar el estado
# de las maquinas y el historial de alertas sin tener que
# acceder directamente a Elasticsearch o Grafana.
#
# Arranque:  uvicorn 05_api:app --reload
# Documentacion automatica en:  http://localhost:8000/docs
# ------------------------------------------------------------

from fastapi import FastAPI, HTTPException
from elasticsearch import Elasticsearch

ES_HOST = "http://localhost:9200"
INDICE_LECTURAS = "lecturas_maquinas"
INDICE_ALERTAS_ML = "alertas_ml"

app = FastAPI(
    title="SmartManuTech - API de monitorizacion IoT",
    description="Sistema de procesamiento Big Data en tiempo real.",
    version="1.0.0",
)

es = Elasticsearch(ES_HOST)


@app.get("/")
def raiz():
    return {
        "sistema": "SmartManuTech - Monitorizacion IoT",
        "version": "1.0.0",
        "endpoints": ["/estado", "/maquina/{id}", "/alertas", "/resumen"],
    }


@app.get("/estado")
def estado():
    """Comprueba que Elasticsearch esta disponible."""
    if not es.ping():
        raise HTTPException(status_code=503,
                            detail="Elasticsearch no disponible")
    return {"estado": "ok", "elasticsearch": "conectado"}


@app.get("/maquina/{id_maquina}")
def ultimas_lecturas_maquina(id_maquina: str, limite: int = 10):
    """Devuelve las ultimas N lecturas de una maquina concreta."""
    consulta = {
        "size": limite,
        "sort": [{"timestamp": {"order": "desc"}}],
        "query": {"term": {"maquina.keyword": id_maquina}},
    }
    try:
        res = es.search(index=INDICE_LECTURAS, body=consulta)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    lecturas = [hit["_source"] for hit in res["hits"]["hits"]]
    return {"maquina": id_maquina, "total": len(lecturas),
            "lecturas": lecturas}


@app.get("/alertas")
def alertas_recientes(limite: int = 20):
    """Alertas detectadas por el modelo ML, mas recientes primero."""
    consulta = {
        "size": limite,
        "sort": [{"timestamp": {"order": "desc"}}],
        "query": {"match_all": {}},
    }
    try:
        res = es.search(index=INDICE_ALERTAS_ML, body=consulta)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    alertas = [hit["_source"] for hit in res["hits"]["hits"]]
    return {"total": len(alertas), "alertas": alertas}


@app.get("/resumen")
def resumen_general():
    """Conteo global de lecturas y alertas por tipo."""
    try:
        total_lecturas = es.count(index=INDICE_LECTURAS)["count"]
    except Exception:
        total_lecturas = 0
    try:
        total_alertas_ml = es.count(index=INDICE_ALERTAS_ML)["count"]
    except Exception:
        total_alertas_ml = 0

    # Agregacion por tipo de alerta en las lecturas
    consulta = {
        "size": 0,
        "aggs": {
            "por_tipo": {
                "terms": {"field": "alertas.keyword", "size": 10}
            }
        },
    }
    try:
        res = es.search(index=INDICE_LECTURAS, body=consulta)
        buckets = res["aggregations"]["por_tipo"]["buckets"]
        alertas_por_tipo = {b["key"]: b["doc_count"] for b in buckets}
    except Exception:
        alertas_por_tipo = {}

    return {
        "total_lecturas": total_lecturas,
        "total_alertas_modelo_ml": total_alertas_ml,
        "alertas_por_tipo": alertas_por_tipo,
    }
