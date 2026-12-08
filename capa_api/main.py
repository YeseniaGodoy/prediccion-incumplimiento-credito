from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from capa_datos.esquemas import SolicitudCredito, RespuestaPrediccion
from capa_negocio.predictor import ServicioPrediccionCredito

servicio_predictor: ServicioPrediccionCredito | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global servicio_predictor
    servicio_predictor = ServicioPrediccionCredito(ruta_modelo="modelo/modelo_credito.joblib")
    yield
    servicio_predictor = None


app = FastAPI(
    title="API de Riesgo Crediticio",
    description="Microservicio de inferencia para predicción de incumplimiento de créditos.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/", tags=["Inicio"])
def inicio():
    """Mensaje de bienvenida que confirma que la API está operativa."""
    return {
        "estado": "API funcionando correctamente",
        "servicio": "API de Riesgo Crediticio",
        "documentacion": "http://127.0.0.1:8000/docs",
        "salud": "http://127.0.0.1:8000/health"
    }


@app.get("/health", tags=["Monitoreo"])
def health_check():
    """Verifica que el servicio y el modelo en memoria estén operativos."""
    if servicio_predictor is None or servicio_predictor.modelo is None:
        raise HTTPException(status_code=503, detail="El modelo no está cargado en memoria.")
    return {
        "estado": "activo",
        "modelo_cargado": True,
        "ruta_artefacto": servicio_predictor.ruta_modelo
    }


@app.post("/predecir", response_model=RespuestaPrediccion, tags=["Inferencia"])
def predecir_incumplimiento(solicitud: SolicitudCredito):
    """Evalúa una solicitud de crédito y retorna la probabilidad de incumplimiento."""
    if servicio_predictor is None:
        raise HTTPException(status_code=503, detail="Servicio de predicción no disponible.")
    try:
        return servicio_predictor.predecir(solicitud)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error interno durante la inferencia: {str(e)}")