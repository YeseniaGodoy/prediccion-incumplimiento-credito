from typing import Literal
from pydantic import BaseModel, Field


class SolicitudCredito(BaseModel):
    edad: int = Field(
        ..., ge=18, le=100, description="Edad del solicitante en años (18 a 100)"
    )
    ingreso_mensual_usd: float = Field(
        ..., gt=0, le=1000000, description="Ingreso mensual comprobable en USD"
    )
    antiguedad_laboral_anios: float = Field(
        ..., ge=0, le=60, description="Años de antigüedad en el empleo actual"
    )
    monto_credito_usd: float = Field(
        ..., gt=0, le=2000000, description="Monto de crédito solicitado en USD"
    )
    plazo_meses: int = Field(
        ..., ge=1, le=360, description="Plazo de pago del crédito en meses"
    )
    tasa_interes_pct: float = Field(
        ..., ge=0.1, le=100.0, description="Tasa de interés anual en porcentaje"
    )
    ratio_deuda_ingreso: float = Field(
        ..., ge=0.0, le=5.0, description="Relación deuda total sobre ingresos (ej. 0.35)"
    )
    historial_crediticio: Literal["Bueno", "Limitado", "Regular", "Malo"] = Field(
        ..., description="Calificación del historial crediticio"
    )
    tipo_empleo: Literal["Permanente", "Temporal", "Independiente", "Desempleado"] = Field(
        ..., description="Modalidad laboral del solicitante"
    )
    garantia: Literal["No", "Si"] = Field(
        ..., description="Indica si el solicitante ofrece garantía respaldatoria"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "edad": 35,
                "ingreso_mensual_usd": 2800.0,
                "antiguedad_laboral_anios": 4.5,
                "monto_credito_usd": 8500.0,
                "plazo_meses": 24,
                "tasa_interes_pct": 14.5,
                "ratio_deuda_ingreso": 0.28,
                "historial_crediticio": "Bueno",
                "tipo_empleo": "Permanente",
                "garantia": "Si"
            }
        }
    }


class RespuestaPrediccion(BaseModel):
    clase_predicha: int = Field(
        ..., description="0 = Cumple (Aprobar), 1 = Incumple (Riesgo de Default)"
    )
    etiqueta_prediccion: str = Field(
        ..., description="Descripción legible de la predicción"
    )
    probabilidad_incumplimiento: float = Field(
        ..., ge=0.0, le=1.0, description="Probabilidad estimada de incumplimiento (0 a 1)"
    )
    probabilidad_incumplimiento_pct: float = Field(
        ..., ge=0.0, le=100.0, description="Probabilidad estimada en porcentaje"
    )
    nivel_riesgo: Literal["BAJO", "MEDIO", "ALTO"] = Field(
        ..., description="Segmentación de riesgo crediticio"
    )
    recomendacion_negocio: str = Field(
        ..., description="Acción sugerida para el comité o motor de originación"
    )