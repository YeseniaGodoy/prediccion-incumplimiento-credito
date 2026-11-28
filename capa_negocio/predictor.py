import os
import joblib
import pandas as pd
from capa_datos.esquemas import SolicitudCredito, RespuestaPrediccion


class ServicioPrediccionCredito:
    def __init__(self, ruta_modelo: str = "modelo/modelo_credito.joblib"):
        self.ruta_modelo = ruta_modelo
        self.modelo = self._cargar_modelo()

    def _cargar_modelo(self):
        if not os.path.exists(self.ruta_modelo):
            raise FileNotFoundError(
                f"No se encontró el artefacto del modelo en '{self.ruta_modelo}'. "
                "Ejecute primero 'python entrenamiento.py'."
            )
        return joblib.load(self.ruta_modelo)

    def predecir(self, solicitud: SolicitudCredito) -> RespuestaPrediccion:
        # Convertir el esquema Pydantic en un DataFrame con el orden exacto de columnas
        datos_dict = solicitud.model_dump()
        df_entrada = pd.DataFrame([datos_dict])

        # Inferencia utilizando el pipeline completo (preprocesamiento + modelo)
        clase_predicha = int(self.modelo.predict(df_entrada)[0])
        probabilidad_default = float(self.modelo.predict_proba(df_entrada)[0][1])
        probabilidad_pct = round(probabilidad_default * 100, 2)

        # Reglas de negocio y segmentación de riesgo
        if probabilidad_default < 0.30:
            nivel_riesgo = "BAJO"
            recomendacion = "Aprobación recomendada bajo condiciones estándar."
        elif probabilidad_default < 0.60:
            nivel_riesgo = "MEDIO"
            recomendacion = (
                "Revisión manual requerida: evaluar solicitud de garantía adicional "
                "o ajuste de plazo/monto."
            )
        else:
            nivel_riesgo = "ALTO"
            recomendacion = (
                "Rechazo recomendado por alta probabilidad de incumplimiento."
            )

        etiqueta = (
            "Incumple (Alto Riesgo de Default)"
            if clase_predicha == 1
            else "Cumple (Cliente Elegible)"
        )

        return RespuestaPrediccion(
            clase_predicha=clase_predicha,
            etiqueta_prediccion=etiqueta,
            probabilidad_incumplimiento=round(probabilidad_default, 4),
            probabilidad_incumplimiento_pct=probabilidad_pct,
            nivel_riesgo=nivel_riesgo,
            recomendacion_negocio=recomendacion
        )