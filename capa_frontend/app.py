import requests
import streamlit as st

API_URL = "https://prediccion-incumplimiento-credito.onrender.com"

st.set_page_config(
    page_title="Evaluador de Riesgo Crediticio",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Sistema Inteligente de Evaluación de Riesgo Crediticio")
st.markdown(
    "Complete los datos del solicitante para estimar en tiempo real la probabilidad de "
    "incumplimiento de crédito mediante nuestro modelo de Machine Learning."
)

# Verificar estado de la API en la barra lateral
with st.sidebar:
    st.header("Estado del Sistema")
    try:
        resp_health = requests.get(f"{API_URL}/health", timeout=2)
        if resp_health.status_code == 200:
            st.success("API FastAPI: Conectada y Operativa")
        else:
            st.error("API FastAPI: Error de disponibilidad")
    except requests.exceptions.RequestException:
        st.warning("API FastAPI: Desconectada. Inicie uvicorn en el puerto 8000.")

    st.divider()
    st.subheader("Guía de Segmentación")
    st.markdown(
        "- 🟢 **Riesgo Bajo (< 30%)**: Aprobación estándar.\n"
        "- 🟡 **Riesgo Medio (30% - 60%)**: Revisión analítica.\n"
        "- 🔴 **Riesgo Alto (> 60%)**: Rechazo sugerido."
    )

# Formulario de entrada de las 10 variables
with st.form("formulario_credito"):
    st.subheader("📋 Perfil del Solicitante y Condiciones del Crédito")

    col1, col2, col3 = st.columns(3)

    with col1:
        edad = st.slider("Edad (años)", min_value=18, max_value=90, value=34, step=1)
        ingreso_mensual_usd = st.number_input(
            "Ingreso Mensual (USD)", min_value=100.0, max_value=100000.0, value=2500.0, step=100.0
        )
        antiguedad_laboral_anios = st.slider(
            "Antigüedad Laboral (años)", min_value=0.0, max_value=45.0, value=3.5, step=0.5
        )
        tipo_empleo = st.selectbox(
            "Tipo de Empleo",
            options=["Permanente", "Independiente", "Temporal", "Desempleado"]
        )

    with col2:
        monto_credito_usd = st.number_input(
            "Monto de Crédito Solicitado (USD)", min_value=500.0, max_value=500000.0, value=10000.0, step=500.0
        )
        plazo_meses = st.slider(
            "Plazo del Crédito (meses)", min_value=6, max_value=120, value=36, step=6
        )
        tasa_interes_pct = st.slider(
            "Tasa de Interés Anual (%)", min_value=1.0, max_value=60.0, value=15.0, step=0.5
        )

    with col3:
        ratio_deuda_ingreso = st.slider(
            "Ratio Deuda / Ingreso", min_value=0.0, max_value=2.0, value=0.30, step=0.01
        )
        historial_crediticio = st.selectbox(
            "Historial Crediticio",
            options=["Bueno", "Regular", "Limitado", "Malo"]
        )
        garantia = st.selectbox(
            "¿Cuenta con Garantía?",
            options=["Si", "No"]
        )

    enviado = st.form_submit_button("🔍 Evaluar Solicitud de Crédito", use_container_width=True)

if enviado:
    payload = {
        "edad": edad,
        "ingreso_mensual_usd": float(ingreso_mensual_usd),
        "antiguedad_laboral_anios": float(antiguedad_laboral_anios),
        "monto_credito_usd": float(monto_credito_usd),
        "plazo_meses": plazo_meses,
        "tasa_interes_pct": float(tasa_interes_pct),
        "ratio_deuda_ingreso": float(ratio_deuda_ingreso),
        "historial_crediticio": historial_crediticio,
        "tipo_empleo": tipo_empleo,
        "garantia": garantia
    }

    try:
        with st.spinner("Consultando motor de riesgo crediticio..."):
            respuesta = requests.post(f"{API_URL}/predecir", json=payload, timeout=10)

        if respuesta.status_code == 200:
            resultado = respuesta.json()
            st.divider()
            st.subheader("📊 Resultado del Análisis de Riesgo")

            m1, m2, m3 = st.columns(3)
            m1.metric("Decisión del Modelo", "NO CUMPLE" if resultado["clase_predicha"] == 1 else "CUMPLE")
            m2.metric("Probabilidad de Incumplimiento", f"{resultado['probabilidad_incumplimiento_pct']:.2f}%")
            m3.metric("Nivel de Riesgo", resultado["nivel_riesgo"])

            # Barra visual de probabilidad
            st.progress(min(max(resultado["probabilidad_incumplimiento"], 0.0), 1.0))

            if resultado["nivel_riesgo"] == "BAJO":
                st.success(f"**Dictamen:** {resultado['etiqueta_prediccion']} — {resultado['recomendacion_negocio']}")
            elif resultado["nivel_riesgo"] == "MEDIO":
                st.warning(f"**Dictamen:** {resultado['etiqueta_prediccion']} — {resultado['recomendacion_negocio']}")
            else:
                st.error(f"**Dictamen:** {resultado['etiqueta_prediccion']} — {resultado['recomendacion_negocio']}")

        elif respuesta.status_code == 422:
            st.error("Error de validación en los datos enviados:")
            st.json(respuesta.json())
        else:
            st.error(f"Error en el servidor ({respuesta.status_code}): {respuesta.text}")

    except requests.exceptions.ConnectionError:
        st.error(
            "No se pudo conectar con la API de FastAPI. Asegúrese de ejecutar: "
            "`uvicorn capa_api.main:app --reload`"
        )