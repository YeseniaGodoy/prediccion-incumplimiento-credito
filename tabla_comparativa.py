import os
import pandas as pd

RUTA_CSV = os.path.join("reportes", "comparativa_modelos.csv")
RUTA_SALIDA = os.path.join("reportes", "tabla_evaluacion_grupos.csv")


def generar_tabla_comparativa() -> pd.DataFrame:
    if not os.path.exists(RUTA_CSV):
        raise FileNotFoundError(
            f"No se encontró '{RUTA_CSV}'. Ejecuta primero 'python entrenamiento.py'."
        )

    df = pd.read_csv(RUTA_CSV)

    # Mapeo de nombres exactos solicitados en la rúbrica
    modelos_requeridos = {
        "LogisticRegression": "Logistic Regression",
        "RandomForest": "Random Forest",
        "SVC": "SVM"
    }

    tratamientos_requeridos = {
        "1_Sin_Tratamiento": "Ninguno",
        "3_SMOTE": "SMOTE"
    }

    # Filtrar solo los 3 modelos y 2 tratamientos solicitados
    tabla = df[
        df["Modelo"].isin(modelos_requeridos.keys()) &
        df["Tecnica_Balanceo"].isin(tratamientos_requeridos.keys())
    ].copy()

    tabla["Modelo"] = tabla["Modelo"].map(modelos_requeridos)
    tabla["Tratamiento"] = tabla["Tecnica_Balanceo"].map(tratamientos_requeridos)

    columnas_finales = [
        "Modelo",
        "Tratamiento",
        "Accuracy",
        "Precision",
        "Recall",
        "F1_Score",
        "PR_AUC"
    ]

    tabla_final = (
        tabla[columnas_finales]
        .sort_values(by=["Modelo", "Tratamiento"], ascending=[True, True])
        .reset_index(drop=True)
    )

    # Exportar tabla limpia a CSV
    tabla_final.to_csv(RUTA_SALIDA, index=False)
    return tabla_final


if __name__ == "__main__":
    resultado = generar_tabla_comparativa()
    print("=" * 75)
    print("TABLA COMPARATIVA DE MODELOS Y TRATAMIENTO DE DESBALANCEO")
    print("=" * 75)
    print(resultado.to_string(index=False))
    print("=" * 75)
    print(f"[OK] Tabla guardada en '{RUTA_SALIDA}'.")