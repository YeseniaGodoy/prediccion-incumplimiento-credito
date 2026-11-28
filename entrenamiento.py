import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.under_sampling import RandomUnderSampler

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURACIÓN DE RUTAS Y VARIABLES
# ==============================================================================
RUTA_DATASET = "DataSet2.xlsx"
HOJA_EXCEL = "Finanzas_Credito"
DIR_REPORTES = "reportes"
DIR_MODELO = "modelo"
RUTA_MODELO_SALIDA = os.path.join(DIR_MODELO, "modelo_credito.joblib")

VARS_NUMERICAS = [
    "edad",
    "ingreso_mensual_usd",
    "antiguedad_laboral_anios",
    "monto_credito_usd",
    "plazo_meses",
    "tasa_interes_pct",
    "ratio_deuda_ingreso"
]

VARS_CATEGORICAS = [
    "historial_crediticio",
    "tipo_empleo",
    "garantia"
]

TARGET = "incumplimiento"

os.makedirs(DIR_REPORTES, exist_ok=True)
os.makedirs(DIR_MODELO, exist_ok=True)


def ejecutar_eda(df: pd.DataFrame) -> None:
    """Realiza análisis exploratorio, correlación e importancia de características."""
    print("=" * 80)
    print("1. ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print("=" * 80)
    print(f"Dimensiones del dataset: {df.shape[0]} filas x {df.shape[1]} columnas")
    print(f"Valores nulos totales: {df.isnull().sum().sum()}")
    print("\n--- Estadísticas Descriptivas (Variables Numéricas) ---")
    print(df[VARS_NUMERICAS].describe().round(2).to_string())

    dist_clases = df[TARGET].value_counts(normalize=True) * 100
    print("\n--- Distribución de la Variable Objetivo ---")
    print(f"0 (Cumple):   {dist_clases[0]:.2f}% ({df[TARGET].value_counts()[0]} registros)")
    print(f"1 (Incumple): {dist_clases[1]:.2f}% ({df[TARGET].value_counts()[1]} registros)")

    # Gráfico 1: Distribución de Clases
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x=TARGET, data=df, palette=["#2b5c8f", "#d95f02"])
    plt.title("Distribución de Clases - Incumplimiento de Crédito", fontsize=13, fontweight="bold")
    plt.xlabel("Incumplimiento (0 = Cumple, 1 = Incumple)")
    plt.ylabel("Cantidad de Solicitudes")
    for p in ax.patches:
        porcentaje = f"{100 * p.get_height() / len(df):.2f}%"
        ax.annotate(
            f"{int(p.get_height())} ({porcentaje})",
            (p.get_x() + p.get_width() / 2.0, p.get_height()),
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_REPORTES, "01_distribucion_clases.png"), dpi=300)
    plt.close()

    # Gráfico 2: Matriz de Correlación Numérica
    plt.figure(figsize=(10, 8))
    corr_matrix = df[VARS_NUMERICAS + [TARGET]].corr()
    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
        vmin=-1, vmax=1, linewidths=0.5, square=True
    )
    plt.title("Matriz de Correlación (Variables Numéricas vs Target)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_REPORTES, "02_matriz_correlacion.png"), dpi=300)
    plt.close()

    # Gráfico 3: Importancia de Características (Random Forest preliminar)
    X_temp = pd.get_dummies(df[VARS_NUMERICAS + VARS_CATEGORICAS], drop_first=True)
    y_temp = df[TARGET]
    rf_exploratorio = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    rf_exploratorio.fit(X_temp, y_temp)

    importancias = pd.Series(
        rf_exploratorio.feature_importances_, index=X_temp.columns
    ).sort_values(ascending=True)

    plt.figure(figsize=(10, 6))
    importancias.plot(kind="barh", color="#1b7837")
    plt.title("Importancia de Características (Random Forest)", fontsize=13, fontweight="bold")
    plt.xlabel("Importancia Relativa (Gini)")
    plt.tight_layout()
    plt.savefig(os.path.join(DIR_REPORTES, "03_importancia_caracteristicas.png"), dpi=300)
    plt.close()

    print(f"\n[OK] Gráficos exploratorios guardados en '{DIR_REPORTES}/'.")


def construir_preprocesador() -> ColumnTransformer:
    """Construye el transformador de columnas numéricas y categóricas."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), VARS_NUMERICAS),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), VARS_CATEGORICAS),
        ],
        remainder="drop"
    )


def entrenar_y_evaluar(df: pd.DataFrame) -> None:
    """Ejecuta el split estratificado, entrena los escenarios y guarda el mejor pipeline."""
    print("\n" + "=" * 80)
    print("2. PREPROCESAMIENTO, BALANCEO Y ENTRENAMIENTO DE MODELOS")
    print("=" * 80)

    X = df[VARS_NUMERICAS + VARS_CATEGORICAS].copy()
    y = df[TARGET].copy()

    # División estratificada 80% entrenamiento / 20% prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train set: {X_train.shape[0]} filas | Test set: {X_test.shape[0]} filas")

    # Definición de modelos base
    def obtener_modelos(usar_class_weight: bool = False):
        cw = "balanced" if usar_class_weight else None
        modelos = {
            "LogisticRegression": LogisticRegression(
                max_iter=1000, random_state=42, class_weight=cw
            ),
            "DecisionTree": DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=20, random_state=42, class_weight=cw
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=10,
                random_state=42, n_jobs=-1, class_weight=cw
            ),
            "SVC": SVC(
                C=1.0, kernel="rbf", probability=True, random_state=42, class_weight=cw
            ),
        }
        # KNeighborsClassifier no soporta class_weight nativo
        if not usar_class_weight:
            modelos["KNeighbors"] = KNeighborsClassifier(n_neighbors=11, weights="distance", n_jobs=-1)
        return modelos

    # Definición de los 5 escenarios requeridos
    escenarios = [
        ("1_Sin_Tratamiento", None, False),
        ("2_RandomOverSampler", RandomOverSampler(random_state=42), False),
        ("3_SMOTE", SMOTE(random_state=42), False),
        ("4_RandomUnderSampler", RandomUnderSampler(random_state=42), False),
        ("5_ClassWeight_Balanced", None, True),
    ]

    resultados = []
    pipelines_entrenados = {}

    for nombre_escenario, sampler, usar_cw in escenarios:
        print(f"\n>>> Evaluando Escenario: {nombre_escenario}")
        modelos_escenario = obtener_modelos(usar_class_weight=usar_cw)

        for nombre_modelo, clasificador in modelos_escenario.items():
            id_combinacion = f"{nombre_modelo} | {nombre_escenario}"

            # Construcción del pipeline de imblearn (evita fuga de datos en test)
            pasos = [("preprocesador", construir_preprocesador())]
            if sampler is not None:
                pasos.append(("balanceador", sampler))
            pasos.append(("clasificador", clasificador))

            pipeline = ImbPipeline(steps=pasos)
            pipeline.fit(X_train, y_train)

            # Predicciones sobre el conjunto de prueba intacto
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]

            # Cálculo de métricas
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            roc_auc = roc_auc_score(y_test, y_proba)
            pr_auc = average_precision_score(y_test, y_proba)
            cm = confusion_matrix(y_test, y_pred)

            print(
                f"  - {nombre_modelo:<18} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f} | "
                f"Recall: {rec:.4f} | Precision: {prec:.4f} | ROC-AUC: {roc_auc:.4f}"
            )
            print(f"    Matriz Confusión: TN={cm[0,0]}, FP={cm[0,1]}, FN={cm[1,0]}, TP={cm[1,1]}")

            resultados.append({
                "Modelo": nombre_modelo,
                "Tecnica_Balanceo": nombre_escenario,
                "PR_AUC": round(pr_auc, 4),
                "F1_Score": round(f1, 4),
                "Recall": round(rec, 4),
                "Precision": round(prec, 4),
                "ROC_AUC": round(roc_auc, 4),
                "Accuracy": round(acc, 4),
                "TN": int(cm[0, 0]),
                "FP": int(cm[0, 1]),
                "FN": int(cm[1, 0]),
                "TP": int(cm[1, 1]),
                "ID_Pipeline": id_combinacion
            })

            pipelines_entrenados[id_combinacion] = pipeline

    # ==========================================================================
    # TABLA COMPARATIVA Y SELECCIÓN DEL MODELO GANADOR
    # ==========================================================================
    df_resultados = pd.DataFrame(resultados).sort_values(
        by=["PR_AUC", "F1_Score", "Recall"], ascending=[False, False, False]
    ).reset_index(drop=True)

    ruta_csv = os.path.join(DIR_REPORTES, "comparativa_modelos.csv")
    df_resultados.drop(columns=["ID_Pipeline"]).to_csv(ruta_csv, index=False)

    print("\n" + "=" * 80)
    print("3. TABLA COMPARATIVA DE RESULTADOS (TOP 10 POR PR-AUC Y F1-SCORE)")
    print("=" * 80)
    cols_mostrar = ["Modelo", "Tecnica_Balanceo", "PR_AUC", "F1_Score", "Recall", "Precision", "ROC_AUC"]
    print(df_resultados[cols_mostrar].head(10).to_string(index=False))
    print(f"\n[OK] Tabla completa exportada a '{ruta_csv}'.")

    # Selección automática del mejor pipeline
    ganador_row = df_resultados.iloc[0]
    mejor_id = ganador_row["ID_Pipeline"]
    mejor_pipeline = pipelines_entrenados[mejor_id]

    joblib.dump(mejor_pipeline, RUTA_MODELO_SALIDA)
    print(f"\n[OK] Mejor pipeline serializado exitosamente en '{RUTA_MODELO_SALIDA}'.")

    # ==========================================================================
    # CONCLUSIONES AUTOMÁTICAS DE NEGOCIO Y TÉCNICAS
    # ==========================================================================
    mejor_tecnica = df_resultados.groupby("Tecnica_Balanceo")["PR_AUC"].mean().idxmax()
    print("\n" + "=" * 80)
    print("4. CONCLUSIONES AUTOMÁTICAS Y RECOMENDACIONES DE NEGOCIO")
    print("=" * 80)
    print(f"1. MODELO GANADOR: {ganador_row['Modelo']} con estrategia '{ganador_row['Tecnica_Balanceo']}'.")
    print(
        f"   Métricas en Test -> PR-AUC: {ganador_row['PR_AUC']:.4f} | "
        f"F1-Score: {ganador_row['F1_Score']:.4f} | Recall: {ganador_row['Recall']:.4f} | "
        f"Precision: {ganador_row['Precision']:.4f}."
    )
    print(
        f"2. IMPACTO DEL BALANCEO: En promedio global entre algoritmos, la técnica '{mejor_tecnica}' "
        f"obtuvo el mejor desempeño en área bajo la curva Precisión-Recall (PR-AUC)."
    )
    print(
        "3. RECOMENDACIONES DE NEGOCIO PARA ORIGINACIÓN DE CRÉDITOS:\n"
        "   - Priorizar PR-AUC y F1-Score permite capturar la mayor proporción de morosos reales (Recall)\n"
        "     sin rechazar excesivamente a clientes buenos (evitando costo de oportunidad por Falsos Positivos).\n"
        "   - Implementar política de aprobación por niveles de probabilidad de incumplimiento:\n"
        "     * Riesgo Bajo (< 30%): Aprobación automática con tasa estándar.\n"
        "     * Riesgo Medio (30% - 60%): Revisión manual por analista, solicitud de garantía o reducción de monto.\n"
        "     * Riesgo Alto (> 60%): Rechazo automático o exigencia de codeudor/garantía real."
    )
    print("=" * 80)


if __name__ == "__main__":
    if not os.path.exists(RUTA_DATASET):
        raise FileNotFoundError(
            f"No se encontró el archivo '{RUTA_DATASET}' en el directorio actual."
        )
    dataframe = pd.read_excel(RUTA_DATASET, sheet_name=HOJA_EXCEL)
    ejecutar_eda(dataframe)
    entrenar_y_evaluar(dataframe)