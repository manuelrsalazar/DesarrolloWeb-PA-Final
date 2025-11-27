import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

import streamlit as st

sns.set(style="whitegrid")

# ==========================================
# 1. Generar dataset (simulación de clientes)
# ==========================================
np.random.seed(42)
n = 500

df = pd.DataFrame({
    "horas_semana": np.random.normal(12, 4, n).clip(1, 30),
    "dispositivo": np.random.choice(["Smart TV", "Laptop", "Móvil", "Tablet"], n),
    "genero_favorito": np.random.choice(
        ["Acción", "Drama", "Comedia", "Documental", "Anime"], n
    ),
    "satisfaccion": np.random.randint(1, 5 + 1, n),
    "quejas": np.random.poisson(0.5, n),
    "dias_activo": np.random.randint(10, 365, n),
    "churn": np.random.choice([0, 1], n, p=[0.75, 0.25])
})

# ==========================================
# 2. Preparar y entrenar el modelo de churn
# ==========================================
y = df["churn"]
X = df.drop("churn", axis=1)

numeric_features = ["horas_semana", "satisfaccion", "quejas", "dias_activo"]
categorical_features = ["dispositivo", "genero_favorito"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ]
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

clf.fit(X_train, y_train)

# ==========================================
# 3. Función de predicción de churn
# ==========================================
def predecir_churn(horas_semana, dispositivo, genero_favorito,
                   satisfaccion, quejas, dias_activo):
    input_df = pd.DataFrame({
        "horas_semana": [horas_semana],
        "dispositivo": [dispositivo],
        "genero_favorito": [genero_favorito],
        "satisfaccion": [int(satisfaccion)],
        "quejas": [int(quejas)],
        "dias_activo": [int(dias_activo)],
    })

    pred = clf.predict(input_df)[0]
    prob = clf.predict_proba(input_df)[0][1]

    texto = (
        "El usuario probablemente CANCELARÁ el servicio (churn = 1)."
        if pred == 1 else
        "El usuario probablemente NO cancelará el servicio (churn = 0)."
    )
    prob_texto = f"Probabilidad estimada de churn: {prob:.2f}"
    return texto, prob_texto

# ==========================================
# 4. Interfaz Web con Streamlit
# ==========================================
st.set_page_config(page_title="StreamPlus - Churn", layout="wide")

st.title("StreamPlus - App Web de Satisfacción y Churn")
st.write(
    "Aplicación web en Python para analizar el dataset y "
    "predecir si un usuario cancelará el servicio."
)

# Creamos pestañas
tab_estadisticas, tab_graficos, tab_prediccion = st.tabs(
    ["📊 Estadísticas del dataset", "📈 Gráficos importantes", "🤖 Predicción de churn"]
)

# -----------------------------
# Pestaña 1: Estadísticas
# -----------------------------
with tab_estadisticas:
    st.subheader("Estadísticas descriptivas del dataset")
    st.write("Vista general del dataset simulado de clientes de StreamPlus.")
    st.dataframe(df.head())

    st.markdown("### Descriptivos numéricos")
    st.dataframe(df.describe())

    st.markdown("### Información de tipos de datos")
    info_df = pd.DataFrame({
        "Columna": df.columns,
        "Valores no nulos": df.notnull().sum().values,
        "Tipo de dato": df.dtypes.astype(str).values
    })
    st.dataframe(info_df)

# -----------------------------
# Pestaña 2: Gráficos
# -----------------------------
with tab_graficos:
    st.subheader("Gráficos exploratorios")

    opcion = st.selectbox(
        "Selecciona el gráfico que quieres ver:",
        (
            "Histograma horas_semana",
            "Distribución de dispositivos",
            "Boxplot satisfacción",
            "Churn vs quejas",
        )
    )

    if opcion == "Histograma horas_semana":
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(df["horas_semana"], kde=True, ax=ax)
        ax.set_title("Histograma de horas por semana")
        ax.set_xlabel("Horas por semana")
        ax.set_ylabel("Frecuencia")
        st.pyplot(fig)

    elif opcion == "Distribución de dispositivos":
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(x="dispositivo", data=df, ax=ax)
        ax.set_title("Distribución de dispositivos")
        ax.set_xlabel("Dispositivo")
        ax.set_ylabel("Cantidad de usuarios")
        st.pyplot(fig)

    elif opcion == "Boxplot satisfacción":
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(y="satisfaccion", data=df, ax=ax)
        ax.set_title("Boxplot de satisfacción")
        ax.set_ylabel("Nivel de satisfacción")
        st.pyplot(fig)

    elif opcion == "Churn vs quejas":
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(x="churn", y="quejas", data=df, ax=ax)
        ax.set_title("Número de quejas según churn")
        ax.set_xlabel("Churn (0 = sigue, 1 = cancela)")
        ax.set_ylabel("Número de quejas")
        st.pyplot(fig)

# -----------------------------
# Pestaña 3: Predicción de churn
# -----------------------------
with tab_prediccion:
    st.subheader("Predice si un usuario cancelará el servicio")

    col1, col2 = st.columns(2)

    with col1:
        horas_semana = st.slider("Horas de visualización por semana", 1, 30, 10)
        dispositivo = st.selectbox(
            "Dispositivo principal",
            ["Smart TV", "Laptop", "Móvil", "Tablet"]
        )
        genero_favorito = st.selectbox(
            "Género favorito",
            ["Acción", "Drama", "Comedia", "Documental", "Anime"]
        )

    with col2:
        satisfaccion = st.slider("Satisfacción (1 a 5)", 1, 5, 3)
        quejas = st.slider("Número de quejas registradas", 0, 10, 0)
        dias_activo = st.slider("Días activo en la plataforma", 10, 365, 100)

    if st.button("Predecir churn"):
        texto, prob_texto = predecir_churn(
            horas_semana, dispositivo, genero_favorito,
            satisfaccion, quejas, dias_activo
        )
        st.success(texto)
        st.info(prob_texto)
