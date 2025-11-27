import streamlit as st
import pickle
import json
import numpy as np
import pandas as pd

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import Birch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score, davies_bouldin_score

import plotly.express as px

# ==========================
# CONFIGURACIÓN BÁSICA APP
# ==========================
st.set_page_config(page_title="Supervisado vs No Supervisado", layout="wide")
st.title("Modelos de Aprendizaje: Supervisado vs No Supervisado")
st.write("Modelos asignados en este proyecto:")
st.write("- **BaggingClassifier (Aprendizaje Supervisado, Clasificación)**")
st.write("- **Birch (Aprendizaje No Supervisado, Clustering)**")

# ==========================
# 3.1. CARGA DE DATOS
# ==========================
st.subheader("3.1. Dataset cargado")

data = datasets.load_iris()
X = data.data
y = data.target

# ✅ Nombres traducidos al español
nombres_caracteristicas = [
    "Largo del sépalo (cm)",
    "Ancho del sépalo (cm)",
    "Largo del pétalo (cm)",
    "Ancho del pétalo (cm)"
]

nombres_clases = ["Setosa", "Versicolor", "Virginica"]

df = pd.DataFrame(X, columns=nombres_caracteristicas)
df["Etiqueta"] = y
df["Nombre de la flor"] = df["Etiqueta"].map({0: "Setosa", 1: "Versicolor", 2: "Virginica"})

st.write("Vista previa de datos:")
st.dataframe(df)

st.write("Dimensión de X:", X.shape)
st.write("Dimensión de y:", y.shape)

# ==========================
# SELECTOR DE MODO
# ==========================
modo = st.sidebar.selectbox("Elige el modo a ejecutar", ["Modo Supervisado", "Modo No Supervisado"])

# ==========================
# 3.2. MODO SUPERVISADO
# ==========================
if modo == "Modo Supervisado":
    st.header("3.2. Clasificación (BaggingClassifier)")

    # 🔹 Dividir 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 🔹 Crear y entrenar modelo
    modelo_base = DecisionTreeClassifier(random_state=42)
    modelo_sup = BaggingClassifier(
        estimator=modelo_base,
        n_estimators=10,
        random_state=42
    )
    modelo_sup.fit(X_train, y_train)

    y_pred = modelo_sup.predict(X_test)

    # 🔹 Calcular métricas
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_score_val = f1_score(y_test, y_pred, average="macro", zero_division=0)

    # 🔹 Mostrar métricas
    st.subheader("Métricas del modelo")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy:.4f}")
    c2.metric("Precision", f"{precision:.4f}")
    c3.metric("Recall", f"{recall:.4f}")
    c4.metric("F1-Score", f"{f1_score_val:.4f}")

    # 🔹 Prueba manual
    st.subheader("Probar con datos manuales")

    entrada_usuario = []
    for i, feature in enumerate(nombres_caracteristicas):
        min_val = float(df[feature].min())
        max_val = float(df[feature].max())
        valor = st.slider(feature, min_val, max_val, float(df[feature].mean()))
        entrada_usuario.append(valor)

    if st.button("Predecir"):
        clase = int(modelo_sup.predict([entrada_usuario])[0])
        nombre = nombres_clases[clase]
        st.success(f"🌿 La flor pertenece a: **{nombre}**")

        # 🔹 Exportar JSON
        json_sup = {
            "model_type": "Supervised",
            "model_name": "BaggingClassifier",
            "metrics": {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score_val
            },
            "current_prediction": {
                "input": entrada_usuario,
                "output_class": clase,
                "output_label": nombre
            }
        }

        st.download_button("Descargar JSON", json.dumps(json_sup, indent=2), "clasificacion.json", "application/json")

        # 🔹 Descargar modelo .pkl
        st.download_button("Descargar Modelo (.pkl)", pickle.dumps(modelo_sup), "bagging.pkl", "application/octet-stream")


# ==========================
# 3.3. MODO NO SUPERVISADO
# ==========================
if modo == "Modo No Supervisado":
    st.header("3.3. Clustering (Birch)")
    
    n_clusters = st.sidebar.slider("Número de grupos", 2, 6, 3)

    modelo_unsup = Birch(n_clusters=n_clusters)
    etiquetas_cluster = modelo_unsup.fit_predict(X)

    silhouette = silhouette_score(X, etiquetas_cluster)
    dbi = davies_bouldin_score(X, etiquetas_cluster)

    # 🔹 Mostrar métricas
    st.subheader("Métricas del clustering")
    c1, c2 = st.columns(2)
    c1.metric("Silhouette", f"{silhouette:.4f}")
    c2.metric("Davies-Bouldin", f"{dbi:.4f}")

    # 🔹 Graficar clusters
    df_cluster = pd.DataFrame(X, columns=nombres_caracteristicas)
    df_cluster["Cluster"] = etiquetas_cluster.astype(str)

    fig = px.scatter(
        df_cluster,
        x=nombres_caracteristicas[0],
        y=nombres_caracteristicas[2],
        color="Cluster",
        title="Agrupación generada por Birch"
    )

    st.plotly_chart(fig, width="stretch")

    # 🔹 Descargar modelo clustering y JSON
    json_cluster = {
        "model_type": "Unsupervised",
        "algorithm": "Birch",
        "parameters": {
            "n_clusters": n_clusters,
            "threshold": modelo_unsup.threshold,
            "branching_factor": modelo_unsup.branching_factor
        },
        "metrics": {
            "silhouette_score": silhouette,
            "davies_bouldin": dbi
        },
        "cluster_labels": etiquetas_cluster.tolist()
    }

    st.download_button("Descargar JSON Clusters", json.dumps(json_cluster, indent=2), "clusters.json", "application/json")

    st.download_button("Descargar Modelo Clustering (.pkl)", pickle.dumps(modelo_unsup), "birch.pkl", "application/octet-stream")
