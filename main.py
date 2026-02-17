# ==============================
# 1. IMPORTACIÓN DE LIBRERÍAS
# ==============================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==============================
# 2. CARGA DEL DATASET
# ==============================

df = pd.read_csv("dataset_estudiantes.csv", sep=',')

# Mostrar primeras filas
print(df.head())

# Información general
print(df.info())

# Estadísticas descriptivas
print(df.describe())

# ==============================
# 3. ANÁLISIS EXPLORATORIO
# ==============================

# Distribución de la nota final
plt.figure(figsize=(6,4))
sns.histplot(df["nota_final"], kde=True)
plt.title("Distribución de la Nota Final")
plt.show()

# Correlación entre variables numéricas
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Matriz de Correlación")
plt.show()

# Relación horas de estudio vs nota final
plt.figure(figsize=(6,4))
sns.scatterplot(x="horas_estudio_semanal", y="nota_final", data=df)
plt.title("Horas de Estudio vs Nota Final")
plt.show()


# ==============================
# 4. PREPROCESAMIENTO
# ==============================

# Separar variables predictoras y objetivos
X = df.drop(["nota_final", "aprobado"], axis=1)
y_reg = df["nota_final"]      # Para regresión
y_clf = df["aprobado"]        # Para clasificación

# Identificar columnas numéricas y categóricas
columnas_numericas = X.select_dtypes(include=["int64", "float64"]).columns
columnas_categoricas = X.select_dtypes(include=["object", "bool"]).columns

# Transformaciones
transformador = ColumnTransformer([
    ("num", StandardScaler(), columnas_numericas),
    ("cat", OneHotEncoder(drop="first"), columnas_categoricas)
])


# ==============================
# 5. MODELO DE REGRESIÓN
# ==============================
# División datos
X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

modelo_regresion = Pipeline([
    ("preprocesamiento", transformador),
    ("modelo", RandomForestRegressor(random_state=42))
])

# Entrenamiento
modelo_regresion.fit(X_train, y_train_reg)

# Predicciones
y_pred_reg = modelo_regresion.predict(X_test)

print("Evaluación del modelo de regresión:")
print("MAE:", mean_absolute_error(y_test_reg, y_pred_reg))
print("MSE:", mean_squared_error(y_test_reg, y_pred_reg))
print("R2:", r2_score(y_test_reg, y_pred_reg))

# ==============================
# 6. MODELO DE CLASIFICACIÓN
# ==============================

X_train, X_test, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

modelo_clasificacion = Pipeline([
    ("preprocesamiento", transformador),
    ("modelo", RandomForestClassifier(random_state=42))
])

# Entrenamiento
modelo_clasificacion.fit(X_train, y_train_clf)

# Predicción
y_pred_clf = modelo_clasificacion.predict(X_test)

print("Evaluación del modelo de clasificación:")
print("Accuracy:", accuracy_score(y_test_clf, y_pred_clf))

print("\nMatriz de Confusión:")
print(confusion_matrix(y_test_clf, y_pred_clf))

print("\nReporte de Clasificación:")
print(classification_report(y_test_clf, y_pred_clf))
