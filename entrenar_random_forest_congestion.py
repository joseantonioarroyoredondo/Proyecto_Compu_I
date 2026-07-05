import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


RUTA_DATASET = Path("data/processed/dataset_modelo.csv")

df = pd.read_csv(RUTA_DATASET)

# Variables de entrada
columnas_entrada = [
    "id_camara",
    "hora",
    "dia_semana",
    "es_laboral",
    "mes"
]

columna_objetivo = "nivel_congestion"

df_modelo = df[columnas_entrada + [columna_objetivo]].copy()

# Asegurar tipos numéricos
for col in columnas_entrada + [columna_objetivo]:
    df_modelo[col] = pd.to_numeric(df_modelo[col], errors="coerce")

df_modelo = df_modelo.dropna()

for col in columnas_entrada + [columna_objetivo]:
    df_modelo[col] = df_modelo[col].astype(int)

X = df_modelo[columnas_entrada]
y = df_modelo[columna_objetivo]

# Codificar id_camara como variable categórica
X = pd.get_dummies(X, columns=["id_camara"], prefix="camara")

# División train/test
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=24,
    stratify=y
)

# Modelo
modelo = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=24,
    class_weight=None,
    n_jobs=-1
)

modelo.fit(X_train, y_train)

# Predicción y accuracy
y_pred = modelo.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("=== RESULTADOS RANDOM FOREST CON CÁMARAS ===")
print(f"Accuracy: {accuracy:.4f}")

# Importancia de variables
importancias = pd.DataFrame({
    "variable": X.columns,
    "importancia": modelo.feature_importances_
}).sort_values("importancia", ascending=False)

print("\nImportancia de variables:")
print(importancias.to_string(index=False))