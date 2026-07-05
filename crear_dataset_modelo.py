import pandas as pd
from pathlib import Path

RUTA_ENTRADA = Path("data/processed/dataset_final_yolo_congestion.csv")
RUTA_SALIDA = Path("data/processed/dataset_modelo.csv")
RUTA_MAPEO_CAMARAS = Path("data/processed/mapeo_camaras.csv")

df = pd.read_csv(RUTA_ENTRADA)

columnas_modelo = [
    "timestamp",
    "id_camara",
    "hora",
    "dia_semana",
    "es_laboral",
    "nivel_congestion"
]

faltantes = [col for col in columnas_modelo if col not in df.columns]

if faltantes:
    raise ValueError(f"Faltan columnas en el dataset: {faltantes}")

df_modelo = df[columnas_modelo].copy()

# =========================
# MES DESDE TIMESTAMP
# =========================

df_modelo["timestamp"] = pd.to_datetime(df_modelo["timestamp"], errors="coerce")
df_modelo["mes"] = df_modelo["timestamp"].dt.month

# =========================
# MAPEO ID CÁMARA
# =========================

camaras_ordenadas = sorted(df_modelo["id_camara"].astype(str).unique())

mapeo_camaras = {
    camara: i + 1
    for i, camara in enumerate(camaras_ordenadas)
}

df_modelo["id_camara_original"] = df_modelo["id_camara"].astype(str)
df_modelo["id_camara"] = df_modelo["id_camara_original"].map(mapeo_camaras)

# =========================
# MAPEO DÍA SEMANA
# =========================

mapeo_dias = {
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
    "Sunday": 7
}

df_modelo["dia_semana_texto"] = df_modelo["dia_semana"]
df_modelo["dia_semana"] = df_modelo["dia_semana"].map(mapeo_dias)

if df_modelo["dia_semana"].isnull().any():
    valores_error = df_modelo[df_modelo["dia_semana"].isnull()]["dia_semana_texto"].unique()
    raise ValueError(f"Hay días de la semana no reconocidos: {valores_error}")

df_modelo["dia_semana"] = df_modelo["dia_semana"].astype(int)

# =========================
# ES_LABORAL
# =========================

df_modelo["es_laboral"] = (
    df_modelo["es_laboral"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
    .astype(int)
)

# =========================
# NIVEL CONGESTIÓN
# =========================

mapeo_congestion = {
    "fluido": 1,
    "denso": 2,
    "congestionado": 3
}

df_modelo["nivel_congestion_texto"] = df_modelo["nivel_congestion"]
df_modelo["nivel_congestion"] = df_modelo["nivel_congestion"].map(mapeo_congestion)

if df_modelo["nivel_congestion"].isnull().any():
    valores_error = df_modelo[df_modelo["nivel_congestion"].isnull()]["nivel_congestion_texto"].unique()
    raise ValueError(f"Hay niveles de congestión no reconocidos: {valores_error}")

df_modelo["nivel_congestion"] = df_modelo["nivel_congestion"].astype(int)

# =========================
# COLUMNAS FINALES
# =========================

df_modelo = df_modelo[
    [
        "id_camara",
        "hora",
        "dia_semana",
        "es_laboral",
        "mes",
        "nivel_congestion",
        "dia_semana_texto",
        "nivel_congestion_texto",
        "id_camara_original"
    ]
]

df_modelo.to_csv(RUTA_SALIDA, index=False)

df_mapeo = pd.DataFrame({
    "id_camara_original": list(mapeo_camaras.keys()),
    "id_camara_modelo": list(mapeo_camaras.values())
})

df_mapeo.to_csv(RUTA_MAPEO_CAMARAS, index=False)

print("Dataset para modelo guardado en:")
print(RUTA_SALIDA)

print("\nPrimeras 10 filas:")
print(df_modelo.head(10).to_string(index=False))

print("\nColumnas:")
print(df_modelo.columns.tolist())

print("\nDistribución de meses:")
print(df_modelo["mes"].value_counts().sort_index())

print("\nDistribución de nivel_congestion:")
print(df_modelo["nivel_congestion"].value_counts().sort_index())

print("\nDimensiones:")
print(df_modelo.shape)