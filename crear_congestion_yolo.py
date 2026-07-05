import pandas as pd
from pathlib import Path

RUTA_ENTRADA = Path("data/processed/dataset_final_yolo.csv")
RUTA_SALIDA = Path("data/processed/dataset_final_yolo_congestion.csv")
RUTA_RESUMEN = Path("data/processed/resumen_congestion_por_camara.csv")

df = pd.read_csv(RUTA_ENTRADA)

# Asegurar que las columnas existen
columnas_yolo = ["num_coches", "num_motos", "num_buses", "num_trucks"]

for col in columnas_yolo:
    if col not in df.columns:
        raise ValueError(f"Falta la columna {col}. Revisa dataset_final_yolo.csv")

# Rellenar posibles nulos
df[columnas_yolo] = df[columnas_yolo].fillna(0)

# Score ponderado de congestión
# La moto cuenta menos, buses y camiones cuentan más
df["score_congestion"] = (
    df["num_coches"] * 1.0 +
    df["num_motos"] * 0.5 +
    df["num_buses"] * 2.5 +
    df["num_trucks"] * 2.0
)

# Crear columnas nuevas
df["nivel_congestion"] = "fluido"
df["congestion"] = 0

resumen = []

# Umbrales por cámara
for id_camara, grupo in df.groupby("id_camara"):
    scores = grupo["score_congestion"]

    q50 = scores.quantile(0.50)
    q75 = scores.quantile(0.75)

    # Si por alguna cámara los cuantiles salen iguales,
    # usamos una alternativa sencilla para evitar que todo caiga igual.
    if q50 == q75:
        q50 = scores.mean()
        q75 = scores.mean() + scores.std()

    indices = grupo.index

    # Fluido: valores bajos
    df.loc[indices, "nivel_congestion"] = "fluido"

    # Denso: por encima de la mediana
    df.loc[
        indices[df.loc[indices, "score_congestion"] > q50],
        "nivel_congestion"
    ] = "denso"

    # Congestionado: tramo alto de esa cámara
    df.loc[
        indices[df.loc[indices, "score_congestion"] > q75],
        "nivel_congestion"
    ] = "congestionado"

    # Variable binaria para entrenar modelos:
    # 1 = congestionado, 0 = no congestionado
    df.loc[
        indices[df.loc[indices, "nivel_congestion"] == "congestionado"],
        "congestion"
    ] = 1

    resumen.append({
        "id_camara": id_camara,
        "imagenes": len(grupo),
        "score_min": scores.min(),
        "score_media": scores.mean(),
        "score_mediana": scores.median(),
        "score_q75": q75,
        "score_max": scores.max(),
        "fluido": (df.loc[indices, "nivel_congestion"] == "fluido").sum(),
        "denso": (df.loc[indices, "nivel_congestion"] == "denso").sum(),
        "congestionado": (df.loc[indices, "nivel_congestion"] == "congestionado").sum()
    })

# Actualizar intensidad_trafico usando la nueva etiqueta
df["intensidad_trafico"] = df["nivel_congestion"]

# Guardar archivos
df.to_csv(RUTA_SALIDA, index=False)

resumen_df = pd.DataFrame(resumen)
resumen_df.to_csv(RUTA_RESUMEN, index=False)

print("=== DATASET CON CONGESTIÓN CREADO ===")
print(f"Dataset guardado en: {RUTA_SALIDA}")
print(f"Resumen guardado en: {RUTA_RESUMEN}")

print("\nFilas y columnas:")
print(df.shape)

print("\nDistribución nivel_congestion:")
print(df["nivel_congestion"].value_counts())

print("\nDistribución congestion binaria:")
print(df["congestion"].value_counts())

print("\nResumen por cámara:")
print(resumen_df.to_string(index=False))

print("\nPrimeras filas:")
print(
    df[
        [
            "id_registro",
            "timestamp",
            "id_camara",
            "num_vehiculos",
            "num_coches",
            "num_motos",
            "num_buses",
            "num_trucks",
            "score_congestion",
            "nivel_congestion",
            "congestion",
            "ruta_imagen"
        ]
    ].head(20).to_string(index=False)
)