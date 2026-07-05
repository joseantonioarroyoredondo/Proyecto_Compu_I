import pandas as pd
from pathlib import Path

RUTA_ENTRADA = Path("data/processed/dataset_final_limpio.csv")
RUTA_SALIDA = Path("data/processed/dataset_final_limpio.csv")

coords_camaras = {
    "634": {
        "nombre_camara": "Arturo Soria",
        "latitud": 40.4540,
        "longitud": -3.6550,
        "zona_madrid": "Norte"
    },
    "668": {
        "nombre_camara": "A-2 C Torrejón de Ardoz",
        "latitud": 40.4560,
        "longitud": -3.4750,
        "zona_madrid": "Este"
    },
    "696": {
        "nombre_camara": "A-3 D Santa Eugenia",
        "latitud": 40.3860,
        "longitud": -3.6080,
        "zona_madrid": "Este"
    },
    "731": {
        "nombre_camara": "A-4 D San Cristóbal",
        "latitud": 40.3420,
        "longitud": -3.6900,
        "zona_madrid": "Sur"
    },
    "773": {
        "nombre_camara": "A-42 Getafe S",
        "latitud": 40.3050,
        "longitud": -3.7300,
        "zona_madrid": "Sur"
    },
    "791": {
        "nombre_camara": "A-5 Cuatro Vientos",
        "latitud": 40.3770,
        "longitud": -3.7850,
        "zona_madrid": "Oeste"
    },
    "866": {
        "nombre_camara": "A-6 Moncloa",
        "latitud": 40.4380,
        "longitud": -3.7350,
        "zona_madrid": "Oeste"
    },
    "971": {
        "nombre_camara": "M-50 D Perales del Río S",
        "latitud": 40.3090,
        "longitud": -3.6700,
        "zona_madrid": "Sur"
    },
    "1004": {
        "nombre_camara": "M-40 D Montecarlo",
        "latitud": 40.5030,
        "longitud": -3.6950,
        "zona_madrid": "Norte"
    },
    "175471": {
        "nombre_camara": "N-6 PK 47+350 C",
        "latitud": 40.6700,
        "longitud": -4.0800,
        "zona_madrid": "Oeste"
    }
}

df = pd.read_csv(RUTA_ENTRADA)

df["id_camara"] = df["id_camara"].astype(str)

df["nombre_camara"] = df["id_camara"].map(
    lambda x: coords_camaras[x]["nombre_camara"] if x in coords_camaras else None
)

df["latitud"] = df["id_camara"].map(
    lambda x: coords_camaras[x]["latitud"] if x in coords_camaras else None
)

df["longitud"] = df["id_camara"].map(
    lambda x: coords_camaras[x]["longitud"] if x in coords_camaras else None
)

df["zona_madrid"] = df["id_camara"].map(
    lambda x: coords_camaras[x]["zona_madrid"] if x in coords_camaras else None
)

if df[["nombre_camara", "latitud", "longitud", "zona_madrid"]].isnull().any().any():
    print("ERROR: Hay cámaras sin coordenadas asignadas.")
    print(df[df["latitud"].isnull()][["id_camara"]].drop_duplicates())
    raise SystemExit

# Reordenar columnas para que quede limpio
columnas_prioritarias = [
    "id_registro",
    "timestamp",
    "id_camara",
    "nombre_camara",
    "latitud",
    "longitud",
    "zona_madrid",
    "intensidad_trafico",
    "hora",
    "dia_semana",
    "es_laboral",
    "score_congestion",
    "nivel_congestion",
    "congestion"
]

columnas_existentes = [col for col in columnas_prioritarias if col in df.columns]
otras_columnas = [col for col in df.columns if col not in columnas_existentes]

df = df[columnas_existentes + otras_columnas]

df.to_csv(RUTA_SALIDA, index=False)

print("Dataset actualizado guardado en:")
print(RUTA_SALIDA)

print("\nCoordenadas por cámara:")
print(
    df[["id_camara", "nombre_camara", "latitud", "longitud", "zona_madrid"]]
    .drop_duplicates()
    .sort_values("id_camara")
    .to_string(index=False)
)

print("\nPrimeras 5 filas:")
print(df.head(5).to_string(index=False))

print("\nDimensiones:")
print(df.shape)