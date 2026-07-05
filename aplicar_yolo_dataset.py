import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import time

RUTA_ENTRADA = Path("data/processed/dataset_final.csv")
RUTA_SALIDA = Path("data/processed/dataset_final_yolo.csv")
RUTA_RESUMEN_CAMARAS = Path("data/processed/resumen_yolo_por_camara.csv")

# Modelo YOLO
model = YOLO("yolov8s.pt")

# Clases COCO:
# 2 = car
# 3 = motorcycle
# 5 = bus
# 6 = train
# 7 = truck
#
# Incluimos train porque YOLO confunde algunos buses/camiones con train.
# Pero luego lo convertimos a bus.
CLASES_PERMITIDAS = [2, 3, 5, 6, 7]

MAPEO_CLASES = {
    "car": "coche",
    "motorcycle": "moto",
    "bus": "bus",
    "truck": "truck",
    "train": "bus"
}

CONF = 0.10

print("=== APLICANDO YOLO A TODO EL DATASET ===")
print(f"Entrada: {RUTA_ENTRADA}")
print(f"Salida: {RUTA_SALIDA}")
print(f"Confianza mínima: {CONF}")

df = pd.read_csv(RUTA_ENTRADA)

resultados = []

inicio = time.time()
total = len(df)

for i, row in df.iterrows():
    ruta_imagen = Path(row["ruta_imagen"])

    num_vehiculos = 0
    num_coches = 0
    num_motos = 0
    num_buses = 0
    num_trucks = 0
    clases_detectadas = []

    if ruta_imagen.exists():
        try:
            predicciones = model(
                str(ruta_imagen),
                conf=CONF,
                classes=CLASES_PERMITIDAS,
                verbose=False
            )

            resultado = predicciones[0]

            for box in resultado.boxes:
                clase_id = int(box.cls[0])
                nombre_yolo = model.names[clase_id]

                if nombre_yolo not in MAPEO_CLASES:
                    continue

                nombre_final = MAPEO_CLASES[nombre_yolo]

                num_vehiculos += 1
                clases_detectadas.append(nombre_final)

                if nombre_final == "coche":
                    num_coches += 1
                elif nombre_final == "moto":
                    num_motos += 1
                elif nombre_final == "bus":
                    num_buses += 1
                elif nombre_final == "truck":
                    num_trucks += 1

        except Exception as e:
            print(f"ERROR procesando {ruta_imagen}: {e}")

    else:
        print(f"AVISO: no existe la imagen: {ruta_imagen}")

    resultados.append({
        "num_vehiculos": num_vehiculos,
        "num_coches": num_coches,
        "num_motos": num_motos,
        "num_buses": num_buses,
        "num_trucks": num_trucks,
        "clases_yolo": ", ".join(clases_detectadas)
    })

    # Progreso cada 50 imágenes
    if (i + 1) % 50 == 0 or (i + 1) == total:
        transcurrido = time.time() - inicio
        media = transcurrido / (i + 1)
        restante = media * (total - (i + 1))

        print(
            f"Procesadas {i + 1}/{total} imágenes "
            f"({((i + 1) / total) * 100:.1f}%) | "
            f"Tiempo restante aprox: {restante / 60:.1f} min"
        )

# Unir resultados al dataset original
df_yolo = pd.concat([df.reset_index(drop=True), pd.DataFrame(resultados)], axis=1)

# Guardar dataset completo
df_yolo.to_csv(RUTA_SALIDA, index=False)

print("\n=== DATASET CON YOLO GUARDADO ===")
print(RUTA_SALIDA)

print("\nFilas y columnas:")
print(df_yolo.shape)

print("\nDistribución de vehículos detectados:")
print(df_yolo["num_vehiculos"].describe())

print("\nImágenes sin vehículos detectados:")
print((df_yolo["num_vehiculos"] == 0).sum())

print("\nTop conteos:")
print(df_yolo["num_vehiculos"].value_counts().sort_index())

# Resumen por cámara
resumen_camaras = df_yolo.groupby("id_camara")["num_vehiculos"].agg(
    imagenes="count",
    min_vehiculos="min",
    media_vehiculos="mean",
    mediana_vehiculos="median",
    max_vehiculos="max"
).reset_index()

resumen_camaras.to_csv(RUTA_RESUMEN_CAMARAS, index=False)

print("\n=== RESUMEN POR CÁMARA ===")
print(resumen_camaras.to_string(index=False))

print("\nResumen por cámara guardado en:")
print(RUTA_RESUMEN_CAMARAS)

print("\nProceso terminado.")