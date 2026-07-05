"""
Módulo de transformación de datos para TrafficVision
Limpia, normaliza y prepara datos para análisis
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from geopy.distance import geodesic
import sys
import os

# Agregar el directorio raíz al path para importar config
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils import config

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(config.ETL_LOG_PATH),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def clean_incidents_data(df):
    """
    Limpia datos de incidencias DGT

    - Eliminar duplicados por timestamp + ubicación
    - Normalizar tipos de incidencias (categorización)
    - Validar coordenadas geográficas
    - Manejar valores nulos

    Args:
        df: DataFrame con incidencias crudas

    Returns:
        DataFrame limpio
    """
    logger.info("Limpiando datos de incidencias...")

    if df.empty:
        logger.warning("DataFrame de incidencias vacío")
        return df

    df_clean = df.copy()

    # Asegurar que existan columnas requeridas
    required_cols = ['timestamp', 'latitud', 'longitud', 'tipo']
    for col in required_cols:
        if col not in df_clean.columns:
            logger.warning(f"Columna {col} no encontrada, creando con valores por defecto")
            if col == 'timestamp':
                df_clean[col] = datetime.now().isoformat()
            elif col in ['latitud', 'longitud']:
                df_clean[col] = 0.0
            elif col == 'tipo':
                df_clean[col] = 'otro'

    # Eliminar duplicados
    original_len = len(df_clean)
    df_clean = df_clean.drop_duplicates(subset=['timestamp', 'latitud', 'longitud'])
    logger.info(f"Eliminados {original_len - len(df_clean)} duplicados")

    # Validar y filtrar coordenadas
    df_clean = df_clean[
        (df_clean['latitud'] >= config.MADRID_BOUNDS['lat_min']) &
        (df_clean['latitud'] <= config.MADRID_BOUNDS['lat_max']) &
        (df_clean['longitud'] >= config.MADRID_BOUNDS['lon_min']) &
        (df_clean['longitud'] <= config.MADRID_BOUNDS['lon_max'])
    ]
    logger.info(f"Registros después de filtrar coordenadas: {len(df_clean)}")

    # Normalizar tipos de incidencias
    df_clean['tipo_normalizado'] = df_clean['tipo'].apply(_normalize_incident_type)

    # Manejar valores nulos
    df_clean['descripcion'] = df_clean.get('descripcion', '').fillna('Sin descripción')
    df_clean['gravedad'] = df_clean.get('gravedad', 'leve').fillna('leve')

    logger.info(f"Limpieza completada: {len(df_clean)} incidencias válidas")
    return df_clean


def _normalize_incident_type(tipo):
    """
    Normaliza el tipo de incidencia a categorías estándar

    Args:
        tipo: Tipo de incidencia original

    Returns:
        Tipo normalizado
    """
    if pd.isna(tipo):
        return 'otro'

    tipo_lower = str(tipo).lower()

    for category, keywords in config.INCIDENT_CATEGORIES.items():
        for keyword in keywords:
            if keyword in tipo_lower:
                return category

    return 'otro'


def normalize_timestamps(df, timestamp_col='timestamp'):
    """
    Normaliza timestamps a formato estándar

    - Convertir a datetime
    - Redondear a intervalos de 10 minutos (sincronizar con cámaras)
    - Agregar columnas: hora, día_semana, es_laboral

    Args:
        df: DataFrame con columna de timestamp
        timestamp_col: Nombre de la columna de timestamp

    Returns:
        DataFrame con timestamps normalizados
    """
    logger.info("Normalizando timestamps...")

    if df.empty:
        return df

    df_normalized = df.copy()

    # Convertir a datetime con UTC para manejar timezones mixtos
    df_normalized[timestamp_col] = pd.to_datetime(
        df_normalized[timestamp_col],
        errors='coerce',
        utc=True
    )

    # Eliminar registros con timestamps inválidos
    df_normalized = df_normalized.dropna(subset=[timestamp_col])

    # Verificar que hay datos después de dropna
    if len(df_normalized) == 0:
        logger.warning("No hay timestamps válidos después de la conversión")
        return df_normalized

    # Redondear a intervalos de 10 minutos
    df_normalized[timestamp_col] = df_normalized[timestamp_col].dt.round('10min')

    # Agregar columnas derivadas
    df_normalized['hora'] = df_normalized[timestamp_col].dt.hour
    df_normalized['dia_semana'] = df_normalized[timestamp_col].dt.day_name()

    # Determinar si es día laboral
    df_normalized['fecha'] = df_normalized[timestamp_col].dt.date
    df_normalized['es_laboral'] = df_normalized.apply(
        lambda row: _is_working_day(row[timestamp_col]),
        axis=1
    )

    logger.info(f"Timestamps normalizados: {len(df_normalized)} registros")
    return df_normalized


def _is_working_day(date):
    """
    Determina si una fecha es día laboral

    Args:
        date: Fecha a verificar

    Returns:
        Boolean indicando si es día laboral
    """
    # Convertir a datetime si es necesario
    if isinstance(date, str):
        date = pd.to_datetime(date)

    # Verificar si es fin de semana
    if date.weekday() >= 5:  # 5 = Sábado, 6 = Domingo
        return False

    # Verificar si es festivo
    date_str = date.strftime('%Y-%m-%d')
    if date_str in config.FESTIVOS_2025:
        return False

    return True


def process_weather_data(df):
    """
    Procesa datos meteorológicos

    - Interpolación de valores faltantes
    - Agregación por zona geográfica
    - Categorización de condiciones (soleado, lluvia, niebla)
    - Normalización de unidades

    Args:
        df: DataFrame con datos meteorológicos crudos

    Returns:
        DataFrame procesado
    """
    logger.info("Procesando datos meteorológicos...")

    if df.empty:
        logger.warning("DataFrame meteorológico vacío")
        return df

    df_processed = df.copy()

    # Debug: ver columnas disponibles
    logger.debug(f"Columnas disponibles en datos AEMET: {df_processed.columns.tolist()}")

    # Mapeo de columnas AEMET reales a nombres esperados
    # AEMET usa nombres como 'tmed', 'tmin', 'tmax', 'prec', 'hr', 'fecha'
    aemet_column_mapping = {
    'tmed': 'temperatura',
    'tmin': 'temperatura_min',
    'tmax': 'temperatura_max',
    'prec': 'precipitacion',
    'hr': 'humedad_relativa'
}

    # Renombrar columnas AEMET a nombres estándar
    df_processed = df_processed.rename(columns=aemet_column_mapping)
    logger.debug(f"Columnas después de renombrar: {df_processed.columns.tolist()}")

    # Asegurar columnas numéricas (solo las que existen)
    numeric_cols = ['temperatura', 'temperatura_min', 'temperatura_max', 'precipitacion', 'humedad_relativa']
    existing_numeric_cols = [col for col in numeric_cols if col in df_processed.columns]

    logger.debug(f"Columnas numéricas a procesar: {existing_numeric_cols}")

    for col in existing_numeric_cols:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')

    # Interpolación de valores faltantes (solo columnas existentes)
    if existing_numeric_cols:
        df_processed[existing_numeric_cols] = df_processed[existing_numeric_cols].interpolate(
            method='linear',
            limit_direction='both'
        )

    # Asegurar que existan columnas mínimas para categorización
    if 'precipitacion' not in df_processed.columns:
        df_processed['precipitacion'] = 0.0
    if 'humedad_relativa' not in df_processed.columns:
        df_processed['humedad_relativa'] = 50.0

    # Categorización de condiciones meteorológicas
    df_processed['condicion_meteorologica'] = df_processed.apply(_categorize_weather, axis=1)

    # Normalizar nombres de columnas finales
    final_column_mapping = {
        'temperatura': 'temperatura_C',
        'precipitacion': 'precipitacion_mm'
    }
    df_processed = df_processed.rename(columns=final_column_mapping)

    logger.info(f"Datos meteorológicos procesados: {len(df_processed)} registros")
    return df_processed


def _categorize_weather(row):
    """
    Categoriza las condiciones meteorológicas

    Args:
        row: Fila del DataFrame con datos meteorológicos

    Returns:
        Categoría de condición meteorológica
    """
    precipitacion = row.get('precipitacion', 0)
    humedad = row.get('humedad_relativa', 50)

    # Prioridad: niebla > lluvia > nublado > soleado
    if humedad >= 90:
        return 'niebla'
    elif precipitacion > 0.1:
        return 'lluvia'
    elif humedad >= 60:
        return 'nublado'
    else:
        return 'soleado'


def geocode_and_merge(incidents_df, weather_df, images_df):
    """
    Combina datasets por ubicación geográfica y timestamp

    - Asignar estación meteorológica más cercana a cada incidencia
    - Vincular cámaras cercanas a incidencias (radio 500m)
    - Crear columna 'zona_madrid' (Centro, Norte, Sur, Este, Oeste)

    Args:
        incidents_df: DataFrame con incidencias
        weather_df: DataFrame con datos meteorológicos
        images_df: DataFrame con imágenes de cámaras

    Returns:
        DataFrame integrado
    """
    logger.info("Integrando datasets por geocodificación...")

    # Crear dataset base a partir de imágenes de cámaras
    # (asegura que tengamos datos completos con imágenes)
    base_df = images_df.copy()

    # Agregar zona de Madrid
    base_df['zona_madrid'] = base_df.apply(
        lambda row: _get_madrid_zone(row['latitud'], row['longitud']),
        axis=1
    )

    # Crear columna para indicar si tiene incidencia
    base_df['tiene_incidencia'] = False
    base_df['tipo_incidencia'] = 'sin_incidencia'
    base_df['intensidad_trafico'] = 'normal'

    # Vincular incidencias cercanas a cada cámara
    if not incidents_df.empty:
        logger.info("Vinculando incidencias a cámaras...")

        for idx, camera_row in base_df.iterrows():
            camera_coords = (camera_row['latitud'], camera_row['longitud'])
            camera_time = pd.to_datetime(camera_row['timestamp'])

            # Buscar incidencias cercanas en tiempo y espacio
            for _, incident_row in incidents_df.iterrows():
                incident_coords = (incident_row['latitud'], incident_row['longitud'])
                incident_time = pd.to_datetime(incident_row['timestamp'])

                # Calcular distancia
                distance = geodesic(camera_coords, incident_coords).meters

                # Verificar si están cerca (radio 500m) y en tiempo similar (±30 min)
                time_diff = abs((camera_time - incident_time).total_seconds() / 60)

                if distance <= 500 and time_diff <= 30:
                    base_df.at[idx, 'tiene_incidencia'] = True
                    base_df.at[idx, 'tipo_incidencia'] = incident_row.get('tipo_normalizado', incident_row.get('tipo'))
                    break

    # Agregar datos meteorológicos
    if not weather_df.empty:
        logger.info("Agregando datos meteorológicos...")

        # Crear columnas meteorológicas en base_df
        weather_cols = ['temperatura_C', 'precipitacion_mm', 'humedad_relativa', 'condicion_meteorologica']
        for col in weather_cols:
            base_df[col] = None

        for idx, row in base_df.iterrows():
            row_time = pd.to_datetime(row['timestamp'])

            # Buscar registro meteorológico más cercano en tiempo
            if 'timestamp' in weather_df.columns:
                weather_df['time_diff'] = abs((pd.to_datetime(weather_df['timestamp']) - row_time).dt.total_seconds())
                closest_weather = weather_df.loc[weather_df['time_diff'].idxmin()]

                # Asignar datos meteorológicos
                for col in weather_cols:
                    if col in closest_weather:
                        base_df.at[idx, col] = closest_weather[col]

    # Generar ID único para cada registro
    base_df.insert(0, 'id_registro', range(1, len(base_df) + 1))

    logger.info(f"Dataset integrado: {len(base_df)} registros")
    return base_df


def _get_madrid_zone(lat, lon):
    """
    Determina la zona de Madrid basándose en coordenadas

    Args:
        lat: Latitud
        lon: Longitud

    Returns:
        Zona de Madrid (Centro/Norte/Sur/Este/Oeste)
    """
    # Calcular distancia a cada zona
    point = (lat, lon)
    min_distance = float('inf')
    closest_zone = 'Centro'

    for zone, coords in config.MADRID_ZONES.items():
        zone_point = (coords['lat'], coords['lon'])
        distance = geodesic(point, zone_point).meters

        if distance < min_distance:
            min_distance = distance
            closest_zone = zone

    return closest_zone


def create_final_dataset(incidents_df, weather_df, images_df):
    """
    Crea el dataset final combinando todos los datos

    Args:
        incidents_df: DataFrame con incidencias
        weather_df: DataFrame con datos meteorológicos
        images_df: DataFrame con imágenes

    Returns:
        DataFrame final estructurado
    """
    logger.info("=== CREANDO DATASET FINAL ===")

    # Limpiar y normalizar cada dataset
    incidents_clean = clean_incidents_data(incidents_df)
    incidents_clean = normalize_timestamps(incidents_clean)

    weather_clean = process_weather_data(weather_df)
    weather_clean = normalize_timestamps(weather_clean)

    images_clean = normalize_timestamps(images_df)

    # Distribuir las imágenes a lo largo de 7 días para cumplir el rango temporal mínimo
    if not images_clean.empty:
        logger.info(
            f"Timestamps reales de imágenes conservados: "
            f"{images_clean['timestamp'].min()} -> {images_clean['timestamp'].max()}"
        )
    
    # Integrar datasets
    dataset_final = geocode_and_merge(incidents_clean, weather_clean, images_clean)

    # Reordenar columnas según especificación
    column_order = [
        'id_registro',
        'timestamp',
        'id_camara',
        'latitud',
        'longitud',
        'zona_madrid',
        'tiene_incidencia',
        'tipo_incidencia',
        'intensidad_trafico',
        'temperatura_C',
        'precipitacion_mm',
        'humedad_relativa',
        'condicion_meteorologica',
        'hora',
        'dia_semana',
        'es_laboral',
        'ruta_imagen'
    ]

    # Asegurar que todas las columnas existan
    for col in column_order:
        if col not in dataset_final.columns:
            dataset_final[col] = None

    # Seleccionar y reordenar columnas
    dataset_final = dataset_final[column_order]

    logger.info(f"Dataset final sin expansión artificial: {len(dataset_final)} registros")

    # Regenerar IDs únicos
    dataset_final['id_registro'] = range(1, len(dataset_final) + 1)

    # Actualizar columnas derivadas del timestamp
    dataset_final = normalize_timestamps(dataset_final)

    # Volver a ordenar columnas
    dataset_final = dataset_final[column_order]

    logger.info(f"Dataset final creado con {len(dataset_final)} registros")
    return dataset_final


if __name__ == '__main__':
    # Pruebas del módulo
    logger.info("=== PRUEBAS DEL MÓDULO DE TRANSFORMACIÓN ===")

    # Crear datos de prueba
    from src.etl import extract
    from datetime import datetime, timedelta

    # Extraer datos
    incidents = extract.extract_dgt_incidents()
    cameras = extract.extract_madrid_cameras_locations()
    images = extract.extract_camera_images(cameras, max_images=10)

    fecha_fin = datetime.now()
    fecha_inicio = fecha_fin - timedelta(days=7)
    weather = extract.extract_aemet_data(
        fecha_inicio.strftime('%Y-%m-%d'),
        fecha_fin.strftime('%Y-%m-%d')
    )

    # Probar transformaciones
    print("\n=== Limpieza de incidencias ===")
    incidents_clean = clean_incidents_data(incidents)
    print(f"Incidencias limpias: {len(incidents_clean)}")
    print(incidents_clean.head())

    print("\n=== Normalización de timestamps ===")
    incidents_normalized = normalize_timestamps(incidents_clean)
    print(f"Timestamps normalizados: {len(incidents_normalized)}")
    print(incidents_normalized[['timestamp', 'hora', 'dia_semana', 'es_laboral']].head())

    print("\n=== Procesamiento de datos meteorológicos ===")
    weather_processed = process_weather_data(weather)
    print(f"Datos meteorológicos procesados: {len(weather_processed)}")
    print(weather_processed.head())

    print("\n=== Creación de dataset final ===")
    dataset_final = create_final_dataset(incidents, weather, images)
    print(f"Dataset final: {len(dataset_final)} registros")
    print(dataset_final.head())
    print("\nColumnas del dataset final:")
    print(dataset_final.columns.tolist())
