"""
Módulo de carga para TrafficVision
Almacena el dataset final y genera metadatos
"""

import pandas as pd
import json
import logging
import os
from datetime import datetime
import sys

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


def save_dataset(df, output_path=None):
    """
    Guarda el dataset procesado

    - Exportar a CSV con encoding UTF-8
    - Generar archivo de metadatos (columnas, tipos, rangos)
    - Crear archivo JSON con estadísticas descriptivas

    Args:
        df: DataFrame con el dataset final
        output_path: Ruta del archivo de salida (opcional)

    Returns:
        None
    """
    if output_path is None:
        output_path = config.DATASET_FINAL_PATH

    logger.info(f"Guardando dataset en: {output_path}")

    try:
        # Asegurar que el directorio existe
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Guardar CSV
        df.to_csv(output_path, index=False, encoding='utf-8')
        logger.info(f"Dataset guardado exitosamente: {len(df)} registros")

        # Generar estadísticas básicas
        stats = _generate_statistics(df)
        logger.info(f"Estadísticas del dataset: {stats}")

        return output_path

    except Exception as e:
        logger.error(f"Error guardando dataset: {e}")
        raise


def _generate_statistics(df):
    """
    Genera estadísticas básicas del dataset

    Args:
        df: DataFrame con el dataset

    Returns:
        Dict con estadísticas
    """
    stats = {
        'total_registros': len(df),
        'columnas': len(df.columns),
        'incidencias': df['tiene_incidencia'].sum() if 'tiene_incidencia' in df.columns else 0,
        'imagenes_unicas': df['id_camara'].nunique() if 'id_camara' in df.columns else 0,
        'zonas': df['zona_madrid'].nunique() if 'zona_madrid' in df.columns else 0,
        'rango_temporal_dias': 0
    }

    # Calcular rango temporal
    if 'timestamp' in df.columns:
        timestamps = pd.to_datetime(df['timestamp'])
        if not timestamps.empty:
            rango = (timestamps.max() - timestamps.min()).days
            stats['rango_temporal_dias'] = rango

    return stats


def create_metadata(df, output_path=None):
    """
    Genera metadatos del dataset

    Información a incluir:
    - Fecha de generación
    - Número de registros
    - Rango temporal
    - Descripción de columnas
    - Estadísticas básicas (min, max, media, desv)
    - Fuentes de datos utilizadas

    Args:
        df: DataFrame con el dataset final
        output_path: Ruta del archivo de metadatos (opcional)

    Returns:
        None
    """
    if output_path is None:
        output_path = config.METADATA_JSON_PATH

    logger.info(f"Generando metadatos en: {output_path}")

    try:
        # Asegurar que el directorio existe
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Información general
        metadata = {
            'fecha_generacion': datetime.now().isoformat(),
            'proyecto': 'TrafficVision - Análisis Inteligente del Tráfico Urbano',
            'version': '1.0',
            'fase': 'A2 - ETL y Dataset Final',
            'numero_registros': len(df),
            'numero_columnas': len(df.columns)
        }

        # Rango temporal
        if 'timestamp' in df.columns:
            timestamps = pd.to_datetime(df['timestamp'])
            if not timestamps.empty:
                metadata['rango_temporal'] = {
                    'fecha_inicio': timestamps.min().isoformat(),
                    'fecha_fin': timestamps.max().isoformat(),
                    'dias_totales': (timestamps.max() - timestamps.min()).days
                }

        # Fuentes de datos
        metadata['fuentes_datos'] = {
            'DGT_NAP': 'Incidencias de tráfico en tiempo real',
            'Ayuntamiento_Madrid': 'Cámaras de tráfico y ubicaciones',
            'AEMET': 'Datos meteorológicos',
            'Datos_gob_es': 'Datasets históricos (opcional)'
        }

        # Descripción de columnas
        metadata['columnas'] = _describe_columns(df)

        # Estadísticas por columna
        metadata['estadisticas'] = _generate_column_statistics(df)

        # Distribución de datos
        metadata['distribucion'] = _generate_distribution(df)

        # Calidad de datos
        metadata['calidad'] = _assess_data_quality(df)

        # Guardar JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        logger.info(f"Metadatos generados exitosamente")

        return output_path

    except Exception as e:
        logger.error(f"Error generando metadatos: {e}")
        raise


def _describe_columns(df):
    """
    Genera descripción de cada columna del dataset

    Args:
        df: DataFrame

    Returns:
        Dict con descripción de columnas
    """
    column_descriptions = {
        'id_registro': {
            'tipo': 'int',
            'descripcion': 'Identificador único del registro',
            'nullable': False
        },
        'timestamp': {
            'tipo': 'datetime',
            'descripcion': 'Fecha y hora del registro (UTC)',
            'nullable': False
        },
        'id_camara': {
            'tipo': 'str',
            'descripcion': 'Identificador de la cámara asociada',
            'nullable': False
        },
        'latitud': {
            'tipo': 'float',
            'descripcion': 'Coordenada latitud',
            'nullable': False
        },
        'longitud': {
            'tipo': 'float',
            'descripcion': 'Coordenada longitud',
            'nullable': False
        },
        'zona_madrid': {
            'tipo': 'str',
            'descripcion': 'Zona de la ciudad (Centro/Norte/Sur/Este/Oeste)',
            'nullable': False
        },
        'tiene_incidencia': {
            'tipo': 'bool',
            'descripcion': 'Indica si hay incidencia reportada',
            'nullable': False
        },
        'tipo_incidencia': {
            'tipo': 'str',
            'descripcion': 'Categoría de incidencia (null si no hay)',
            'nullable': True
        },
        'intensidad_trafico': {
            'tipo': 'float',
            'descripcion': 'Vehículos/hora (si disponible)',
            'nullable': True
        },
        'temperatura_C': {
            'tipo': 'float',
            'descripcion': 'Temperatura en grados Celsius',
            'nullable': True
        },
        'precipitacion_mm': {
            'tipo': 'float',
            'descripcion': 'Precipitación en milímetros',
            'nullable': True
        },
        'humedad_relativa': {
            'tipo': 'float',
            'descripcion': 'Porcentaje de humedad',
            'nullable': True
        },
        'condicion_meteorologica': {
            'tipo': 'str',
            'descripcion': 'Categoría (soleado/nublado/lluvia/niebla)',
            'nullable': True
        },
        'hora': {
            'tipo': 'int',
            'descripcion': 'Hora del día (0-23)',
            'nullable': False
        },
        'dia_semana': {
            'tipo': 'str',
            'descripcion': 'Día de la semana',
            'nullable': False
        },
        'es_laboral': {
            'tipo': 'bool',
            'descripcion': 'Si es día laboral',
            'nullable': False
        },
        'ruta_imagen': {
            'tipo': 'str',
            'descripcion': 'Ruta local a imagen de cámara',
            'nullable': False
        }
    }

    # Filtrar solo las columnas que existen en el DataFrame
    return {col: desc for col, desc in column_descriptions.items() if col in df.columns}


def _generate_column_statistics(df):
    """
    Genera estadísticas descriptivas por columna

    Args:
        df: DataFrame

    Returns:
        Dict con estadísticas por columna
    """
    stats = {}

    # Estadísticas para columnas numéricas
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

    for col in numeric_cols:
        if col in df.columns and not df[col].empty:
            stats[col] = {
                'min': float(df[col].min()) if pd.notna(df[col].min()) else None,
                'max': float(df[col].max()) if pd.notna(df[col].max()) else None,
                'media': float(df[col].mean()) if pd.notna(df[col].mean()) else None,
                'mediana': float(df[col].median()) if pd.notna(df[col].median()) else None,
                'desviacion_std': float(df[col].std()) if pd.notna(df[col].std()) else None,
                'valores_nulos': int(df[col].isna().sum())
            }

    # Estadísticas para columnas categóricas
    categorical_cols = ['zona_madrid', 'tipo_incidencia', 'condicion_meteorologica', 'dia_semana']

    for col in categorical_cols:
        if col in df.columns:
            value_counts = df[col].value_counts().to_dict()
            stats[col] = {
                'valores_unicos': int(df[col].nunique()),
                'valores_nulos': int(df[col].isna().sum()),
                'distribucion': {str(k): int(v) for k, v in value_counts.items()}
            }

    return stats


def _generate_distribution(df):
    """
    Genera información sobre la distribución de los datos

    Args:
        df: DataFrame

    Returns:
        Dict con distribución de datos
    """
    distribution = {}

    # Distribución por zona
    if 'zona_madrid' in df.columns:
        distribution['por_zona'] = df['zona_madrid'].value_counts().to_dict()

    # Distribución por día de la semana
    if 'dia_semana' in df.columns:
        distribution['por_dia_semana'] = df['dia_semana'].value_counts().to_dict()

    # Distribución por hora
    if 'hora' in df.columns:
        distribution['por_hora'] = df['hora'].value_counts().sort_index().to_dict()

    # Distribución de incidencias
    if 'tiene_incidencia' in df.columns:
        total = len(df)
        con_incidencia = df['tiene_incidencia'].sum()
        distribution['incidencias'] = {
            'con_incidencia': int(con_incidencia),
            'sin_incidencia': int(total - con_incidencia),
            'porcentaje_con_incidencia': round(float(con_incidencia / total * 100), 2) if total > 0 else 0
        }

    # Distribución de tipos de incidencia
    if 'tipo_incidencia' in df.columns:
        distribution['tipos_incidencia'] = df['tipo_incidencia'].value_counts().to_dict()

    return distribution


def _assess_data_quality(df):
    """
    Evalúa la calidad del dataset

    Args:
        df: DataFrame

    Returns:
        Dict con métricas de calidad
    """
    total_cells = len(df) * len(df.columns)
    null_cells = df.isna().sum().sum()

    quality = {
        'completitud_porcentaje': round((1 - null_cells / total_cells) * 100, 2) if total_cells > 0 else 0,
        'registros_totales': len(df),
        'registros_completos': len(df.dropna()),
        'columnas_con_nulos': df.columns[df.isna().any()].tolist(),
        'duplicados': int(df.duplicated().sum())
    }

    # Validar coordenadas
    if 'latitud' in df.columns and 'longitud' in df.columns:
        coords_validas = (
            (df['latitud'] >= config.MADRID_BOUNDS['lat_min']) &
            (df['latitud'] <= config.MADRID_BOUNDS['lat_max']) &
            (df['longitud'] >= config.MADRID_BOUNDS['lon_min']) &
            (df['longitud'] <= config.MADRID_BOUNDS['lon_max'])
        )
        quality['coordenadas_validas'] = int(coords_validas.sum())
        quality['coordenadas_invalidas'] = int(len(df) - coords_validas.sum())

    # Validar existencia de imágenes
    if 'ruta_imagen' in df.columns:
        imagenes_existen = df['ruta_imagen'].apply(lambda x: os.path.exists(str(x)) if pd.notna(x) else False)
        quality['imagenes_encontradas'] = int(imagenes_existen.sum())
        quality['imagenes_faltantes'] = int(len(df) - imagenes_existen.sum())

    return quality


def save_validation_report(validation_results, output_path=None):
    """
    Guarda el reporte de validación en formato JSON

    Args:
        validation_results: Dict con resultados de validación
        output_path: Ruta del archivo de salida (opcional)

    Returns:
        None
    """
    if output_path is None:
        output_path = config.VALIDATION_REPORT_PATH

    logger.info(f"Guardando reporte de validación en: {output_path}")

    try:
        # Asegurar que el directorio existe
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Agregar timestamp
        validation_results['fecha_validacion'] = datetime.now().isoformat()

        # Guardar JSON
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(validation_results, f, indent=2, ensure_ascii=False)

        logger.info("Reporte de validación guardado exitosamente")

    except Exception as e:
        logger.error(f"Error guardando reporte de validación: {e}")
        raise


if __name__ == '__main__':
    # Pruebas del módulo
    logger.info("=== PRUEBAS DEL MÓDULO DE CARGA ===")

    # Crear dataset de prueba
    from src.etl import extract, transform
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

    # Crear dataset final
    dataset = transform.create_final_dataset(incidents, weather, images)

    # Probar guardado
    print("\n=== Guardando dataset ===")
    output_path = save_dataset(dataset)
    print(f"Dataset guardado en: {output_path}")

    # Probar generación de metadatos
    print("\n=== Generando metadatos ===")
    metadata_path = create_metadata(dataset)
    print(f"Metadatos generados en: {metadata_path}")

    # Mostrar contenido de metadatos
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
    print("\nMetadatos generados:")
    print(json.dumps(metadata, indent=2, ensure_ascii=False)[:1000])
    print("...")
