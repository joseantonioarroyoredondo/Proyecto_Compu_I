"""
Módulo de configuración para TrafficVision
Contiene URLs, API Keys y parámetros del sistema
"""

import os
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

# API Keys (usar variables de entorno)
AEMET_API_KEY = os.getenv('AEMET_API_KEY', '')

# URLs de fuentes de datos
DGT_NAP_BASE_URL = 'https://nap.dgt.es'
MADRID_CAMERAS_KML = 'http://datos.madrid.es/egob/catalogo/202088-0-trafico-camaras.kml'
AEMET_API_BASE = 'https://opendata.aemet.es/opendata/api'
DATOS_GOB_ES_BASE = 'https://datos.gob.es'

# Endpoints específicos de DGT (DATEX2)
# API real de incidencias en tiempo real (actualización cada 5 minutos)
DGT_INCIDENTS_DATEX2_URL = 'https://infocar.dgt.es/datex2/v3/dgt/SituationPublication/incidencias.xml'

# Parámetros de scraping
SCRAPING_INTERVAL_MINUTES = 10
SCRAPING_DURATION_HOURS = 24
MAX_RETRIES = 3
TIMEOUT_SECONDS = 30
REQUEST_DELAY_SECONDS = 1  # Pausa entre peticiones para respetar rate limits

# Zona geográfica (bounding box de Madrid)
MADRID_BOUNDS = {
    'lat_min': 40.30,
    'lat_max': 40.60,
    'lon_min': -3.90,
    'lon_max': -3.50
}

# Coordenadas del centro de Madrid (para cálculos de distancia)
MADRID_CENTER = {
    'lat': 40.4168,
    'lon': -3.7038
}

# Zonas de Madrid (para clasificación geográfica)
MADRID_ZONES = {
    'Centro': {'lat': 40.4168, 'lon': -3.7038},
    'Norte': {'lat': 40.5000, 'lon': -3.7038},
    'Sur': {'lat': 40.3500, 'lon': -3.7038},
    'Este': {'lat': 40.4168, 'lon': -3.6000},
    'Oeste': {'lat': 40.4168, 'lon': -3.8000}
}

# Parámetros de procesamiento de imágenes
IMAGE_FORMAT = 'JPEG'
IMAGE_QUALITY = 85  # Calidad de compresión JPEG (0-100)
IMAGE_MAX_SIZE = (1920, 1080)  # Tamaño máximo de imagen (ancho, alto)

# Parámetros de validación del dataset
MIN_COMPLETENESS_PERCENT = 90  # Porcentaje mínimo de completitud
MIN_RECORDS = 1000  # Número mínimo de registros
MIN_IMAGES = 100  # Número mínimo de imágenes
MIN_DAYS = 7  # Número mínimo de días de datos

# Rutas de directorios
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
METADATA_DIR = os.path.join(DATA_DIR, 'metadata')

# Rutas de subdirectorios de datos crudos
DGT_RAW_DIR = os.path.join(RAW_DATA_DIR, 'dgt')
CAMERAS_RAW_DIR = os.path.join(RAW_DATA_DIR, 'camaras')
AEMET_RAW_DIR = os.path.join(RAW_DATA_DIR, 'aemet')
HISTORIC_RAW_DIR = os.path.join(RAW_DATA_DIR, 'historico')

# Archivos de salida
DATASET_FINAL_PATH = os.path.join(PROCESSED_DATA_DIR, 'dataset_final.csv')
METADATA_JSON_PATH = os.path.join(METADATA_DIR, 'dataset_info.json')
VALIDATION_REPORT_PATH = os.path.join(METADATA_DIR, 'validation_report.json')
ETL_LOG_PATH = os.path.join(METADATA_DIR, 'etl_log.txt')

# Categorías de incidencias (para normalización)
INCIDENT_CATEGORIES = {
    'accidente': ['accidente', 'colisión', 'choque', 'vuelco'],
    'atasco': ['atasco', 'retención', 'tráfico denso', 'congestión'],
    'obras': ['obras', 'trabajos', 'mantenimiento'],
    'meteorología': ['lluvia', 'nieve', 'hielo', 'niebla', 'viento'],
    'otro': ['otro', 'desconocido', 'varios']
}

# Condiciones meteorológicas (para categorización)
WEATHER_CONDITIONS = {
    'soleado': {'precipitacion_max': 0, 'humedad_max': 60},
    'nublado': {'precipitacion_max': 0, 'humedad_min': 60},
    'lluvia': {'precipitacion_min': 0.1},
    'niebla': {'humedad_min': 90}
}

# Headers HTTP para peticiones
HTTP_HEADERS = {
    'User-Agent': 'TrafficVision/1.0 (Universidad Europea Madrid; Proyecto Computación I)',
    'Accept': 'application/json, text/html, application/xml',
}

# Configuración de logging
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
LOG_LEVEL = 'INFO'

# Días festivos en Madrid 2025 (para clasificación es_laboral)
FESTIVOS_2025 = [
    '2025-01-01', '2025-01-06', '2025-04-18', '2025-04-21',
    '2025-05-01', '2025-05-02', '2025-08-15', '2025-10-12',
    '2025-11-01', '2025-11-09', '2025-12-06', '2025-12-08', '2025-12-25'
]
