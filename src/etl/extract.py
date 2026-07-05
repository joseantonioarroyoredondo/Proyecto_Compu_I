"""
Módulo de extracción de datos para TrafficVision.
Obtiene datos crudos de DGT, Madrid, AEMET y también permite leer imágenes locales.
"""

import os
import sys
import time
import json
import logging
import requests
import pandas as pd
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
from datetime import datetime
from PIL import Image
from io import BytesIO

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.utils import config

logging.basicConfig(
    level=logging.INFO,
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(config.ETL_LOG_PATH),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


def extract_dgt_incidents():
    logger.info("Iniciando extracción de incidencias DGT...")

    try:
        response = requests.get(
            config.DGT_INCIDENTS_DATEX2_URL,
            headers=config.HTTP_HEADERS,
            timeout=config.TIMEOUT_SECONDS * 2
        )

        if response.status_code != 200:
            logger.warning("No se pudo acceder a DGT, generando incidencias de ejemplo")
            return _generate_sample_incidents()

        try:
            from lxml import etree
            parser = etree.XMLParser(recover=True, encoding="utf-8")
            root = etree.fromstring(response.content, parser=parser)
        except Exception:
            root = ET.fromstring(response.content)

        ns = {
            "sit": "http://datex2.eu/schema/3/situation",
            "com": "http://datex2.eu/schema/3/common",
            "loc": "http://datex2.eu/schema/3/locationReferencing"
        }

        incidents = []
        situations = root.findall(".//sit:situation", ns)

        if not situations:
            situations = root.findall(".//situation")

        for situation in situations:
            try:
                situation_record = situation.find(".//sit:situationRecord", ns)
                if situation_record is None:
                    situation_record = situation.find(".//situationRecord")

                if situation_record is None:
                    continue

                situation_id = situation_record.get("id", "unknown")

                version_time = situation_record.find(".//sit:situationRecordVersionTime", ns)
                if version_time is None:
                    version_time = situation_record.find(".//situationRecordVersionTime")

                timestamp_str = (
                    version_time.text
                    if version_time is not None and version_time.text
                    else datetime.now().isoformat()
                )

                record_type = situation_record.get(
                    "{http://www.w3.org/2001/XMLSchema-instance}type", ""
                )

                tipo = "otro"
                if "Accident" in record_type:
                    tipo = "accidente"
                elif "AbnormalTraffic" in record_type or "TrafficCongestion" in record_type:
                    tipo = "atasco"
                elif "RoadWorks" in record_type or "Construction" in record_type:
                    tipo = "obras"

                lat, lon = None, None
                point_coords = situation_record.findall(".//loc:pointCoordinates", ns)

                if not point_coords:
                    point_coords = situation_record.findall(".//pointCoordinates")

                for coords in point_coords:
                    lat_elem = coords.find("loc:latitude", ns)
                    if lat_elem is None:
                        lat_elem = coords.find("latitude")

                    lon_elem = coords.find("loc:longitude", ns)
                    if lon_elem is None:
                        lon_elem = coords.find("longitude")

                    if lat_elem is not None and lat_elem.text:
                        lat = float(lat_elem.text)
                    if lon_elem is not None and lon_elem.text:
                        lon = float(lon_elem.text)

                    if lat is not None and lon is not None:
                        break

                if lat is None or lon is None:
                    continue

                descripcion = "Sin descripción"

                location_name = situation_record.find(".//com:value", ns)
                if location_name is None:
                    location_name = situation_record.find(".//value")

                if location_name is not None and location_name.text:
                    descripcion = location_name.text

                severity = situation_record.find(".//sit:severity", ns)
                if severity is None:
                    severity = situation_record.find(".//severity")

                gravedad = severity.text if severity is not None and severity.text else "medium"

                if (
                    config.MADRID_BOUNDS["lat_min"] <= lat <= config.MADRID_BOUNDS["lat_max"]
                    and config.MADRID_BOUNDS["lon_min"] <= lon <= config.MADRID_BOUNDS["lon_max"]
                ):
                    incidents.append({
                        "id": situation_id,
                        "timestamp": timestamp_str,
                        "tipo": tipo,
                        "latitud": lat,
                        "longitud": lon,
                        "descripcion": descripcion,
                        "gravedad": gravedad
                    })

            except Exception:
                continue

        if incidents:
            df = pd.DataFrame(incidents)
            logger.info(f"Incidencias reales extraídas: {len(df)}")
            return df

        logger.warning("No se encontraron incidencias en Madrid")
        return _generate_sample_incidents()

    except Exception as e:
        logger.error(f"Error extrayendo incidencias: {e}")
        return _generate_sample_incidents()


def _generate_sample_incidents():
    import random
    from datetime import timedelta

    logger.info("Generando incidencias de ejemplo...")

    data = []
    tipos = ["accidente", "atasco", "obras", "otro"]
    base_time = datetime.now()

    for i in range(50):
        timestamp = base_time - timedelta(hours=random.randint(0, 7 * 24))
        lat = random.uniform(config.MADRID_BOUNDS["lat_min"], config.MADRID_BOUNDS["lat_max"])
        lon = random.uniform(config.MADRID_BOUNDS["lon_min"], config.MADRID_BOUNDS["lon_max"])

        data.append({
            "id": f"INC_{i:04d}",
            "timestamp": timestamp.isoformat(),
            "tipo": random.choice(tipos),
            "latitud": round(lat, 6),
            "longitud": round(lon, 6),
            "descripcion": "Incidencia generada para pruebas",
            "gravedad": random.choice(["leve", "moderada", "grave"])
        })

    return pd.DataFrame(data)


def extract_madrid_cameras_locations():
    logger.info("Extrayendo ubicaciones de cámaras de Madrid...")

    try:
        response = requests.get(
            config.MADRID_CAMERAS_KML,
            headers=config.HTTP_HEADERS,
            timeout=config.TIMEOUT_SECONDS
        )

        if response.status_code != 200:
            logger.warning("No se pudo obtener el KML")
            return _generate_sample_cameras()

        try:
            from lxml import etree
            parser = etree.XMLParser(recover=True, encoding="utf-8")
            root = etree.fromstring(response.content, parser=parser)
        except Exception:
            root = ET.fromstring(response.content)

        ns = {"kml": "http://earth.google.com/kml/2.2"}
        placemarks = root.findall(".//kml:Placemark", ns)

        if not placemarks:
            placemarks = root.findall(".//Placemark")

        cameras = []

        for placemark in placemarks:
            try:
                numero = None
                nombre = None

                data_elements = placemark.findall(".//kml:Data", ns)
                if not data_elements:
                    data_elements = placemark.findall(".//Data")

                for data in data_elements:
                    name_attr = data.get("name")
                    value_elem = data.find("kml:Value", ns)

                    if value_elem is None:
                        value_elem = data.find("Value")

                    if value_elem is not None and value_elem.text:
                        if name_attr == "Numero":
                            numero = value_elem.text
                        elif name_attr == "Nombre":
                            nombre = value_elem.text

                camera_id = f"CAM_{numero}" if numero else "unknown"

                coordinates = placemark.find(".//kml:coordinates", ns)
                if coordinates is None:
                    coordinates = placemark.find(".//coordinates")

                if coordinates is None or not coordinates.text:
                    continue

                coords_text = coordinates.text.strip()
                lon, lat, *_ = coords_text.split(",")

                description = placemark.find("kml:description", ns)
                if description is None:
                    description = placemark.find("description")

                url_imagen = None

                if description is not None and description.text:
                    import html
                    desc_text = html.unescape(description.text)
                    soup = BeautifulSoup(desc_text, "html.parser")
                    img_tag = soup.find("img")

                    if img_tag and img_tag.get("src"):
                        url_imagen = img_tag["src"]
                        if not url_imagen.startswith("http"):
                            url_imagen = "https://" + url_imagen

                cameras.append({
                    "id_camara": camera_id,
                    "nombre": nombre or camera_id,
                    "numero": numero,
                    "latitud": float(lat),
                    "longitud": float(lon),
                    "url_imagen": url_imagen
                })

            except Exception:
                continue

        df = pd.DataFrame(cameras)

        if df.empty:
            return _generate_sample_cameras()

        df = df[
            (df["latitud"] >= config.MADRID_BOUNDS["lat_min"]) &
            (df["latitud"] <= config.MADRID_BOUNDS["lat_max"]) &
            (df["longitud"] >= config.MADRID_BOUNDS["lon_min"]) &
            (df["longitud"] <= config.MADRID_BOUNDS["lon_max"])
        ]

        logger.info(f"Cámaras extraídas: {len(df)}")
        return df

    except Exception as e:
        logger.error(f"Error extrayendo cámaras: {e}")
        return _generate_sample_cameras()


def _generate_sample_cameras():
    import random

    cameras = []

    for i in range(20):
        lat = random.uniform(config.MADRID_BOUNDS["lat_min"], config.MADRID_BOUNDS["lat_max"])
        lon = random.uniform(config.MADRID_BOUNDS["lon_min"], config.MADRID_BOUNDS["lon_max"])

        cameras.append({
            "id_camara": f"CAM_{i:03d}",
            "nombre": f"Camara {i}",
            "numero": str(i),
            "latitud": round(lat, 6),
            "longitud": round(lon, 6),
            "url_imagen": None
        })

    return pd.DataFrame(cameras)


def extract_camera_images(camera_df=None, output_dir=None, max_images=100):
    """
    Función principal de extracción de imágenes.

    Si existen imágenes locales organizadas en carpetas:
        data/raw/camaras/634/634_2025-10-27_08-27-10.jpg

    entonces usa esas imágenes.

    Si no existen carpetas locales, descarga imágenes de Internet como hacía antes.
    """

    if output_dir is None:
        output_dir = config.CAMERAS_RAW_DIR

    if _has_local_camera_dataset(output_dir):
        logger.info("Dataset local de cámaras detectado. Leyendo imágenes locales...")
        return extract_camera_images_local(base_dir=output_dir, max_images=None)
    
    logger.info("No se detectó dataset local. Descargando imágenes desde Internet...")
    return extract_camera_images_online(camera_df, output_dir, max_images)


def _has_local_camera_dataset(base_dir):
    if not os.path.exists(base_dir):
        return False

    for item in os.listdir(base_dir):
        path = os.path.join(base_dir, item)

        if os.path.isdir(path):
            for file in os.listdir(path):
                if file.lower().endswith((".jpg", ".jpeg", ".png")):
                    return True

    return False


def extract_camera_images_local(base_dir=None, max_images=None):
    """
    Lee imágenes locales de cámaras organizadas por carpetas.

    Estructura esperada:
        data/raw/camaras/
            634/
                634_2025-10-27_08-27-10.jpg
            668/
                668_2025-10-27_08-27-10.jpg

    Returns:
        DataFrame con:
        id_camara, timestamp, ruta_imagen, latitud, longitud
    """

    if base_dir is None:
        base_dir = config.CAMERAS_RAW_DIR

    logger.info(f"Leyendo imágenes locales desde: {base_dir}")

    images_data = []

    for id_camara in sorted(os.listdir(base_dir)):
        camera_folder = os.path.join(base_dir, id_camara)

        if not os.path.isdir(camera_folder):
            continue

        for filename in sorted(os.listdir(camera_folder)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue

            filepath = os.path.join(camera_folder, filename)

            try:
                timestamp = _parse_timestamp_from_filename(filename)

                lat, lon = _get_default_camera_coordinates(id_camara)

                images_data.append({
                    "id_camara": str(id_camara),
                    "timestamp": timestamp.isoformat(),
                    "ruta_imagen": filepath.replace("\\", "/"),
                    "latitud": lat,
                    "longitud": lon
                })

            except Exception as e:
                logger.warning(f"No se pudo procesar {filename}: {e}")

    df = pd.DataFrame(images_data)

    if df.empty:
        logger.warning("No se encontraron imágenes locales válidas")
        return df

    df = df.sort_values(["id_camara", "timestamp"]).reset_index(drop=True)

    if max_images is not None and len(df) > max_images:
        df = df.head(max_images)

    logger.info(f"Imágenes locales procesadas: {len(df)}")
    logger.info(f"Cámaras locales detectadas: {df['id_camara'].nunique()}")

    return df


def _parse_timestamp_from_filename(filename):
    """
    Extrae timestamp desde nombres como:
    634_2025-10-27_08-27-10.jpg
    """

    name = os.path.splitext(filename)[0]
    parts = name.split("_")

    if len(parts) < 3:
        raise ValueError("Formato de nombre no válido")

    fecha = parts[1]
    hora = parts[2].replace("-", ":")

    return datetime.strptime(f"{fecha} {hora}", "%Y-%m-%d %H:%M:%S")


def _get_default_camera_coordinates(id_camara):
    """
    Coordenadas aproximadas por defecto.

    Importante:
    Si más adelante tienes coordenadas reales de cada cámara,
    podemos sustituir esta función por una lectura desde CSV.
    """

    return 40.4168, -3.7038


def extract_camera_images_online(camera_df, output_dir=None, max_images=100):
    if output_dir is None:
        output_dir = config.CAMERAS_RAW_DIR

    if camera_df is None or camera_df.empty:
        logger.warning("No hay cámaras para descargar")
        return pd.DataFrame()

    logger.info(f"Descargando imágenes online de cámaras. Máximo: {max_images}")

    os.makedirs(output_dir, exist_ok=True)

    images_data = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cameras_to_process = camera_df.head(max_images)

    success_count = 0
    placeholder_count = 0

    for _, row in cameras_to_process.iterrows():
        camera_id = row["id_camara"]
        url = row.get("url_imagen")

        if pd.isna(url) or not url:
            image_path = _create_placeholder_image(camera_id, timestamp, output_dir)
            placeholder_count += 1

            images_data.append({
                "id_camara": camera_id,
                "timestamp": datetime.now().isoformat(),
                "ruta_imagen": image_path,
                "latitud": row["latitud"],
                "longitud": row["longitud"]
            })

            continue

        try:
            headers = {
                **config.HTTP_HEADERS,
                "Referer": "https://informo.madrid.es/"
            }

            response = requests.get(
                url,
                headers=headers,
                timeout=config.TIMEOUT_SECONDS,
                verify=True
            )

            if response.status_code == 200 and "image" in response.headers.get("Content-Type", ""):
                filename = f"{camera_id}_{timestamp}.jpg"
                filepath = os.path.join(output_dir, filename)

                try:
                    image = Image.open(BytesIO(response.content)).convert("RGB")

                    pixel = image.resize((1, 1)).getpixel((0, 0))
                    r, g, b = pixel

                    if b > 80 and r < 120 and g < 160:
                        logger.warning(f"SALTADA: {camera_id} - imagen no disponible")
                        continue

                    image.thumbnail(config.IMAGE_MAX_SIZE, Image.Resampling.LANCZOS)
                    image.save(filepath, "JPEG", quality=config.IMAGE_QUALITY)

                    images_data.append({
                        "id_camara": camera_id,
                        "timestamp": datetime.now().isoformat(),
                        "ruta_imagen": filepath.replace("\\", "/"),
                        "latitud": row["latitud"],
                        "longitud": row["longitud"]
                    })

                    success_count += 1

                except Exception as img_error:
                    logger.warning(f"Error procesando imagen de {camera_id}: {img_error}")
                    image_path = _create_placeholder_image(camera_id, timestamp, output_dir)
                    placeholder_count += 1

                    images_data.append({
                        "id_camara": camera_id,
                        "timestamp": datetime.now().isoformat(),
                        "ruta_imagen": image_path.replace("\\", "/"),
                        "latitud": row["latitud"],
                        "longitud": row["longitud"]
                    })

            else:
                image_path = _create_placeholder_image(camera_id, timestamp, output_dir)
                placeholder_count += 1

                images_data.append({
                    "id_camara": camera_id,
                    "timestamp": datetime.now().isoformat(),
                    "ruta_imagen": image_path.replace("\\", "/"),
                    "latitud": row["latitud"],
                    "longitud": row["longitud"]
                })

            time.sleep(config.REQUEST_DELAY_SECONDS)

        except Exception as e:
            logger.warning(f"Error descargando imagen de {camera_id}: {e}")

    df = pd.DataFrame(images_data)
    logger.info(f"Procesadas {len(df)} imágenes: {success_count} reales, {placeholder_count} placeholders")

    return df


def _create_placeholder_image(camera_id, timestamp, output_dir):
    from PIL import ImageDraw

    img = Image.new("RGB", (640, 480), color=(128, 128, 128))
    draw = ImageDraw.Draw(img)

    text = f"Placeholder\n{camera_id}"
    text_bbox = draw.textbbox((0, 0), text)

    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]

    position = ((640 - text_width) // 2, (480 - text_height) // 2)
    draw.text(position, text, fill=(255, 255, 255))

    filename = f"{camera_id}_{timestamp}_placeholder.jpg"
    filepath = os.path.join(output_dir, filename)

    img.save(filepath, "JPEG", quality=config.IMAGE_QUALITY)

    return filepath.replace("\\", "/")


def extract_aemet_data(fecha_inicio, fecha_fin, api_key=None):
    if api_key is None:
        api_key = config.AEMET_API_KEY

    logger.info(f"Extrayendo datos AEMET de {fecha_inicio} a {fecha_fin}")

    if not api_key:
        logger.warning("No hay API Key de AEMET. Generando datos meteorológicos de ejemplo")
        return _generate_sample_weather(fecha_inicio, fecha_fin)

    try:
        if "T" in fecha_inicio:
            fecha_inicio = fecha_inicio.split("T")[0]
        if "T" in fecha_fin:
            fecha_fin = fecha_fin.split("T")[0]

        url = (
            f"{config.AEMET_API_BASE}/valores/climatologicos/diarios/datos/"
            f"fechaini/{fecha_inicio}T00:00:00UTC/"
            f"fechafin/{fecha_fin}T23:59:59UTC/todasestaciones"
        )

        params = {"api_key": api_key}

        response = requests.get(
            url,
            params=params,
            headers=config.HTTP_HEADERS,
            timeout=config.TIMEOUT_SECONDS
        )

        if response.status_code == 200:
            result = response.json()
            datos_url = result.get("datos")

            if datos_url:
                time.sleep(config.REQUEST_DELAY_SECONDS)
                data_response = requests.get(datos_url, timeout=config.TIMEOUT_SECONDS * 2)

                if data_response.status_code == 200:
                    weather_data = data_response.json()

                    madrid_data = [
                        record for record in weather_data
                        if "MADRID" in record.get("nombre", "").upper()
                        or record.get("provincia", "").upper() == "MADRID"
                    ]

                    df = pd.DataFrame(madrid_data)
                    logger.info(f"Datos AEMET reales extraídos: {len(df)}")
                    return df

        logger.warning("No se pudieron obtener datos reales de AEMET")
        return _generate_sample_weather(fecha_inicio, fecha_fin)

    except Exception as e:
        logger.error(f"Error extrayendo datos AEMET: {e}")
        return _generate_sample_weather(fecha_inicio, fecha_fin)


def _generate_sample_weather(fecha_inicio, fecha_fin):
    import random
    from datetime import timedelta

    logger.info("Generando datos meteorológicos de ejemplo...")

    if isinstance(fecha_inicio, str):
        fecha_inicio = pd.to_datetime(fecha_inicio).to_pydatetime()

    if isinstance(fecha_fin, str):
        fecha_fin = pd.to_datetime(fecha_fin).to_pydatetime()

    data = []
    current_date = fecha_inicio

    while current_date <= fecha_fin:
        for hour in range(0, 24, 3):
            timestamp = current_date.replace(hour=hour, minute=0, second=0)

            data.append({
                "fecha": timestamp.strftime("%Y-%m-%d"),
                "timestamp": timestamp.isoformat(),
                "indicativo": "3195",
                "nombre": "MADRID RETIRO",
                "provincia": "MADRID",
                "altitud": "667",
                "temperatura": round(random.uniform(5, 30), 1),
                "temperatura_min": round(random.uniform(0, 15), 1),
                "temperatura_max": round(random.uniform(20, 35), 1),
                "precipitacion": round(random.uniform(0, 20) if random.random() < 0.3 else 0, 1),
                "humedad_relativa": round(random.uniform(30, 90), 0),
                "latitud": "40.4114",
                "longitud": "-3.6842"
            })

        current_date += timedelta(days=1)

    return pd.DataFrame(data)


def extract_historical_data(source="datos.gob.es"):
    logger.info(f"Extracción histórica desde {source} no implementada")
    return pd.DataFrame()


if __name__ == "__main__":
    logger.info("=== PRUEBA DE EXTRACCIÓN ===")

    incidents = extract_dgt_incidents()
    print("Incidencias:", len(incidents))

    cameras = extract_madrid_cameras_locations()
    print("Cámaras:", len(cameras))

    images = extract_camera_images(cameras, max_images=1000)
    print("Imágenes:", len(images))
    print(images.head())

    weather = extract_aemet_data("2025-10-27", "2025-11-03")
    print("Meteo:", len(weather))