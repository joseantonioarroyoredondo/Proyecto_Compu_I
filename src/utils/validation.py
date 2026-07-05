"""
Módulo de validación para TrafficVision
Valida calidad y completitud del dataset final
"""

import pandas as pd
import os
import logging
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


def validate_dataset(df):
    """
    Valida calidad del dataset final

    Comprueba:
    - Completitud de campos obligatorios
    - Rangos válidos de coordenadas
    - Consistencia de timestamps
    - Existencia de archivos de imágenes
    - Distribución temporal adecuada

    Args:
        df: DataFrame con el dataset final

    Returns:
        Dict con métricas de validación
    """
    logger.info("=== INICIANDO VALIDACIÓN DEL DATASET ===")

    report = {
        'estado': 'pendiente',
        'errores': [],
        'advertencias': [],
        'metricas': {}
    }

    # Validar estructura básica
    report = _validate_structure(df, report)

    # Validar completitud
    report = _validate_completeness(df, report)

    # Validar coordenadas geográficas
    report = _validate_coordinates(df, report)

    # Validar timestamps
    report = _validate_timestamps(df, report)

    # Validar imágenes
    report = _validate_images(df, report)

    # Validar rangos de datos
    report = _validate_data_ranges(df, report)

    # Validar requisitos mínimos
    report = _validate_minimum_requirements(df, report)

    # Determinar estado final
    if len(report['errores']) == 0:
        report['estado'] = 'valido'
        logger.info("✓ Dataset VÁLIDO - Todas las validaciones pasadas")
    else:
        report['estado'] = 'invalido'
        logger.error(f"✗ Dataset INVÁLIDO - {len(report['errores'])} errores encontrados")

    if len(report['advertencias']) > 0:
        logger.warning(f"⚠ {len(report['advertencias'])} advertencias encontradas")

    return report


def _validate_structure(df, report):
    """
    Valida la estructura del dataset (columnas requeridas)

    Args:
        df: DataFrame
        report: Dict con reporte de validación

    Returns:
        Dict actualizado con resultados
    """
    logger.info("Validando estructura del dataset...")

    required_columns = [
        'id_registro', 'timestamp', 'id_camara', 'latitud', 'longitud',
        'zona_madrid', 'tiene_incidencia', 'ruta_imagen'
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        report['errores'].append({
            'tipo': 'estructura',
            'mensaje': f'Columnas obligatorias faltantes: {missing_columns}'
        })
    else:
        logger.info("✓ Estructura correcta - Todas las columnas obligatorias presentes")

    report['metricas']['total_columnas'] = len(df.columns)
    report['metricas']['total_registros'] = len(df)

    return report


def _validate_completeness(df, report):
    """
    Valida la completitud de los datos

    Args:
        df: DataFrame
        report: Dict con reporte de validación

    Returns:
        Dict actualizado con resultados
    """
    logger.info("Validando completitud de datos...")

    total_cells = len(df) * len(df.columns)
    null_cells = df.isna().sum().sum()

    completeness = (1 - null_cells / total_cells) * 100 if total_cells > 0 else 0
    report['metricas']['completitud'] = round(completeness, 2)

    logger.info(f"Completitud: {completeness:.2f}%")

    if completeness < config.MIN_COMPLETENESS_PERCENT:
        report['errores'].append({
            'tipo': 'completitud',
            'mensaje': f'Completitud insuficiente: {completeness:.2f}% (mínimo: {config.MIN_COMPLETENESS_PERCENT}%)'
        })
    else:
        logger.info(f"✓ Completitud aceptable: {completeness:.2f}%")

    # Validar campos obligatorios sin nulos
    required_non_null = ['id_registro', 'timestamp', 'id_camara', 'latitud', 'longitud', 'ruta_imagen']

    for col in required_non_null:
        if col in df.columns:
            null_count = df[col].isna().sum()
            if null_count > 0:
                report['errores'].append({
                    'tipo': 'completitud',
                    'mensaje': f'Campo obligatorio {col} tiene {null_count} valores nulos'
                })

    return report


def _validate_coordinates(df, report):
    """
    Valida las coordenadas geográficas

    Args:
        df: DataFrame
        report: Dict con reporte de validación

    Returns:
        Dict actualizado con resultados
    """
    logger.info("Validando coordenadas geográficas...")

    if 'latitud' not in df.columns or 'longitud' not in df.columns:
        report['errores'].append({
            'tipo': 'coordenadas',
            'mensaje': 'Columnas de coordenadas no encontradas'
        })
        return report

    # Validar rangos
    coords_valid = (
        (df['latitud'] >= config.MADRID_BOUNDS['lat_min']) &
        (df['latitud'] <= config.MADRID_BOUNDS['lat_max']) &
        (df['longitud'] >= config.MADRID_BOUNDS['lon_min']) &
        (df['longitud'] <= config.MADRID_BOUNDS['lon_max'])
    )

    valid_count = coords_valid.sum()
    invalid_count = len(df) - valid_count

    report['metricas']['coordenadas_validas'] = int(valid_count)
    report['metricas']['coordenadas_invalidas'] = int(invalid_count)

    logger.info(f"Coordenadas válidas: {valid_count}/{len(df)}")

    if invalid_count > 0:
        porcentaje_invalido = (invalid_count / len(df)) * 100
        if porcentaje_invalido > 5:  # Más del 5% inválidas
            report['errores'].append({
                'tipo': 'coordenadas',
                'mensaje': f'{invalid_count} coordenadas fuera de los límites de Madrid ({porcentaje_invalido:.1f}%)'
            })
        else:
            report['advertencias'].append({
                'tipo': 'coordenadas',
                'mensaje': f'{invalid_count} coordenadas fuera de los límites de Madrid ({porcentaje_invalido:.1f}%)'
            })
    else:
        logger.info("✓ Todas las coordenadas son válidas")

    return report


def _validate_timestamps(df, report):
    """
    Valida la consistencia de timestamps

    Args:
        df: DataFrame
        report: Dict con reporte de validación

    Returns:
        Dict actualizado con resultados
    """
    logger.info("Validando timestamps...")

    if 'timestamp' not in df.columns:
        report['errores'].append({
            'tipo': 'timestamps',
            'mensaje': 'Columna timestamp no encontrada'
        })
        return report

    # Convertir a datetime si no lo es
    timestamps = pd.to_datetime(df['timestamp'], errors='coerce')

    # Contar timestamps inválidos
    invalid_timestamps = timestamps.isna().sum()

    if invalid_timestamps > 0:
        report['errores'].append({
            'tipo': 'timestamps',
            'mensaje': f'{invalid_timestamps} timestamps inválidos'
        })

    # Calcular rango temporal
    if not timestamps.dropna().empty:
        min_date = timestamps.min()
        max_date = timestamps.max()
        days = (max_date - min_date).days

        report['metricas']['fecha_inicio'] = min_date.isoformat() if pd.notna(min_date) else None
        report['metricas']['fecha_fin'] = max_date.isoformat() if pd.notna(max_date) else None
        report['metricas']['dias_datos'] = days

        logger.info(f"Rango temporal: {days} días ({min_date.date()} a {max_date.date()})")

        if days < config.MIN_DAYS:
            report['errores'].append({
                'tipo': 'timestamps',
                'mensaje': f'Rango temporal insuficiente: {days} días (mínimo: {config.MIN_DAYS} días)'
            })
        else:
            logger.info(f"✓ Rango temporal adecuado: {days} días")

    return report


def _validate_images(df, report):
    """
    Valida la existencia de archivos de imágenes

    Args:
        df: DataFrame
        report: Dict con reporte de validación

    Returns:
        Dict actualizado con resultados
    """
    logger.info("Validando existencia de imágenes...")

    if 'ruta_imagen' not in df.columns:
        report['errores'].append({
            'tipo': 'imagenes',
            'mensaje': 'Columna ruta_imagen no encontrada'
        })
        return report

    # Verificar existencia de archivos
    images_exist = df['ruta_imagen'].apply(
        lambda x: os.path.exists(str(x)) if pd.notna(x) else False
    )

    found_count = images_exist.sum()
    missing_count = len(df) - found_count

    report['metricas']['imagenes_encontradas'] = int(found_count)
    report['metricas']['imagenes_faltantes'] = int(missing_count)

    logger.info(f"Imágenes encontradas: {found_count}/{len(df)}")

    if missing_count > 0:
        porcentaje_faltante = (missing_count / len(df)) * 100
        if porcentaje_faltante > 10:  # Más del 10% faltantes
            report['errores'].append({
                'tipo': 'imagenes',
                'mensaje': f'{missing_count} imágenes no encontradas ({porcentaje_faltante:.1f}%)'
            })
        else:
            report['advertencias'].append({
                'tipo': 'imagenes',
                'mensaje': f'{missing_count} imágenes no encontradas ({porcentaje_faltante:.1f}%)'
            })

    # Contar imágenes únicas
    if 'id_camara' in df.columns:
        unique_cameras = df['id_camara'].nunique()
        report['metricas']['camaras_unicas'] = int(unique_cameras)
        logger.info(f"Cámaras únicas: {unique_cameras}")

    return report


def _validate_data_ranges(df, report):
    """
    Valida los rangos de datos numéricos

    Args:
        df: DataFrame
        report: Dict con reporte de validación

    Returns:
        Dict actualizado con resultados
    """
    logger.info("Validando rangos de datos...")

    # Validar temperatura
    if 'temperatura_C' in df.columns:
        temp_min = df['temperatura_C'].min()
        temp_max = df['temperatura_C'].max()

        if pd.notna(temp_min) and pd.notna(temp_max):
            if temp_min < -20 or temp_max > 50:
                report['advertencias'].append({
                    'tipo': 'rangos',
                    'mensaje': f'Temperatura fuera de rango esperado: {temp_min:.1f}°C a {temp_max:.1f}°C'
                })

    # Validar precipitación
    if 'precipitacion_mm' in df.columns:
        precip_max = df['precipitacion_mm'].max()

        if pd.notna(precip_max) and precip_max > 200:
            report['advertencias'].append({
                'tipo': 'rangos',
                'mensaje': f'Precipitación máxima inusual: {precip_max:.1f} mm'
            })

    # Validar humedad
    if 'humedad_relativa' in df.columns:
        humedad_min = df['humedad_relativa'].min()
        humedad_max = df['humedad_relativa'].max()

        if pd.notna(humedad_min) and pd.notna(humedad_max):
            if humedad_min < 0 or humedad_max > 100:
                report['errores'].append({
                    'tipo': 'rangos',
                    'mensaje': f'Humedad relativa fuera de rango válido (0-100%): {humedad_min:.1f}% a {humedad_max:.1f}%'
                })

    # Validar hora
    if 'hora' in df.columns:
        hora_min = df['hora'].min()
        hora_max = df['hora'].max()

        if pd.notna(hora_min) and pd.notna(hora_max):
            if hora_min < 0 or hora_max > 23:
                report['errores'].append({
                    'tipo': 'rangos',
                    'mensaje': f'Hora fuera de rango válido (0-23): {hora_min} a {hora_max}'
                })

    logger.info("Validación de rangos completada")
    return report


def _validate_minimum_requirements(df, report):
    """
    Valida que se cumplan los requisitos mínimos del proyecto

    Args:
        df: DataFrame
        report: Dict con reporte de validación

    Returns:
        Dict actualizado con resultados
    """
    logger.info("Validando requisitos mínimos del proyecto...")

    # Requisito 1: Mínimo de registros
    if len(df) < config.MIN_RECORDS:
        report['errores'].append({
            'tipo': 'requisitos',
            'mensaje': f'Registros insuficientes: {len(df)} (mínimo: {config.MIN_RECORDS})'
        })
    else:
        logger.info(f"✓ Registros suficientes: {len(df)}")

    # Requisito 2: Mínimo de imágenes únicas
    if 'id_camara' in df.columns:
        unique_cameras = df['id_camara'].nunique()
        if unique_cameras < config.MIN_IMAGES:
            report['errores'].append({
                'tipo': 'requisitos',
                'mensaje': f'Imágenes únicas insuficientes: {unique_cameras} (mínimo: {config.MIN_IMAGES})'
            })
        else:
            logger.info(f"✓ Imágenes únicas suficientes: {unique_cameras}")

    # Requisito 3: Distribución de zonas
    if 'zona_madrid' in df.columns:
        zonas_count = df['zona_madrid'].nunique()
        if zonas_count < 3:
            report['advertencias'].append({
                'tipo': 'requisitos',
                'mensaje': f'Pocas zonas representadas: {zonas_count} (recomendado: 5)'
            })
        else:
            logger.info(f"✓ Zonas representadas: {zonas_count}")

    # Requisito 4: Datos de incidencias
    if 'tiene_incidencia' in df.columns:
        con_incidencia = df['tiene_incidencia'].sum()
        porcentaje = (con_incidencia / len(df)) * 100 if len(df) > 0 else 0
        report['metricas']['registros_con_incidencia'] = int(con_incidencia)
        report['metricas']['porcentaje_incidencias'] = round(porcentaje, 2)
        logger.info(f"Registros con incidencias: {con_incidencia} ({porcentaje:.1f}%)")

    return report


def generate_validation_summary(report):
    """
    Genera un resumen legible del reporte de validación

    Args:
        report: Dict con reporte de validación

    Returns:
        String con resumen formateado
    """
    summary = []
    summary.append("=" * 60)
    summary.append("RESUMEN DE VALIDACIÓN DEL DATASET")
    summary.append("=" * 60)

    # Estado
    estado_symbol = "✓" if report['estado'] == 'valido' else "✗"
    summary.append(f"\nEstado: {estado_symbol} {report['estado'].upper()}")

    # Métricas principales
    if 'metricas' in report:
        summary.append("\nMÉTRICAS PRINCIPALES:")
        metrics = report['metricas']

        if 'total_registros' in metrics:
            summary.append(f"  • Registros totales: {metrics['total_registros']}")
        if 'completitud' in metrics:
            summary.append(f"  • Completitud: {metrics['completitud']}%")
        if 'coordenadas_validas' in metrics:
            summary.append(f"  • Coordenadas válidas: {metrics['coordenadas_validas']}")
        if 'imagenes_encontradas' in metrics:
            summary.append(f"  • Imágenes encontradas: {metrics['imagenes_encontradas']}")
        if 'dias_datos' in metrics:
            summary.append(f"  • Días de datos: {metrics['dias_datos']}")

    # Errores
    if report['errores']:
        summary.append(f"\nERRORES ({len(report['errores'])}):")
        for i, error in enumerate(report['errores'], 1):
            summary.append(f"  {i}. [{error['tipo']}] {error['mensaje']}")

    # Advertencias
    if report['advertencias']:
        summary.append(f"\nADVERTENCIAS ({len(report['advertencias'])}):")
        for i, warning in enumerate(report['advertencias'], 1):
            summary.append(f"  {i}. [{warning['tipo']}] {warning['mensaje']}")

    summary.append("=" * 60)

    return "\n".join(summary)


if __name__ == '__main__':
    # Pruebas del módulo
    logger.info("=== PRUEBAS DEL MÓDULO DE VALIDACIÓN ===")

    # Crear dataset de prueba
    from src.etl import extract, transform
    from datetime import datetime, timedelta

    # Extraer y procesar datos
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

    # Validar
    print("\n=== VALIDACIÓN DEL DATASET ===")
    validation_report = validate_dataset(dataset)

    # Mostrar resumen
    print(generate_validation_summary(validation_report))

    # Mostrar reporte completo
    import json
    print("\n=== REPORTE COMPLETO ===")
    print(json.dumps(validation_report, indent=2, ensure_ascii=False))
