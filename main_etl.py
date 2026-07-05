#!/usr/bin/env python3
"""
Pipeline ETL completo para TrafficVision
Ejecuta las fases Extract, Transform, Load en secuencia

Proyecto: TrafficVision - Análisis Inteligente del Tráfico Urbano
Universidad Europea de Madrid - Computación I
Fase A2: ETL y Construcción del Dataset
"""

import sys
import os
import logging
from datetime import datetime, timedelta
import argparse
import pandas as pd

# Agregar src al path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.etl import extract, transform, load
from src.utils import config, validation

# Configurar logging
os.makedirs(config.METADATA_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format=config.LOG_FORMAT,
    handlers=[
        logging.FileHandler(config.ETL_LOG_PATH, mode='w', encoding='utf-8')
    ],
    force=True
)
logger = logging.getLogger(__name__)


def print_header():
    """Imprime el encabezado del programa"""
    header = """
╔══════════════════════════════════════════════════════════════════╗
║                        TRAFFICVISION                             ║
║          Análisis Inteligente del Tráfico Urbano                 ║
║                                                                  ║
║              Universidad Europea de Madrid                       ║
║                    Computación I - 2025/26                       ║
║                                                                  ║
║                Fase A2: Pipeline ETL Completo                    ║
╚══════════════════════════════════════════════════════════════════╝
    """
    print(header)


def run_etl_pipeline(fecha_inicio=None, fecha_fin=None, max_images=1000, skip_validation=False):
    """
    Ejecuta el pipeline ETL completo

    Args:
        fecha_inicio: Fecha inicial para datos (YYYY-MM-DD)
        fecha_fin: Fecha final para datos (YYYY-MM-DD)
        max_images: Número máximo de imágenes a descargar
        skip_validation: Si es True, omite la validación

    Returns:
        DataFrame con el dataset final
    """
    logger.info("=" * 80)
    logger.info("INICIANDO PIPELINE ETL - TRAFFICVISION")
    logger.info("=" * 80)
    logger.info(f"Fecha de ejecución: {datetime.now().isoformat()}")
    logger.info(f"Periodo de datos: {fecha_inicio} a {fecha_fin}")
    logger.info(f"Imágenes máximas: {max_images}")
    logger.info("=" * 80)

    try:
        # =========================================================================
        # FASE 1: EXTRACCIÓN
        # =========================================================================
        logger.info("")
        logger.info("█" * 80)
        logger.info("FASE 1: EXTRACCIÓN DE DATOS")
        logger.info("█" * 80)

        # Extraer incidencias DGT
        logger.info("\n[1/4] Extrayendo incidencias de tráfico (DGT NAP)...")
        incidents_df = extract.extract_dgt_incidents()
        logger.info(f"✓ Incidencias extraídas: {len(incidents_df)} registros")

        # Extraer ubicaciones de cámaras
        logger.info("\n[2/4] Extrayendo ubicaciones de cámaras (Ayuntamiento Madrid)...")
        cameras_df = extract.extract_madrid_cameras_locations()
        logger.info(f"✓ Cámaras detectadas: {len(cameras_df)} ubicaciones")

        # Descargar / leer imágenes de cámaras
        logger.info(f"\n[3/4] Procesando imágenes de cámaras (máx online: {max_images})...")
        images_df = extract.extract_camera_images(cameras_df, max_images=max_images)
        logger.info(f"✓ Imágenes procesadas: {len(images_df)} archivos")

        # Si las imágenes tienen timestamps reales, usamos ese rango para la meteorología
        if not images_df.empty and "timestamp" in images_df.columns:
            image_timestamps = pd.to_datetime(images_df["timestamp"], errors="coerce")
            image_timestamps = image_timestamps.dropna()

            if not image_timestamps.empty:
                fecha_inicio = image_timestamps.min().strftime("%Y-%m-%d")
                fecha_fin = image_timestamps.max().strftime("%Y-%m-%d")

                logger.info(
                    f"✓ Rango temporal ajustado según imágenes reales: "
                    f"{fecha_inicio} a {fecha_fin}"
                )

        # Extraer datos meteorológicos
        logger.info("\n[4/4] Extrayendo datos meteorológicos (AEMET)...")
        weather_df = extract.extract_aemet_data(fecha_inicio, fecha_fin, config.AEMET_API_KEY)
        logger.info(f"✓ Registros meteorológicos: {len(weather_df)} datos")

        logger.info("\n" + "=" * 80)
        logger.info("RESUMEN FASE 1:")
        logger.info(f"  • Incidencias: {len(incidents_df)}")
        logger.info(f"  • Cámaras: {len(cameras_df)}")
        logger.info(f"  • Imágenes: {len(images_df)}")
        logger.info(f"  • Datos meteorológicos: {len(weather_df)}")
        logger.info("=" * 80)

        # =========================================================================
        # FASE 2: TRANSFORMACIÓN
        # =========================================================================
        logger.info("")
        logger.info("█" * 80)
        logger.info("FASE 2: TRANSFORMACIÓN Y LIMPIEZA")
        logger.info("█" * 80)

        logger.info("\n[1/2] Creando dataset integrado...")
        dataset_final = transform.create_final_dataset(incidents_df, weather_df, images_df)
        logger.info(f"✓ Dataset integrado creado: {len(dataset_final)} registros")

        logger.info("\n[2/2] Verificando estructura del dataset...")
        logger.info(f"  • Columnas: {len(dataset_final.columns)}")
        logger.info(f"  • Columnas presentes: {dataset_final.columns.tolist()}")

        logger.info("\n" + "=" * 80)
        logger.info("RESUMEN FASE 2:")
        logger.info(f"  • Registros finales: {len(dataset_final)}")
        logger.info(f"  • Columnas: {len(dataset_final.columns)}")
        logger.info("=" * 80)

        # =========================================================================
        # FASE 3: VALIDACIÓN (opcional)
        # =========================================================================
        if not skip_validation:
            logger.info("")
            logger.info("█" * 80)
            logger.info("FASE 3: VALIDACIÓN DE CALIDAD")
            logger.info("█" * 80)

            logger.info("\n[1/2] Ejecutando validaciones...")
            validation_report = validation.validate_dataset(dataset_final)

            # Mostrar resumen
            summary = validation.generate_validation_summary(validation_report)
            print("\n" + summary)

            logger.info("\n[2/2] Guardando reporte de validación...")
            load.save_validation_report(validation_report)
            logger.info(f"✓ Reporte guardado: {config.VALIDATION_REPORT_PATH}")

            # Verificar si hay errores críticos
            if validation_report['estado'] == 'invalido':
                logger.warning("\n⚠ ADVERTENCIA: El dataset tiene errores de validación")
                logger.warning("Revise el reporte de validación para más detalles")
                # No detenemos el proceso, pero advertimos
        else:
            logger.info("\nValidación omitida (--skip-validation)")

        # =========================================================================
        # FASE 4: CARGA Y ALMACENAMIENTO
        # =========================================================================
        logger.info("")
        logger.info("█" * 80)
        logger.info("FASE 4: ALMACENAMIENTO")
        logger.info("█" * 80)

        logger.info("\n[1/2] Guardando dataset final...")
        dataset_path = load.save_dataset(dataset_final)
        logger.info(f"✓ Dataset guardado: {dataset_path}")

        logger.info("\n[2/2] Generando metadatos...")
        metadata_path = load.create_metadata(dataset_final)
        logger.info(f"✓ Metadatos generados: {metadata_path}")

        logger.info("\n" + "=" * 80)
        logger.info("RESUMEN FASE 4:")
        logger.info(f"  • Dataset CSV: {dataset_path}")
        logger.info(f"  • Metadatos JSON: {metadata_path}")
        if not skip_validation:
            logger.info(f"  • Validación: {config.VALIDATION_REPORT_PATH}")
        logger.info(f"  • Log: {config.ETL_LOG_PATH}")
        logger.info("=" * 80)

        # =========================================================================
        # RESUMEN FINAL
        # =========================================================================
        logger.info("")
        logger.info("╔" + "═" * 78 + "╗")
        logger.info("║" + " " * 20 + "PIPELINE ETL COMPLETADO EXITOSAMENTE" + " " * 22 + "║")
        logger.info("╚" + "═" * 78 + "╝")

        print("\n" + "=" * 80)
        print("ARCHIVOS GENERADOS:")
        print(f"  ✓ Dataset final: {dataset_path}")
        print(f"  ✓ Metadatos: {metadata_path}")
        if not skip_validation:
            print(f"  ✓ Validación: {config.VALIDATION_REPORT_PATH}")
        print(f"  ✓ Log: {config.ETL_LOG_PATH}")
        print(f"  ✓ Imágenes: {config.CAMERAS_RAW_DIR}")
        print("=" * 80)

        print("\nESTADÍSTICAS DEL DATASET:")
        print(f"  • Registros totales: {len(dataset_final)}")
        print(f"  • Columnas: {len(dataset_final.columns)}")
        if 'tiene_incidencia' in dataset_final.columns:
            con_incidencia = dataset_final['tiene_incidencia'].sum()
            print(f"  • Registros con incidencias: {con_incidencia}")
        if 'id_camara' in dataset_final.columns:
            camaras_unicas = dataset_final['id_camara'].nunique()
            print(f"  • Cámaras únicas: {camaras_unicas}")
        if 'zona_madrid' in dataset_final.columns:
            zonas = dataset_final['zona_madrid'].nunique()
            print(f"  • Zonas de Madrid: {zonas}")

        print("\n" + "=" * 80)
        print("Para visualizar el dataset, ejecute:")
        print("  • pandas: pd.read_csv('data/processed/dataset_final.csv')")
        print("  • Jupyter: jupyter notebook notebooks/exploratory_analysis.ipynb")
        print("=" * 80 + "\n")

        return dataset_final

    except Exception as e:
        logger.error("=" * 80)
        logger.error("ERROR EN PIPELINE ETL")
        logger.error("=" * 80)
        logger.error(f"Error: {e}", exc_info=True)
        logger.error("=" * 80)
        raise


def parse_arguments():
    """
    Parsea argumentos de línea de comandos

    Returns:
        Namespace con argumentos
    """
    parser = argparse.ArgumentParser(
        description='Pipeline ETL para TrafficVision - Análisis Inteligente del Tráfico Urbano',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos de uso:
  # Ejecución básica (últimos 7 días, 100 imágenes)
  python main_etl.py

  # Especificar periodo y número de imágenes
  python main_etl.py --fecha-inicio 2025-10-01 --fecha-fin 2025-10-07 --max-images 150

  # Omitir validación
  python main_etl.py --skip-validation

  # Modo debug con más detalles
  python main_etl.py --debug
        """
    )

    parser.add_argument(
        '--fecha-inicio',
        type=str,
        default=None,
        help='Fecha inicial para datos (YYYY-MM-DD). Por defecto: hace 7 días'
    )

    parser.add_argument(
        '--fecha-fin',
        type=str,
        default=None,
        help='Fecha final para datos (YYYY-MM-DD). Por defecto: hoy'
    )

    parser.add_argument(
        '--max-images',
        type=int,
        default=1000,
        help='Número máximo de imágenes a descargar (default: 1000)'
    )

    parser.add_argument(
        '--skip-validation',
        action='store_true',
        help='Omitir fase de validación'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Activar modo debug con más detalles'
    )

    return parser.parse_args()


def main():
    """Función principal"""
    # Imprimir encabezado
    print_header()

    # Parsear argumentos
    args = parse_arguments()

    # Configurar nivel de logging
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Modo debug activado")

    # Configurar fechas
    if args.fecha_fin is None:
        fecha_fin = datetime.now()
    else:
        fecha_fin = datetime.strptime(args.fecha_fin, '%Y-%m-%d')

    if args.fecha_inicio is None:
        fecha_inicio = fecha_fin - timedelta(days=7)
    else:
        fecha_inicio = datetime.strptime(args.fecha_inicio, '%Y-%m-%d')

    # Formatear fechas
    fecha_inicio_str = fecha_inicio.strftime('%Y-%m-%d')
    fecha_fin_str = fecha_fin.strftime('%Y-%m-%d')

    # Ejecutar pipeline
    try:
        dataset = run_etl_pipeline(
            fecha_inicio=fecha_inicio_str,
            fecha_fin=fecha_fin_str,
            max_images=args.max_images,
            skip_validation=args.skip_validation
        )

        # Retornar código de éxito
        return 0

    except KeyboardInterrupt:
        print("\n\n⚠ Pipeline interrumpido por el usuario")
        logger.warning("Pipeline interrumpido por el usuario")
        return 130

    except Exception as e:
        print(f"\n\n✗ ERROR: {e}")
        logger.error(f"Pipeline falló: {e}")
        return 1


if __name__ == '__main__':
    sys.exit(main())
