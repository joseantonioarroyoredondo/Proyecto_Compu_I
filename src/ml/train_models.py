"""
Script Principal de Entrenamiento de Modelos - TrafficVision

Este script entrena los tres modelos del proyecto:
1. CNN para clasificación de imágenes
2. Random Forest para predicción con datos numéricos
3. Modelo Híbrido (combinación de ambos)
"""

import pandas as pd
import numpy as np
import os
import sys
import argparse
from datetime import datetime

# Añadir directorio raíz al path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.cnn_model import TrafficImageCNN
from ml.random_forest_model import TrafficRandomForest
from ml.hybrid_model import HybridTrafficModel
from ml.data_preparation import prepare_data_for_ml


def train_all_models(dataset_path='data/processed/dataset_final.csv',
                     models_to_train=['cnn', 'rf', 'hybrid'],
                     epochs=50):
    """
    Entrena todos los modelos especificados

    Args:
        dataset_path: Ruta al dataset
        models_to_train: Lista de modelos a entrenar
        epochs: Número de épocas para modelos de deep learning
    """
    print("=" * 80)
    print("TRAFFICVISION - ENTRENAMIENTO DE MODELOS DE ML")
    print("=" * 80)
    print(f"\nFecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset: {dataset_path}")
    print(f"Modelos a entrenar: {', '.join(models_to_train)}")
    print(f"Epochs (DL): {epochs}")

    # Cargar dataset
    print("\n" + "=" * 80)
    print("CARGA DE DATOS")
    print("=" * 80)

    df = pd.read_csv(dataset_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    print(f"\n✓ Dataset cargado: {len(df)} registros")

    # Verificar columnas necesarias
    required_cols = ['ruta_imagen', 'tiene_incidencia']
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        print(f"⚠ Faltan columnas requeridas: {missing_cols}")
        return

    # Crear splits de datos si no existen
    ml_data_dir = 'data/processed/ml'
    if not os.path.exists(f'{ml_data_dir}/X_train.csv'):
        print("\n⚠ No se encontraron datos preprocesados. Ejecutando preparación...")
        prepare_data_for_ml(dataset_path)

    # Resultados de entrenamiento
    results = {}

    # ==========================================
    # 1. RANDOM FOREST
    # ==========================================
    if 'rf' in models_to_train:
        print("\n" + "=" * 80)
        print("ENTRENANDO RANDOM FOREST")
        print("=" * 80)

        try:
            # Cargar datos preprocesados
            X_train = pd.read_csv(f'{ml_data_dir}/X_train.csv')
            y_train = pd.read_csv(f'{ml_data_dir}/y_train.csv')['target']
            X_val = pd.read_csv(f'{ml_data_dir}/X_val.csv')
            y_val = pd.read_csv(f'{ml_data_dir}/y_val.csv')['target']
            X_test = pd.read_csv(f'{ml_data_dir}/X_test.csv')
            y_test = pd.read_csv(f'{ml_data_dir}/y_test.csv')['target']

            # Crear y entrenar modelo
            rf_model = TrafficRandomForest(n_estimators=200, max_depth=20, random_state=42)
            rf_model.train(X_train, y_train, feature_names=X_train.columns.tolist())

            # Evaluar
            rf_metrics = rf_model.evaluate(X_test, y_test)

            # Guardar modelo
            rf_model.save_model('models/rf_traffic_model.pkl')

            # Visualizaciones
            rf_model.plot_feature_importance(top_n=20)

            results['random_forest'] = rf_metrics
            print("\n✓ Random Forest entrenado y guardado exitosamente")

        except Exception as e:
            print(f"\n⚠ Error entrenando Random Forest: {e}")
            import traceback
            traceback.print_exc()

    # ==========================================
    # 2. CNN
    # ==========================================
    if 'cnn' in models_to_train:
        print("\n" + "=" * 80)
        print("ENTRENANDO CNN")
        print("=" * 80)

        try:
            # Crear modelo CNN
            cnn_model = TrafficImageCNN(img_height=224, img_width=224)

            # Cargar y preparar datos de imágenes
            print("\nPreparando datos de imágenes...")
            X, y = cnn_model.load_and_preprocess_images(df)

            # Split manual (70/15/15)
            from sklearn.model_selection import train_test_split

            # Train/temp split
            X_train_img, X_temp, y_train_img, y_temp = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )

            # Val/test split
            X_val_img, X_test_img, y_val_img, y_test_img = train_test_split(
                X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
            )

            print(f"\nSplit de datos:")
            print(f"  Train: {len(X_train_img)}")
            print(f"  Val: {len(X_val_img)}")
            print(f"  Test: {len(X_test_img)}")

            # Crear modelo (simple o transfer learning)
            # Opción 1: CNN simple
            # cnn_model.create_simple_cnn(num_classes=2)

            # Opción 2: Transfer Learning (recomendado)
            cnn_model.create_transfer_learning_model(base_model='MobileNetV2', num_classes=2)

            # Entrenar
            cnn_model.train(
                X_train_img, y_train_img,
                X_val_img, y_val_img,
                epochs=epochs,
                batch_size=32,
                use_augmentation=True
            )

            # Evaluar
            cnn_metrics = cnn_model.evaluate(X_test_img, y_test_img)

            # Guardar modelo
            cnn_model.save_model('models/cnn_traffic_model.h5')

            # Visualizaciones
            cnn_model.plot_training_history()

            results['cnn'] = cnn_metrics
            print("\n✓ CNN entrenada y guardada exitosamente")

        except Exception as e:
            print(f"\n⚠ Error entrenando CNN: {e}")
            import traceback
            traceback.print_exc()

    # ==========================================
    # 3. MODELO HÍBRIDO
    # ==========================================
    if 'hybrid' in models_to_train:
        print("\n" + "=" * 80)
        print("ENTRENANDO MODELO HÍBRIDO")
        print("=" * 80)

        try:
            # Crear modelo híbrido
            hybrid_model = HybridTrafficModel(img_height=224, img_width=224)

            # Preparar datos (imágenes + numéricos)
            print("\nPreparando datos para modelo híbrido...")

            # Seleccionar columnas numéricas
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            exclude_cols = ['tiene_incidencia', 'id_registro']
            numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

            X_images, X_numeric, y = hybrid_model.prepare_data(
                df,
                numeric_cols=numeric_cols
            )

            # Split manual
            from sklearn.model_selection import train_test_split

            # Train/temp split
            indices = np.arange(len(X_images))
            train_idx, temp_idx = train_test_split(
                indices, test_size=0.3, random_state=42, stratify=y
            )

            val_idx, test_idx = train_test_split(
                temp_idx, test_size=0.5, random_state=42, stratify=y[temp_idx]
            )

            # Dividir datos
            X_images_train, X_images_val, X_images_test = X_images[train_idx], X_images[val_idx], X_images[test_idx]
            X_numeric_train, X_numeric_val, X_numeric_test = X_numeric[train_idx], X_numeric[val_idx], X_numeric[test_idx]
            y_train_hyb, y_val_hyb, y_test_hyb = y[train_idx], y[val_idx], y[test_idx]

            print(f"\nSplit de datos:")
            print(f"  Train: {len(X_images_train)}")
            print(f"  Val: {len(X_images_val)}")
            print(f"  Test: {len(X_images_test)}")

            # Crear modelo
            hybrid_model.create_model(base_cnn='MobileNetV2', num_classes=2)

            # Entrenar
            hybrid_model.train(
                X_images_train, X_numeric_train, y_train_hyb,
                X_images_val, X_numeric_val, y_val_hyb,
                epochs=epochs,
                batch_size=32
            )

            # Evaluar
            hybrid_metrics = hybrid_model.evaluate(X_images_test, X_numeric_test, y_test_hyb)

            # Guardar modelo
            hybrid_model.save_model('models/hybrid_traffic_model.h5')

            # Visualizaciones
            hybrid_model.plot_training_history()

            results['hybrid'] = hybrid_metrics
            print("\n✓ Modelo Híbrido entrenado y guardado exitosamente")

        except Exception as e:
            print(f"\n⚠ Error entrenando Modelo Híbrido: {e}")
            import traceback
            traceback.print_exc()

    # ==========================================
    # RESUMEN FINAL
    # ==========================================
    print("\n" + "=" * 80)
    print("RESUMEN DE ENTRENAMIENTO")
    print("=" * 80)

    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}:")
        print(f"  Accuracy: {metrics.get('accuracy', 'N/A'):.4f}")
        if 'auc_roc' in metrics and metrics['auc_roc']:
            print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")

    # Guardar resumen
    import json
    summary = {
        'fecha_entrenamiento': datetime.now().isoformat(),
        'dataset': dataset_path,
        'modelos_entrenados': list(results.keys()),
        'resultados': results
    }

    os.makedirs('models', exist_ok=True)
    with open('models/training_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n✓ Resumen guardado en: models/training_summary.json")
    print("\n" + "=" * 80)
    print("ENTRENAMIENTO COMPLETADO")
    print("=" * 80)


def main():
    """
    Función principal con argumentos de línea de comandos
    """
    parser = argparse.ArgumentParser(
        description='Entrenar modelos de ML para TrafficVision'
    )

    parser.add_argument(
        '--dataset',
        type=str,
        default='data/processed/dataset_final.csv',
        help='Ruta al dataset'
    )

    parser.add_argument(
        '--models',
        nargs='+',
        choices=['cnn', 'rf', 'hybrid', 'all'],
        default=['all'],
        help='Modelos a entrenar (cnn, rf, hybrid, o all)'
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Número de épocas para modelos de deep learning'
    )

    args = parser.parse_args()

    # Expandir 'all' a todos los modelos
    if 'all' in args.models:
        models_to_train = ['cnn', 'rf', 'hybrid']
    else:
        models_to_train = args.models

    # Entrenar modelos
    train_all_models(
        dataset_path=args.dataset,
        models_to_train=models_to_train,
        epochs=args.epochs
    )


if __name__ == '__main__':
    main()
