"""
Preparación de Datos para Machine Learning - TrafficVision

Este módulo contiene funciones para preparar el dataset para modelos de ML:
1. Balanceo de clases
2. Normalización de características numéricas
3. Encoding de variables categóricas
4. Split de datos (train/validation/test)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.utils import resample
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
import pickle
import os
import json
from datetime import datetime


class DataPreparator:
    """
    Clase para preparar datos para machine learning
    """

    def __init__(self, df, target_column='tiene_incidencia'):
        """
        Inicializa el preparador de datos

        Args:
            df: DataFrame con los datos
            target_column: Columna objetivo para la predicción
        """
        self.df = df.copy()
        self.target_column = target_column
        self.scalers = {}
        self.encoders = {}
        self.feature_names = []

    def balance_classes(self, method='smote', random_state=42):
        """
        Balancea las clases en el dataset

        Args:
            method: Método de balanceo ('smote', 'oversample', 'undersample', 'combined')
            random_state: Semilla aleatoria

        Returns:
            DataFrame balanceado
        """
        print("=" * 80)
        print("BALANCEO DE CLASES")
        print("=" * 80)

        # Verificar distribución actual
        class_distribution = self.df[self.target_column].value_counts()
        print(f"\nDistribución original:")
        print(class_distribution)

        # Verificar que hay al menos 2 clases
        if len(class_distribution) < 2:
            print(f"\n⚠️ ADVERTENCIA: Solo hay {len(class_distribution)} clase(s) en el dataset")
            print("No se puede hacer balanceo. Retornando dataset sin cambios.")
            print("\nPosibles causas:")
            print("  1. Todas las filas tienen el mismo valor de target")
            print("  2. Se filtraron demasiadas filas al eliminar valores nulos")
            print("\nRecomendación: Revisar el dataset original")
            self.df_balanced = self.df
            return self.df

        print(f"Ratio: {class_distribution.min() / class_distribution.max():.3f}")

        # Separar features y target
        # Seleccionar solo columnas numéricas para el balanceo
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if col != self.target_column and col != 'id_registro']

        # Eliminar filas con valores faltantes en columnas numéricas
        df_temp = self.df[numeric_cols + [self.target_column]].dropna()

        X = df_temp[numeric_cols]
        y = df_temp[self.target_column]

        print(f"\nRegistros con datos completos: {len(X)} / {len(self.df)} ({len(X)/len(self.df)*100:.1f}%)")

        # Aplicar método de balanceo
        if method == 'smote':
            print("\nAplicando SMOTE (Synthetic Minority Over-sampling Technique)...")
            try:
                # Calcular k_neighbors basado en el tamaño de la clase minoritaria
                min_samples = min(Counter(y).values())
                k_neighbors = min(5, min_samples - 1) if min_samples > 1 else 1

                if min_samples > 1:
                    smote = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
                    X_balanced, y_balanced = smote.fit_resample(X, y)
                else:
                    print("  ⚠ No hay suficientes muestras para SMOTE, usando oversample...")
                    ros = RandomOverSampler(random_state=random_state)
                    X_balanced, y_balanced = ros.fit_resample(X, y)
            except Exception as e:
                print(f"  ⚠ Error en SMOTE: {e}")
                print("  Usando oversample alternativo...")
                ros = RandomOverSampler(random_state=random_state)
                X_balanced, y_balanced = ros.fit_resample(X, y)

        elif method == 'oversample':
            print("\nAplicando Random Oversampling...")
            ros = RandomOverSampler(random_state=random_state)
            X_balanced, y_balanced = ros.fit_resample(X, y)

        elif method == 'undersample':
            print("\nAplicando Random Undersampling...")
            rus = RandomUnderSampler(random_state=random_state)
            X_balanced, y_balanced = rus.fit_resample(X, y)

        elif method == 'combined':
            print("\nAplicando método combinado (Over + Under sampling)...")
            # Primero oversample
            ros = RandomOverSampler(random_state=random_state, sampling_strategy=0.5)
            X_temp, y_temp = ros.fit_resample(X, y)
            # Luego undersample
            rus = RandomUnderSampler(random_state=random_state, sampling_strategy=0.8)
            X_balanced, y_balanced = rus.fit_resample(X_temp, y_temp)
        else:
            raise ValueError(f"Método de balanceo no reconocido: {method}")

        # Crear DataFrame balanceado
        df_balanced = pd.DataFrame(X_balanced, columns=numeric_cols)
        df_balanced[self.target_column] = y_balanced

        # Mostrar nueva distribución
        new_distribution = df_balanced[self.target_column].value_counts()
        print(f"\nDistribución después del balanceo:")
        print(new_distribution)
        print(f"Nuevo ratio: {new_distribution.min() / new_distribution.max():.3f}")
        print(f"Total de registros: {len(df_balanced)}")

        self.df_balanced = df_balanced
        return df_balanced

    def normalize_features(self, method='standard', features=None):
        """
        Normaliza características numéricas

        Args:
            method: 'standard' (z-score) o 'minmax' (0-1)
            features: Lista de features a normalizar (None = todas las numéricas)

        Returns:
            DataFrame con features normalizadas
        """
        print("\n" + "=" * 80)
        print("NORMALIZACIÓN DE CARACTERÍSTICAS")
        print("=" * 80)

        # Seleccionar features a normalizar
        if features is None:
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
            # Excluir columnas que no deberían normalizarse
            exclude_cols = [self.target_column, 'id_registro', 'latitud', 'longitud']
            features = [col for col in numeric_cols if col not in exclude_cols]

        print(f"\nFeatures a normalizar ({len(features)}):")
        print(features)

        # Crear copia del DataFrame
        df_normalized = self.df.copy()

        # Aplicar normalización
        if method == 'standard':
            print("\nAplicando StandardScaler (z-score normalization)...")
            scaler = StandardScaler()
        elif method == 'minmax':
            print("\nAplicando MinMaxScaler (0-1 normalization)...")
            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Método de normalización no reconocido: {method}")

        # Normalizar solo si hay datos
        for feature in features:
            if feature in df_normalized.columns:
                # Manejar valores faltantes
                mask = df_normalized[feature].notna()
                if mask.sum() > 0:
                    # Normalizar valores no nulos
                    values = df_normalized.loc[mask, feature].values.reshape(-1, 1)
                    normalized_values = scaler.fit_transform(values)
                    df_normalized.loc[mask, feature] = normalized_values.flatten()

                    # Guardar scaler para uso posterior
                    self.scalers[feature] = scaler

                    print(f"  ✓ {feature}: media={normalized_values.mean():.3f}, std={normalized_values.std():.3f}")

        self.df_normalized = df_normalized
        return df_normalized

    def encode_categorical(self, categorical_cols=None):
        """
        Codifica variables categóricas

        Args:
            categorical_cols: Lista de columnas categóricas (None = auto-detectar)

        Returns:
            DataFrame con variables codificadas
        """
        print("\n" + "=" * 80)
        print("ENCODING DE VARIABLES CATEGÓRICAS")
        print("=" * 80)

        # Auto-detectar columnas categóricas si no se especifican
        if categorical_cols is None:
            categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
            # Excluir columnas que no deberían codificarse
            exclude_cols = ['ruta_imagen', 'timestamp']
            categorical_cols = [col for col in categorical_cols if col not in exclude_cols]

        print(f"\nVariables categóricas a codificar ({len(categorical_cols)}):")
        print(categorical_cols)

        # Crear copia del DataFrame
        df_encoded = self.df.copy()

        for col in categorical_cols:
            if col in df_encoded.columns:
                # Manejar valores faltantes
                mask = df_encoded[col].notna()

                if mask.sum() > 0:
                    # Label Encoding
                    le = LabelEncoder()
                    df_encoded.loc[mask, col + '_encoded'] = le.fit_transform(df_encoded.loc[mask, col])

                    # Guardar encoder
                    self.encoders[col] = le

                    print(f"\n  ✓ {col}:")
                    print(f"     Categorías únicas: {len(le.classes_)}")
                    print(f"     Mapeo: {dict(zip(le.classes_, le.transform(le.classes_)))}")

                    # One-Hot Encoding para variables con pocas categorías
                    if len(le.classes_) <= 10:
                        print(f"     Aplicando One-Hot Encoding...")
                        dummies = pd.get_dummies(df_encoded[col], prefix=col, dummy_na=False)
                        df_encoded = pd.concat([df_encoded, dummies], axis=1)

        self.df_encoded = df_encoded
        return df_encoded

    def create_train_val_test_split(self, test_size=0.15, val_size=0.15, random_state=42):
        """
        Divide el dataset en conjuntos de entrenamiento, validación y prueba

        Args:
            test_size: Proporción para conjunto de prueba
            val_size: Proporción para conjunto de validación
            random_state: Semilla aleatoria

        Returns:
            Tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        print("\n" + "=" * 80)
        print("DIVISIÓN DE DATOS: TRAIN/VALIDATION/TEST")
        print("=" * 80)

        # Preparar datos
        # Seleccionar solo columnas numéricas para el modelo
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()

        # Excluir columnas no relevantes
        # IMPORTANTE: Excluir tipo_incidencia porque solo existe cuando tiene_incidencia=True
        # (es redundante y causa que solo queden registros de una clase)
        exclude_cols = [self.target_column, 'id_registro', 'tipo_incidencia_encoded']
        feature_cols = [col for col in numeric_cols if col not in exclude_cols]

        # Filtrar columnas que están completamente vacías o tienen >80% de valores nulos
        print(f"\nAnalizando {len(feature_cols)} features candidatas...")
        valid_features = []
        excluded_features = []

        for col in feature_cols:
            null_pct = self.df[col].isnull().sum() / len(self.df) * 100
            if null_pct < 80:  # Mantener si tiene menos de 80% de nulos
                valid_features.append(col)
            else:
                excluded_features.append((col, null_pct))

        if excluded_features:
            print(f"\n⚠ Features excluidas por alta tasa de valores nulos:")
            for col, pct in excluded_features:
                print(f"  • {col}: {pct:.1f}% nulos")

        feature_cols = valid_features

        if len(feature_cols) == 0:
            print("\n⚠ ERROR: No hay features numéricas válidas después de filtrar")
            print("Sugerencia: Verifica que el dataset tenga datos numéricos completos")
            raise ValueError("No hay features válidas para entrenar el modelo")

        print(f"\nFeatures válidas seleccionadas ({len(feature_cols)}):")
        for col in feature_cols:
            null_count = self.df[col].isnull().sum()
            print(f"  • {col}: {null_count} valores nulos")

        # Eliminar filas con valores faltantes solo en las columnas seleccionadas
        df_clean = self.df[feature_cols + [self.target_column]].dropna()

        print(f"\nRegistros después de eliminar filas con valores nulos: {len(df_clean)} / {len(self.df)} ({len(df_clean)/len(self.df)*100:.1f}%)")

        if len(df_clean) < 10:
            print("\n⚠ ADVERTENCIA: Muy pocos registros válidos para entrenar modelos de ML")
            print(f"  Se necesitan al menos 50-100 registros para resultados confiables")
            print(f"  Actualmente hay: {len(df_clean)} registros")

            if len(df_clean) == 0:
                print("\n⚠ ERROR: No quedan registros después de limpiar datos")
                print("\nPosibles soluciones:")
                print("  1. Generar más datos con el ETL")
                print("  2. Usar imputación de valores en lugar de eliminar filas")
                print("  3. Reducir el número de features requeridas")
                raise ValueError("Dataset insuficiente para entrenamiento")

        print(f"Features finales: {len(feature_cols)}")

        X = df_clean[feature_cols]
        y = df_clean[self.target_column]

        self.feature_names = feature_cols

        # Calcular tamaño de validación ajustado
        val_size_adjusted = val_size / (1 - test_size)

        # Primera división: separar test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if len(np.unique(y)) > 1 else None
        )

        # Segunda división: separar train y validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=y_temp if len(np.unique(y_temp)) > 1 else None
        )

        # Mostrar distribución
        print(f"\n📊 DISTRIBUCIÓN DE DATOS:")
        print(f"  Train:      {len(X_train):5d} registros ({len(X_train)/len(df_clean)*100:.1f}%)")
        print(f"  Validation: {len(X_val):5d} registros ({len(X_val)/len(df_clean)*100:.1f}%)")
        print(f"  Test:       {len(X_test):5d} registros ({len(X_test)/len(df_clean)*100:.1f}%)")

        # Mostrar distribución de clases
        if self.target_column in df_clean.columns:
            print(f"\n📈 DISTRIBUCIÓN DE CLASES:")
            print(f"  Train:      {Counter(y_train)}")
            print(f"  Validation: {Counter(y_val)}")
            print(f"  Test:       {Counter(y_test)}")

        # Guardar splits
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test

        return X_train, X_val, X_test, y_train, y_val, y_test

    def save_preprocessed_data(self, output_dir='data/processed/ml'):
        """
        Guarda los datos preprocesados y los objetos de preprocesamiento

        Args:
            output_dir: Directorio de salida
        """
        print("\n" + "=" * 80)
        print("GUARDANDO DATOS PREPROCESADOS")
        print("=" * 80)

        # Crear directorio si no existe
        os.makedirs(output_dir, exist_ok=True)

        # Guardar splits
        if hasattr(self, 'X_train'):
            self.X_train.to_csv(f'{output_dir}/X_train.csv', index=False)
            self.X_val.to_csv(f'{output_dir}/X_val.csv', index=False)
            self.X_test.to_csv(f'{output_dir}/X_test.csv', index=False)

            self.y_train.to_csv(f'{output_dir}/y_train.csv', index=False, header=['target'])
            self.y_val.to_csv(f'{output_dir}/y_val.csv', index=False, header=['target'])
            self.y_test.to_csv(f'{output_dir}/y_test.csv', index=False, header=['target'])

            print(f"  ✓ Datos de train/val/test guardados")

        # Guardar scalers
        if self.scalers:
            with open(f'{output_dir}/scalers.pkl', 'wb') as f:
                pickle.dump(self.scalers, f)
            print(f"  ✓ Scalers guardados ({len(self.scalers)} features)")

        # Guardar encoders
        if self.encoders:
            with open(f'{output_dir}/encoders.pkl', 'wb') as f:
                pickle.dump(self.encoders, f)
            print(f"  ✓ Encoders guardados ({len(self.encoders)} variables)")

        # Guardar metadatos
        metadata = {
            'fecha_procesamiento': datetime.now().isoformat(),
            'total_registros': len(self.df),
            'features': self.feature_names if hasattr(self, 'feature_names') else [],
            'target_column': self.target_column,
            'scalers': list(self.scalers.keys()),
            'encoders': list(self.encoders.keys())
        }

        if hasattr(self, 'X_train'):
            metadata['split'] = {
                'train': len(self.X_train),
                'val': len(self.X_val),
                'test': len(self.X_test)
            }

        with open(f'{output_dir}/preprocessing_metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"  ✓ Metadatos guardados")
        print(f"\n✓ Todos los archivos guardados en: {output_dir}")

    def get_preprocessing_summary(self):
        """
        Retorna un resumen del preprocesamiento realizado

        Returns:
            dict: Resumen del preprocesamiento
        """
        summary = {
            'dataset_original': {
                'registros': len(self.df),
                'columnas': len(self.df.columns)
            },
            'balanceo': hasattr(self, 'df_balanced'),
            'normalizacion': {
                'aplicada': bool(self.scalers),
                'features_normalizadas': list(self.scalers.keys())
            },
            'encoding': {
                'aplicado': bool(self.encoders),
                'variables_codificadas': list(self.encoders.keys())
            },
            'split': {
                'realizado': hasattr(self, 'X_train'),
                'train_size': len(self.X_train) if hasattr(self, 'X_train') else 0,
                'val_size': len(self.X_val) if hasattr(self, 'X_val') else 0,
                'test_size': len(self.X_test) if hasattr(self, 'X_test') else 0
            }
        }

        return summary


def prepare_data_for_ml(dataset_path, output_dir='data/processed/ml',
                        balance_method='smote', normalize_method='standard'):
    """
    Función principal para preparar datos para ML

    Args:
        dataset_path: Ruta al dataset
        output_dir: Directorio de salida
        balance_method: Método de balanceo
        normalize_method: Método de normalización

    Returns:
        DataPreparator: Objeto con los datos preparados
    """
    print("=" * 80)
    print("PREPARACIÓN DE DATOS PARA MACHINE LEARNING")
    print("=" * 80)
    print(f"\nDataset: {dataset_path}")
    print(f"Output: {output_dir}")

    # Cargar dataset
    print("\nCargando dataset...")
    df = pd.read_csv(dataset_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    print(f"✓ Dataset cargado: {len(df)} registros, {len(df.columns)} columnas")

    # Crear preparador
    preparator = DataPreparator(df)

    # Encoding de categóricas (primero)
    print("\n1. Encoding de variables categóricas...")
    df_encoded = preparator.encode_categorical()
    preparator.df = df_encoded  # Actualizar DataFrame

    # Normalización (segundo)
    print("\n2. Normalización de características...")
    df_normalized = preparator.normalize_features(method=normalize_method)
    preparator.df = df_normalized  # Actualizar DataFrame

    # Split de datos (tercero)
    print("\n3. División de datos...")
    X_train, X_val, X_test, y_train, y_val, y_test = preparator.create_train_val_test_split()

    # Balanceo (solo en train)
    print("\n4. Balanceo de clases (solo en train)...")
    # Crear un preparador temporal solo para train
    df_train = pd.concat([X_train, y_train], axis=1)
    temp_preparator = DataPreparator(df_train)
    df_train_balanced = temp_preparator.balance_classes(method=balance_method)

    # Actualizar X_train e y_train con datos balanceados
    preparator.X_train = df_train_balanced.drop(columns=['tiene_incidencia'])
    preparator.y_train = df_train_balanced['tiene_incidencia']

    # Guardar todo
    print("\n5. Guardando datos preprocesados...")
    preparator.save_preprocessed_data(output_dir)

    # Resumen
    print("\n" + "=" * 80)
    print("RESUMEN DE PREPARACIÓN")
    print("=" * 80)
    summary = preparator.get_preprocessing_summary()
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print("\n✓ Preparación de datos completada exitosamente")

    return preparator


if __name__ == '__main__':
    # Ejecutar preparación
    dataset_path = 'data/processed/dataset_final.csv'
    preparator = prepare_data_for_ml(
        dataset_path=dataset_path,
        balance_method='smote',
        normalize_method='standard'
    )
