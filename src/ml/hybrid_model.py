"""
Modelo Híbrido (CNN + Datos Numéricos) - TrafficVision

Este módulo implementa un modelo híbrido que combina:
1. CNN para extracción de características de imágenes
2. Datos numéricos (clima, hora, zona, etc.)
3. Red neuronal para fusión y predicción final
"""

import numpy as np
import pandas as pd
import os
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, Model
from tensorflow.keras.applications import ResNet50, MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


class HybridTrafficModel:
    """
    Modelo híbrido que combina imágenes y datos numéricos para predicción de incidencias
    """

    def __init__(self, img_height=224, img_width=224, num_numeric_features=10):
        """
        Inicializa el modelo híbrido

        Args:
            img_height: Altura de las imágenes
            img_width: Ancho de las imágenes
            num_numeric_features: Número de features numéricas
        """
        self.img_height = img_height
        self.img_width = img_width
        self.num_numeric_features = num_numeric_features
        self.model = None
        self.scaler = StandardScaler()
        self.history = None

    def prepare_data(self, df, image_col='ruta_imagen', label_col='tiene_incidencia',
                    numeric_cols=None):
        """
        Prepara datos para el modelo híbrido

        Args:
            df: DataFrame con datos
            image_col: Columna con rutas de imágenes
            label_col: Columna con etiquetas
            numeric_cols: Lista de columnas numéricas a usar

        Returns:
            Tuple: (X_images, X_numeric, y)
        """
        print("=" * 80)
        print("PREPARACIÓN DE DATOS PARA MODELO HÍBRIDO")
        print("=" * 80)

        # Auto-detectar columnas numéricas si no se especifican
        if numeric_cols is None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            # Excluir columnas no relevantes
            exclude_cols = [label_col, 'id_registro', 'imagen_existe']
            numeric_cols = [col for col in numeric_cols if col not in exclude_cols]

        print(f"\nFeatures numéricas seleccionadas ({len(numeric_cols)}):")
        print(numeric_cols)

        self.numeric_feature_names = numeric_cols

        # Filtrar registros válidos
        df_valid = df.dropna(subset=numeric_cols + [image_col, label_col])
        df_valid = df_valid[df_valid[image_col].apply(lambda x: os.path.exists(str(x)))]

        print(f"\nRegistros válidos: {len(df_valid)} / {len(df)} ({len(df_valid)/len(df)*100:.1f}%)")

        # Cargar imágenes
        print("\nCargando imágenes...")
        images = []
        numeric_data = []
        labels = []
        skipped = 0

        for idx, row in df_valid.iterrows():
            try:
                # Cargar y procesar imagen
                img = cv2.imread(row[image_col])
                if img is None:
                    skipped += 1
                    continue

                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (self.img_width, self.img_height))
                img = img.astype('float32') / 255.0

                images.append(img)

                # Extraer datos numéricos
                numeric_values = row[numeric_cols].values
                numeric_data.append(numeric_values)

                # Etiqueta
                labels.append(row[label_col])

                if (len(images)) % 100 == 0:
                    print(f"  Procesadas: {len(images)} imágenes...")

            except Exception as e:
                print(f"  Error procesando registro {idx}: {e}")
                skipped += 1
                continue

        print(f"\n✓ Imágenes cargadas: {len(images)}")
        print(f"⚠ Registros omitidos: {skipped}")

        # Convertir a arrays numpy
        X_images = np.array(images)
        X_numeric = np.array(numeric_data)
        y = np.array(labels).astype('int32')

        # Normalizar datos numéricos
        print("\nNormalizando datos numéricos...")
        X_numeric = self.scaler.fit_transform(X_numeric)

        print(f"\nShape X_images: {X_images.shape}")
        print(f"Shape X_numeric: {X_numeric.shape}")
        print(f"Shape y: {y.shape}")
        print(f"Distribución de clases: {np.bincount(y)}")

        # Actualizar número de features
        self.num_numeric_features = X_numeric.shape[1]

        return X_images, X_numeric, y

    def create_model(self, base_cnn='MobileNetV2', num_classes=2):
        """
        Crea el modelo híbrido

        Args:
            base_cnn: Modelo base para CNN ('ResNet50', 'MobileNetV2')
            num_classes: Número de clases

        Returns:
            Modelo Keras compilado
        """
        print("\n" + "=" * 80)
        print(f"CREANDO MODELO HÍBRIDO (CNN + Datos Numéricos)")
        print("=" * 80)

        # ==========================================
        # Branch 1: CNN para imágenes
        # ==========================================
        print(f"\n1. Creando branch de imágenes con {base_cnn}...")

        # Input de imágenes
        image_input = keras.Input(shape=(self.img_height, self.img_width, 3), name='image_input')

        # CNN base (pre-entrenada)
        if base_cnn == 'ResNet50':
            base_model = ResNet50(weights='imagenet', include_top=False,
                                 input_tensor=image_input)
        elif base_cnn == 'MobileNetV2':
            base_model = MobileNetV2(weights='imagenet', include_top=False,
                                    input_tensor=image_input)
        else:
            raise ValueError(f"Modelo base no reconocido: {base_cnn}")

        # Congelar capas base
        base_model.trainable = False

        # Capas adicionales para imágenes
        x_img = layers.GlobalAveragePooling2D()(base_model.output)
        x_img = layers.Dense(256, activation='relu')(x_img)
        x_img = layers.BatchNormalization()(x_img)
        x_img = layers.Dropout(0.5)(x_img)
        x_img = layers.Dense(128, activation='relu')(x_img)
        x_img = layers.BatchNormalization()(x_img)
        x_img = layers.Dropout(0.3)(x_img)

        # ==========================================
        # Branch 2: Red para datos numéricos
        # ==========================================
        print(f"2. Creando branch de datos numéricos ({self.num_numeric_features} features)...")

        numeric_input = keras.Input(shape=(self.num_numeric_features,), name='numeric_input')

        x_num = layers.Dense(64, activation='relu')(numeric_input)
        x_num = layers.BatchNormalization()(x_num)
        x_num = layers.Dropout(0.3)(x_num)
        x_num = layers.Dense(32, activation='relu')(x_num)
        x_num = layers.BatchNormalization()(x_num)
        x_num = layers.Dropout(0.2)(x_num)

        # ==========================================
        # Fusión de ambas branches
        # ==========================================
        print("3. Fusionando ambas branches...")

        # Concatenar características de imágenes y datos numéricos
        combined = layers.concatenate([x_img, x_num])

        # Capas finales de clasificación
        x = layers.Dense(128, activation='relu')(combined)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(64, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)

        # Capa de salida
        if num_classes == 2:
            output = layers.Dense(1, activation='sigmoid', name='output')(x)
            loss = 'binary_crossentropy'
        else:
            output = layers.Dense(num_classes, activation='softmax', name='output')(x)
            loss = 'sparse_categorical_crossentropy'

        # Crear modelo
        model = Model(inputs=[image_input, numeric_input], outputs=output)

        # Compilar
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss=loss,
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )

        print("\n✓ Modelo híbrido creado")
        model.summary()

        self.model = model
        return model

    def train(self, X_images_train, X_numeric_train, y_train,
              X_images_val, X_numeric_val, y_val,
              epochs=50, batch_size=32):
        """
        Entrena el modelo híbrido

        Args:
            X_images_train, X_numeric_train, y_train: Datos de entrenamiento
            X_images_val, X_numeric_val, y_val: Datos de validación
            epochs: Número de épocas
            batch_size: Tamaño del batch

        Returns:
            History object
        """
        print("\n" + "=" * 80)
        print("ENTRENANDO MODELO HÍBRIDO")
        print("=" * 80)

        print(f"\nConfiguración:")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Train samples: {len(X_images_train)}")
        print(f"  Validation samples: {len(X_images_val)}")

        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                'models/hybrid_best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]

        # Crear directorio si no existe
        os.makedirs('models', exist_ok=True)

        # Entrenar
        history = self.model.fit(
            {'image_input': X_images_train, 'numeric_input': X_numeric_train},
            y_train,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=(
                {'image_input': X_images_val, 'numeric_input': X_numeric_val},
                y_val
            ),
            callbacks=callbacks,
            verbose=1
        )

        self.history = history
        print("\n✓ Entrenamiento completado")

        return history

    def evaluate(self, X_images_test, X_numeric_test, y_test):
        """
        Evalúa el modelo en el conjunto de prueba

        Args:
            X_images_test, X_numeric_test, y_test: Datos de prueba

        Returns:
            dict: Métricas de evaluación
        """
        print("\n" + "=" * 80)
        print("EVALUACIÓN DEL MODELO HÍBRIDO")
        print("=" * 80)

        # Predicciones
        y_pred_proba = self.model.predict({
            'image_input': X_images_test,
            'numeric_input': X_numeric_test
        })

        y_pred = (y_pred_proba > 0.5).astype(int).flatten()

        # Métricas
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        # AUC-ROC
        try:
            auc_roc = roc_auc_score(y_test, y_pred_proba)
        except:
            auc_roc = None

        print(f"\nAccuracy: {accuracy:.4f}")
        if auc_roc:
            print(f"AUC-ROC: {auc_roc:.4f}")

        print(f"\nConfusion Matrix:")
        print(cm)

        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Visualización
        self._plot_evaluation(cm, report)

        metrics = {
            'accuracy': accuracy,
            'auc_roc': auc_roc,
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }

        return metrics

    def _plot_evaluation(self, cm, report):
        """
        Visualiza resultados de evaluación
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Matriz de confusión
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                   xticklabels=['Sin Incidencia', 'Con Incidencia'],
                   yticklabels=['Sin Incidencia', 'Con Incidencia'])
        axes[0].set_xlabel('Predicción')
        axes[0].set_ylabel('Real')
        axes[0].set_title('Matriz de Confusión')

        # Métricas por clase
        if '0' in report and '1' in report:
            metrics_df = pd.DataFrame({
                'Sin Incidencia': [report['0']['precision'], report['0']['recall'], report['0']['f1-score']],
                'Con Incidencia': [report['1']['precision'], report['1']['recall'], report['1']['f1-score']]
            }, index=['Precision', 'Recall', 'F1-Score'])

            metrics_df.plot(kind='bar', ax=axes[1], alpha=0.7)
            axes[1].set_ylabel('Score')
            axes[1].set_title('Métricas por Clase')
            axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=0)
            axes[1].legend(loc='lower right')
            axes[1].set_ylim([0, 1])
            axes[1].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('models/hybrid_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_training_history(self):
        """
        Visualiza el historial de entrenamiento
        """
        if self.history is None:
            print("⚠ No hay historial de entrenamiento disponible")
            return

        fig, axes = plt.subplots(2, 2, figsize=(16, 10))

        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Train')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validation')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Accuracy durante Entrenamiento')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Train')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validation')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Loss durante Entrenamiento')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        # Precision
        if 'precision' in self.history.history:
            axes[1, 0].plot(self.history.history['precision'], label='Train')
            axes[1, 0].plot(self.history.history['val_precision'], label='Validation')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].set_title('Precision durante Entrenamiento')
            axes[1, 0].legend()
            axes[1, 0].grid(alpha=0.3)

        # Recall
        if 'recall' in self.history.history:
            axes[1, 1].plot(self.history.history['recall'], label='Train')
            axes[1, 1].plot(self.history.history['val_recall'], label='Validation')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].set_title('Recall durante Entrenamiento')
            axes[1, 1].legend()
            axes[1, 1].grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig('models/hybrid_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_model(self, model_path='models/hybrid_traffic_model.h5'):
        """
        Guarda el modelo entrenado

        Args:
            model_path: Ruta donde guardar el modelo
        """
        if self.model is None:
            print("⚠ No hay modelo para guardar")
            return

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        # Guardar modelo
        self.model.save(model_path)
        print(f"✓ Modelo guardado en: {model_path}")

        # Guardar metadatos
        metadata = {
            'fecha_entrenamiento': datetime.now().isoformat(),
            'img_height': self.img_height,
            'img_width': self.img_width,
            'num_numeric_features': self.num_numeric_features,
            'numeric_features': self.numeric_feature_names if hasattr(self, 'numeric_feature_names') else [],
            'arquitectura': 'Hybrid (CNN + Numeric)'
        }

        if self.history:
            metadata['epochs_entrenados'] = len(self.history.history['loss'])
            metadata['mejor_val_accuracy'] = float(max(self.history.history['val_accuracy']))

        metadata_path = model_path.replace('.h5', '_metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"✓ Metadatos guardados en: {metadata_path}")

    def load_model(self, model_path='models/hybrid_traffic_model.h5'):
        """
        Carga un modelo previamente entrenado

        Args:
            model_path: Ruta del modelo a cargar
        """
        if not os.path.exists(model_path):
            print(f"⚠ Modelo no encontrado: {model_path}")
            return

        self.model = keras.models.load_model(model_path)
        print(f"✓ Modelo cargado desde: {model_path}")

        # Cargar metadatos si existen
        metadata_path = model_path.replace('.h5', '_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

            self.img_height = metadata.get('img_height', self.img_height)
            self.img_width = metadata.get('img_width', self.img_width)
            self.num_numeric_features = metadata.get('num_numeric_features', self.num_numeric_features)
            self.numeric_feature_names = metadata.get('numeric_features', [])

            print(f"✓ Metadatos cargados")
            print(f"  Fecha entrenamiento: {metadata.get('fecha_entrenamiento', 'N/A')}")
            print(f"  Mejor val_accuracy: {metadata.get('mejor_val_accuracy', 'N/A')}")


if __name__ == '__main__':
    print("Modelo Híbrido para Predicción de Incidencias - TrafficVision")
    print("Este módulo debe ser importado y utilizado desde un script principal")
