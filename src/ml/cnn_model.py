"""
CNN para Clasificación de Imágenes de Tráfico - TrafficVision

Este módulo implementa una Red Neuronal Convolucional (CNN) para clasificar
imágenes de tráfico en categorías (ej: fluido vs congestionado, con/sin incidencia)
"""

import numpy as np
import pandas as pd
import os
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications import ResNet50, VGG16, MobileNetV2

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split

import json
from datetime import datetime


class TrafficImageCNN:
    """
    Clase para entrenar y evaluar CNN para clasificación de imágenes de tráfico
    """

    def __init__(self, img_height=224, img_width=224, channels=3):
        """
        Inicializa el modelo CNN

        Args:
            img_height: Altura de las imágenes
            img_width: Ancho de las imágenes
            channels: Número de canales (3 para RGB)
        """
        self.img_height = img_height
        self.img_width = img_width
        self.channels = channels
        self.model = None
        self.history = None

    def load_and_preprocess_images(self, df, image_col='ruta_imagen', label_col='tiene_incidencia'):
        """
        Carga y preprocesa imágenes desde el dataset

        Args:
            df: DataFrame con rutas de imágenes y etiquetas
            image_col: Columna con rutas de imágenes
            label_col: Columna con etiquetas

        Returns:
            Tuple: (X, y) - Arrays de imágenes y etiquetas
        """
        print("=" * 80)
        print("CARGA Y PREPROCESAMIENTO DE IMÁGENES")
        print("=" * 80)

        images = []
        labels = []
        skipped = 0

        print(f"\nProcesando {len(df)} registros...")

        for idx, row in df.iterrows():
            try:
                # Verificar que la imagen exista
                if not os.path.exists(row[image_col]):
                    skipped += 1
                    continue

                # Cargar imagen
                img = cv2.imread(row[image_col])
                if img is None:
                    skipped += 1
                    continue

                # Convertir BGR a RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Redimensionar
                img = cv2.resize(img, (self.img_width, self.img_height))

                # Normalizar (0-1)
                img = img.astype('float32') / 255.0

                images.append(img)
                labels.append(row[label_col])

                if (idx + 1) % 100 == 0:
                    print(f"  Procesadas: {idx + 1}/{len(df)} imágenes...")

            except Exception as e:
                print(f"  Error procesando imagen {row[image_col]}: {e}")
                skipped += 1
                continue

        print(f"\n✓ Imágenes cargadas: {len(images)}")
        print(f"⚠ Imágenes omitidas: {skipped}")

        # Convertir a arrays numpy
        X = np.array(images)
        y = np.array(labels).astype('int32')

        print(f"\nShape de X: {X.shape}")
        print(f"Shape de y: {y.shape}")
        print(f"Distribución de clases: {np.bincount(y)}")

        return X, y

    def create_simple_cnn(self, num_classes=2):
        """
        Crea una CNN simple desde cero

        Args:
            num_classes: Número de clases a predecir

        Returns:
            Modelo Keras compilado
        """
        print("\n" + "=" * 80)
        print("CREANDO CNN SIMPLE")
        print("=" * 80)

        model = models.Sequential([
            # Bloque convolucional 1
            layers.Conv2D(32, (3, 3), activation='relu',
                         input_shape=(self.img_height, self.img_width, self.channels)),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Bloque convolucional 2
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Bloque convolucional 3
            layers.Conv2D(128, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Bloque convolucional 4
            layers.Conv2D(256, (3, 3), activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),

            # Aplanar y capas densas
            layers.Flatten(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),

            # Capa de salida
            layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
        ])

        # Compilar modelo
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )

        print("\n✓ Modelo CNN simple creado")
        model.summary()

        self.model = model
        return model

    def create_transfer_learning_model(self, base_model='ResNet50', num_classes=2, trainable_layers=0):
        """
        Crea un modelo usando Transfer Learning

        Args:
            base_model: 'ResNet50', 'VGG16', o 'MobileNetV2'
            num_classes: Número de clases
            trainable_layers: Número de capas del modelo base a entrenar

        Returns:
            Modelo Keras compilado
        """
        print("\n" + "=" * 80)
        print(f"CREANDO MODELO CON TRANSFER LEARNING: {base_model}")
        print("=" * 80)

        # Seleccionar modelo base
        if base_model == 'ResNet50':
            base = ResNet50(weights='imagenet', include_top=False,
                           input_shape=(self.img_height, self.img_width, self.channels))
        elif base_model == 'VGG16':
            base = VGG16(weights='imagenet', include_top=False,
                        input_shape=(self.img_height, self.img_width, self.channels))
        elif base_model == 'MobileNetV2':
            base = MobileNetV2(weights='imagenet', include_top=False,
                              input_shape=(self.img_height, self.img_width, self.channels))
        else:
            raise ValueError(f"Modelo base no reconocido: {base_model}")

        # Congelar capas del modelo base
        base.trainable = False
        if trainable_layers > 0:
            # Descongelar las últimas N capas
            for layer in base.layers[-trainable_layers:]:
                layer.trainable = True

        # Construir modelo completo
        model = models.Sequential([
            base,
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax' if num_classes > 2 else 'sigmoid')
        ])

        # Compilar
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy' if num_classes > 2 else 'binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )

        print(f"\n✓ Modelo con Transfer Learning ({base_model}) creado")
        print(f"  Capas entrenables: {trainable_layers}")
        model.summary()

        self.model = model
        return model

    def train(self, X_train, y_train, X_val, y_val,
              epochs=50, batch_size=32, use_augmentation=True):
        """
        Entrena el modelo CNN

        Args:
            X_train, y_train: Datos de entrenamiento
            X_val, y_val: Datos de validación
            epochs: Número de épocas
            batch_size: Tamaño del batch
            use_augmentation: Si usar data augmentation

        Returns:
            History object
        """
        print("\n" + "=" * 80)
        print("ENTRENANDO MODELO CNN")
        print("=" * 80)

        print(f"\nConfiguración:")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Data augmentation: {use_augmentation}")
        print(f"  Train samples: {len(X_train)}")
        print(f"  Validation samples: {len(X_val)}")

        # Data augmentation
        if use_augmentation:
            datagen = ImageDataGenerator(
                rotation_range=15,
                width_shift_range=0.1,
                height_shift_range=0.1,
                horizontal_flip=True,
                zoom_range=0.1,
                brightness_range=[0.8, 1.2]
            )
            datagen.fit(X_train)
        else:
            datagen = ImageDataGenerator()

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
                'models/cnn_best_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]

        # Crear directorio de modelos si no existe
        os.makedirs('models', exist_ok=True)

        # Entrenar
        history = self.model.fit(
            datagen.flow(X_train, y_train, batch_size=batch_size),
            epochs=epochs,
            validation_data=(X_val, y_val),
            callbacks=callbacks,
            verbose=1
        )

        self.history = history
        print("\n✓ Entrenamiento completado")

        return history

    def evaluate(self, X_test, y_test):
        """
        Evalúa el modelo en el conjunto de prueba

        Args:
            X_test, y_test: Datos de prueba

        Returns:
            dict: Métricas de evaluación
        """
        print("\n" + "=" * 80)
        print("EVALUACIÓN DEL MODELO")
        print("=" * 80)

        # Predicciones
        y_pred_proba = self.model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()

        # Métricas
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"\nConfusion Matrix:")
        print(cm)
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # Visualización
        self._plot_evaluation(cm, report)

        metrics = {
            'accuracy': accuracy,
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
        plt.savefig('models/cnn_evaluation.png', dpi=300, bbox_inches='tight')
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
        plt.savefig('models/cnn_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_model(self, model_path='models/cnn_traffic_model.h5'):
        """
        Guarda el modelo entrenado

        Args:
            model_path: Ruta donde guardar el modelo
        """
        if self.model is None:
            print("⚠ No hay modelo para guardar")
            return

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        self.model.save(model_path)
        print(f"✓ Modelo guardado en: {model_path}")

        # Guardar metadatos
        metadata = {
            'fecha_entrenamiento': datetime.now().isoformat(),
            'img_height': self.img_height,
            'img_width': self.img_width,
            'channels': self.channels,
            'arquitectura': 'CNN'
        }

        if self.history:
            metadata['epochs_entrenados'] = len(self.history.history['loss'])
            metadata['mejor_val_accuracy'] = float(max(self.history.history['val_accuracy']))

        metadata_path = model_path.replace('.h5', '_metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"✓ Metadatos guardados en: {metadata_path}")

    def load_model(self, model_path='models/cnn_traffic_model.h5'):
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
            print(f"✓ Metadatos cargados")
            print(f"  Fecha entrenamiento: {metadata.get('fecha_entrenamiento', 'N/A')}")
            print(f"  Mejor val_accuracy: {metadata.get('mejor_val_accuracy', 'N/A')}")


if __name__ == '__main__':
    print("CNN para Clasificación de Imágenes de Tráfico - TrafficVision")
    print("Este módulo debe ser importado y utilizado desde un script principal")
