"""
Random Forest para Predicción de Incidencias - TrafficVision

Este módulo implementa un modelo Random Forest para predecir incidencias de tráfico
basándose en datos numéricos (clima, hora, zona, etc.)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
import json
from datetime import datetime

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                            roc_auc_score, roc_curve, precision_recall_curve)
from sklearn.model_selection import cross_val_score, GridSearchCV
import shap


class TrafficRandomForest:
    """
    Clase para entrenar y evaluar Random Forest para predicción de incidencias
    """

    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        """
        Inicializa el modelo Random Forest

        Args:
            n_estimators: Número de árboles
            max_depth: Profundidad máxima de los árboles
            random_state: Semilla aleatoria
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
            verbose=1
        )
        self.feature_names = None
        self.feature_importances_ = None

    def train(self, X_train, y_train, feature_names=None):
        """
        Entrena el modelo Random Forest

        Args:
            X_train: Features de entrenamiento
            y_train: Etiquetas de entrenamiento
            feature_names: Nombres de las features

        Returns:
            Modelo entrenado
        """
        print("=" * 80)
        print("ENTRENANDO RANDOM FOREST")
        print("=" * 80)

        print(f"\nConfiguración:")
        print(f"  N_estimators: {self.model.n_estimators}")
        print(f"  Max_depth: {self.model.max_depth}")
        print(f"  Train samples: {len(X_train)}")
        print(f"  Features: {X_train.shape[1]}")

        # Guardar nombres de features
        if feature_names is not None:
            self.feature_names = feature_names
        elif isinstance(X_train, pd.DataFrame):
            self.feature_names = X_train.columns.tolist()
        else:
            self.feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]

        # Entrenar
        print("\nEntrenando modelo...")
        self.model.fit(X_train, y_train)

        # Obtener importancia de features
        self.feature_importances_ = self.model.feature_importances_

        print("\n✓ Entrenamiento completado")

        # Mostrar importancia de features
        self._print_feature_importance()

        return self.model

    def _print_feature_importance(self, top_n=10):
        """
        Imprime las features más importantes
        """
        if self.feature_importances_ is None:
            return

        # Crear DataFrame con importancias
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.feature_importances_
        }).sort_values('importance', ascending=False)

        print(f"\n📊 TOP {top_n} FEATURES MÁS IMPORTANTES:")
        for idx, row in importance_df.head(top_n).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")

    def evaluate(self, X_test, y_test):
        """
        Evalúa el modelo en el conjunto de prueba

        Args:
            X_test: Features de prueba
            y_test: Etiquetas de prueba

        Returns:
            dict: Métricas de evaluación
        """
        print("\n" + "=" * 80)
        print("EVALUACIÓN DEL MODELO")
        print("=" * 80)

        # Predicciones
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]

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
        self._plot_evaluation(y_test, y_pred, y_pred_proba, cm, report)

        metrics = {
            'accuracy': accuracy,
            'auc_roc': auc_roc,
            'confusion_matrix': cm.tolist(),
            'classification_report': report
        }

        return metrics

    def _plot_evaluation(self, y_test, y_pred, y_pred_proba, cm, report):
        """
        Visualiza resultados de evaluación
        """
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # 1. Matriz de confusión
        ax1 = fig.add_subplot(gs[0, 0])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                   xticklabels=['Sin Incidencia', 'Con Incidencia'],
                   yticklabels=['Sin Incidencia', 'Con Incidencia'])
        ax1.set_xlabel('Predicción')
        ax1.set_ylabel('Real')
        ax1.set_title('Matriz de Confusión')

        # 2. Métricas por clase
        ax2 = fig.add_subplot(gs[0, 1])
        if '0' in report and '1' in report:
            metrics_df = pd.DataFrame({
                'Sin Incidencia': [report['0']['precision'], report['0']['recall'], report['0']['f1-score']],
                'Con Incidencia': [report['1']['precision'], report['1']['recall'], report['1']['f1-score']]
            }, index=['Precision', 'Recall', 'F1-Score'])

            metrics_df.plot(kind='bar', ax=ax2, alpha=0.7)
            ax2.set_ylabel('Score')
            ax2.set_title('Métricas por Clase')
            ax2.set_xticklabels(ax2.get_xticklabels(), rotation=0)
            ax2.legend(loc='lower right')
            ax2.set_ylim([0, 1])
            ax2.grid(axis='y', alpha=0.3)

        # 3. Curva ROC
        ax3 = fig.add_subplot(gs[0, 2])
        try:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc = roc_auc_score(y_test, y_pred_proba)
            ax3.plot(fpr, tpr, label=f'AUC = {auc:.3f}', linewidth=2)
            ax3.plot([0, 1], [0, 1], 'k--', label='Random', alpha=0.3)
            ax3.set_xlabel('False Positive Rate')
            ax3.set_ylabel('True Positive Rate')
            ax3.set_title('Curva ROC')
            ax3.legend()
            ax3.grid(alpha=0.3)
        except:
            ax3.text(0.5, 0.5, 'No disponible', ha='center', va='center')

        # 4. Precision-Recall Curve
        ax4 = fig.add_subplot(gs[1, 0])
        try:
            precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
            ax4.plot(recall, precision, linewidth=2)
            ax4.set_xlabel('Recall')
            ax4.set_ylabel('Precision')
            ax4.set_title('Curva Precision-Recall')
            ax4.grid(alpha=0.3)
        except:
            ax4.text(0.5, 0.5, 'No disponible', ha='center', va='center')

        # 5. Feature Importance (Top 15)
        ax5 = fig.add_subplot(gs[1, 1:])
        if self.feature_importances_ is not None:
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.feature_importances_
            }).sort_values('importance', ascending=False).head(15)

            ax5.barh(range(len(importance_df)), importance_df['importance'], alpha=0.7, color='steelblue')
            ax5.set_yticks(range(len(importance_df)))
            ax5.set_yticklabels(importance_df['feature'])
            ax5.set_xlabel('Importancia')
            ax5.set_title('Top 15 Features Más Importantes')
            ax5.invert_yaxis()
            ax5.grid(axis='x', alpha=0.3)

        # 6. Distribución de probabilidades predichas
        ax6 = fig.add_subplot(gs[2, :])
        ax6.hist(y_pred_proba[y_test == 0], bins=50, alpha=0.7, label='Sin Incidencia (Real)', color='blue')
        ax6.hist(y_pred_proba[y_test == 1], bins=50, alpha=0.7, label='Con Incidencia (Real)', color='red')
        ax6.set_xlabel('Probabilidad Predicha')
        ax6.set_ylabel('Frecuencia')
        ax6.set_title('Distribución de Probabilidades Predichas')
        ax6.legend()
        ax6.axvline(x=0.5, color='black', linestyle='--', label='Umbral')
        ax6.grid(alpha=0.3)

        plt.savefig('models/rf_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()

    def cross_validate(self, X, y, cv=5):
        """
        Realiza validación cruzada

        Args:
            X: Features
            y: Etiquetas
            cv: Número de folds

        Returns:
            dict: Resultados de validación cruzada
        """
        print("\n" + "=" * 80)
        print("VALIDACIÓN CRUZADA")
        print("=" * 80)

        print(f"\nRealizando {cv}-fold cross-validation...")

        scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy', n_jobs=-1)

        print(f"\nScores por fold: {scores}")
        print(f"Accuracy promedio: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

        return {
            'scores': scores.tolist(),
            'mean': scores.mean(),
            'std': scores.std()
        }

    def hyperparameter_tuning(self, X_train, y_train, param_grid=None):
        """
        Optimización de hiperparámetros con GridSearchCV

        Args:
            X_train: Features de entrenamiento
            y_train: Etiquetas de entrenamiento
            param_grid: Diccionario con parámetros a probar

        Returns:
            Mejores parámetros encontrados
        """
        print("\n" + "=" * 80)
        print("OPTIMIZACIÓN DE HIPERPARÁMETROS")
        print("=" * 80)

        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, 30, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }

        print("\nParámetros a explorar:")
        for key, values in param_grid.items():
            print(f"  {key}: {values}")

        print("\nEjecutando GridSearchCV (puede tomar tiempo)...")

        grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=param_grid,
            cv=3,
            scoring='accuracy',
            n_jobs=-1,
            verbose=2
        )

        grid_search.fit(X_train, y_train)

        print(f"\n✓ Mejores parámetros: {grid_search.best_params_}")
        print(f"✓ Mejor score: {grid_search.best_score_:.4f}")

        # Actualizar modelo con mejores parámetros
        self.model = grid_search.best_estimator_

        return grid_search.best_params_

    def plot_feature_importance(self, top_n=20):
        """
        Visualiza la importancia de features

        Args:
            top_n: Número de features principales a mostrar
        """
        if self.feature_importances_ is None:
            print("⚠ No hay importancias de features calculadas")
            return

        # Crear DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)

        # Visualización
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(importance_df)), importance_df['importance'], alpha=0.7, color='steelblue')
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('Importancia')
        plt.ylabel('Feature')
        plt.title(f'Top {top_n} Features Más Importantes')
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('models/rf_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()

    def save_model(self, model_path='models/rf_traffic_model.pkl'):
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
        with open(model_path, 'wb') as f:
            pickle.dump(self.model, f)

        print(f"✓ Modelo guardado en: {model_path}")

        # Guardar metadatos
        metadata = {
            'fecha_entrenamiento': datetime.now().isoformat(),
            'n_estimators': self.model.n_estimators,
            'max_depth': self.model.max_depth,
            'features': self.feature_names,
            'feature_importances': self.feature_importances_.tolist() if self.feature_importances_ is not None else None
        }

        metadata_path = model_path.replace('.pkl', '_metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"✓ Metadatos guardados en: {metadata_path}")

    def load_model(self, model_path='models/rf_traffic_model.pkl'):
        """
        Carga un modelo previamente entrenado

        Args:
            model_path: Ruta del modelo a cargar
        """
        if not os.path.exists(model_path):
            print(f"⚠ Modelo no encontrado: {model_path}")
            return

        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)

        print(f"✓ Modelo cargado desde: {model_path}")

        # Cargar metadatos si existen
        metadata_path = model_path.replace('.pkl', '_metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

            self.feature_names = metadata.get('features', [])
            self.feature_importances_ = np.array(metadata.get('feature_importances', []))

            print(f"✓ Metadatos cargados")
            print(f"  Fecha entrenamiento: {metadata.get('fecha_entrenamiento', 'N/A')}")
            print(f"  N_estimators: {metadata.get('n_estimators', 'N/A')}")


if __name__ == '__main__':
    print("Random Forest para Predicción de Incidencias - TrafficVision")
    print("Este módulo debe ser importado y utilizado desde un script principal")
