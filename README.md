# TrafficVision - Análisis Inteligente del Tráfico Urbano

## Universidad Europea de Madrid - Computación I (2025/26)

### Fase A2: ETL, Construcción del Dataset, Modelado Predictivo y Aplicación Web

---

## Descripción del Proyecto

TrafficVision es un sistema de análisis inteligente del tráfico urbano que integra imágenes reales de cámaras de tráfico, datos temporales, información meteorológica y técnicas de Machine Learning para analizar y predecir el nivel de congestión del tráfico.

El proyecto comenzó como un pipeline ETL que descargaba datos abiertos de tráfico, incidencias y meteorología. Sin embargo, durante el desarrollo se detectó que el dataset inicial no era suficiente para entrenar correctamente modelos predictivos, ya que contenía muchas cámaras, pero muy pocas imágenes por cámara.

Por ello, se adaptó el proyecto para trabajar con un dataset local más completo, formado por imágenes reales de cámaras de tráfico durante varios días. Posteriormente, se aplicó YOLO para detectar vehículos en las imágenes y generar una etiqueta de congestión más coherente con el contenido visual.

El modelo final seleccionado para la predicción del tráfico es Random Forest.

---

## Características

- Extracción y procesamiento de imágenes reales de cámaras de tráfico.
- Lectura automática de datasets locales de cámaras.
- Conservación de timestamps reales extraídos del nombre de las imágenes.
- Aplicación de YOLO para detección de vehículos.
- Cálculo de un score ponderado de congestión.
- Creación de niveles de tráfico: fluido, denso y congestionado.
- Generación de dataset estructurado para entrenamiento.
- Comparación de varios modelos de Machine Learning.
- Selección final de Random Forest como modelo principal.
- Preparación de dataset con coordenadas para visualización en mapa.
- Aplicación web desarrollada con Streamlit.
- Organización del proyecto separando scripts finales y archivos antiguos en `archive/`.

---

## Fuentes de Datos

1. **Dataset local de cámaras**  
   Imágenes reales organizadas por cámara en `data/raw/camaras/`.

2. **DGT NAP**  
   Incidencias de tráfico utilizadas originalmente en el ETL.

3. **Ayuntamiento de Madrid / cámaras de tráfico**  
   Fuente original de cámaras e imágenes.

4. **AEMET OpenData**  
   Datos meteorológicos integrados en el pipeline.

5. **YOLOv8**  
   Modelo de detección de objetos utilizado para contar vehículos en las imágenes.

---

## Estructura del Proyecto

```text
proyecto-computacion-I-main/
│
├── data/
│   ├── raw/
│   │   ├── camaras/
│   │   │   ├── 634/
│   │   │   ├── 668/
│   │   │   ├── 696/
│   │   │   ├── 731/
│   │   │   ├── 773/
│   │   │   ├── 791/
│   │   │   ├── 866/
│   │   │   ├── 971/
│   │   │   ├── 1004/
│   │   │   └── 175471/
│   │   └── resumen_camaras.csv
│   │
│   ├── processed/
│   │   ├── dataset_final_limpio.csv
│   │   ├── dataset_final_yolo_congestion.csv
│   │   ├── dataset_modelo.csv
│   │   ├── mapeo_camaras.csv
│   │   ├── resumen_yolo_por_camara.csv
│   │   └── resumen_congestion_por_camara.csv
│   │
│   └── metadata/
│       ├── dataset_info.json
│       ├── etl_log.txt
│       └── validation_report.json
│
├── models/
│   ├── random_forest_congestion/
│   └── metricas_comparacion_modelos.csv
│
├── src/
│   ├── etl/
│   │   ├── extract.py
│   │   ├── transform.py
│   │   └── load.py
│   │
│   ├── ml/
│   │   ├── cnn_model.py
│   │   ├── data_preparation.py
│   │   ├── hybrid_model.py
│   │   ├── random_forest_model.py
│   │   └── train_models.py
│   │
│   └── utils/
│       ├── config.py
│       └── validation.py
│
├── archive/
│   ├── scripts_prueba/
│   ├── scripts_modelos_descartados/
│   ├── utilidades_antiguas/
│   ├── backups/
│   └── modelos_descartados/
│
├── main_etl.py
├── aplicar_yolo_dataset.py
├── crear_congestion_yolo.py
├── crear_dataset_modelo.py
├── coords.py
├── entrenar_random_forest_congestion.py
├── app.py
├── yolov8s.pt
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Evolución del Proyecto

La primera versión del proyecto descargaba imágenes directamente desde cámaras de tráfico disponibles online. El proceso funcionaba y permitía demostrar la extracción automática de datos, pero surgieron varias limitaciones importantes.

Las cámaras de tráfico se actualizan cada pocos minutos, por lo que para conseguir un dataset grande habría sido necesario mantener el sistema capturando imágenes durante muchas horas o días. Además, muchas cámaras no funcionaban correctamente o devolvían imágenes no válidas, como pantallas de error o mensajes de vídeo temporalmente no disponible.

Como consecuencia, el dataset inicial tenía muchas cámaras, pero muy pocas imágenes por cada una. Esto no era adecuado para entrenar un modelo predictivo, ya que el modelo necesita suficientes ejemplos por cámara para aprender patrones de congestión.

Por recomendación del profesor, se decidió centrar el proyecto en un número menor de cámaras, pero con más registros por cámara. Por ello se utilizó un dataset local más completo, formado por imágenes reales de 10 cámaras de tráfico. De esta forma se consiguió un dataset más equilibrado y útil para el entrenamiento de modelos.

Las capturas realizadas por el sistema propio se conservaron como evidencia de que el proceso de extracción funcionaba, pero el entrenamiento final se realizó con el dataset local más completo.

---

## Dataset Local de Cámaras

El dataset local se encuentra en:

```text
data/raw/camaras/
```

Cada carpeta representa una cámara distinta. El nombre de la carpeta coincide con el ID de la cámara.

Ejemplo:

```text
data/raw/camaras/
├── 634/
├── 668/
├── 696/
├── 731/
├── 773/
├── 791/
├── 866/
├── 971/
├── 1004/
└── 175471/
```

Los archivos de imagen siguen este formato:

```text
<ID_CAMARA>_<AAAA-MM-DD>_<HH-MM-SS>.jpg
```

Ejemplo:

```text
634_2025-10-27_08-27-10.jpg
```

A partir del nombre del archivo se extraen:

- ID de cámara.
- Fecha.
- Hora.
- Timestamp real de la imagen.

El dataset final contiene aproximadamente 3508 imágenes reales repartidas entre 10 cámaras.

---

## Cámaras Utilizadas

| ID cámara | Nombre aproximado | Zona |
|---:|---|---|
| 634 | Arturo Soria | Norte |
| 668 | A-2 C Torrejón de Ardoz | Este |
| 696 | A-3 D Santa Eugenia | Este |
| 731 | A-4 D San Cristóbal | Sur |
| 773 | A-42 Getafe S | Sur |
| 791 | A-5 Cuatro Vientos | Oeste |
| 866 | A-6 Moncloa | Oeste |
| 971 | M-50 D Perales del Río S | Sur |
| 1004 | M-40 D Montecarlo | Norte |
| 175471 | N-6 PK 47+350 C | Oeste |

Las coordenadas y zonas se preparan en el dataset limpio mediante el script:

```bash
python coords.py
```

---

## Flujo Final del Proyecto

El flujo final seguido en el proyecto es:

```text
1. Preparación del dataset local de cámaras.
2. Ejecución del ETL.
3. Generación del dataset base.
4. Aplicación de YOLO sobre las imágenes originales.
5. Conteo de vehículos por imagen.
6. Cálculo del score de congestión.
7. Creación de niveles de congestión.
8. Creación del dataset de entrenamiento.
9. Comparación de modelos.
10. Selección final de Random Forest.
11. Preparación de la aplicación web.
```

---

## Scripts Principales

### `main_etl.py`

Ejecuta el pipeline ETL principal.

Lee imágenes locales desde:

```text
data/raw/camaras/
```

Si existe este dataset local, el proyecto utiliza esas imágenes en lugar de descargar imágenes nuevas desde Internet.

Comando recomendado:

```bash
python main_etl.py --skip-validation
```

---

### `aplicar_yolo_dataset.py`

Aplica YOLOv8 sobre las imágenes originales para detectar vehículos.

Se detectan y cuentan principalmente:

```text
coches
motos
buses
camiones
```

También se corrige el caso en el que YOLO clasifica algunos vehículos grandes como `train`, tratándolos como buses para el cálculo del tráfico.

Este script genera:

```text
data/processed/dataset_final_yolo.csv
data/processed/resumen_yolo_por_camara.csv
```

Comando:

```bash
python aplicar_yolo_dataset.py
```

---

### `crear_congestion_yolo.py`

Crea una medida de congestión a partir de los vehículos detectados por YOLO.

El score utilizado es:

```text
score_congestion =
coches * 1.0
+ motos * 0.5
+ buses * 2.5
+ camiones * 2.0
```

La ponderación se justifica porque no todos los vehículos ocupan lo mismo en carretera.

| Vehículo | Peso |
|---|---:|
| Coche | 1.0 |
| Moto | 0.5 |
| Bus | 2.5 |
| Camión | 2.0 |

A partir de este score se generan tres niveles de tráfico:

| Nivel | Valor |
|---|---:|
| fluido | 1 |
| denso | 2 |
| congestionado | 3 |

Los umbrales se calculan por cámara, ya que cada cámara tiene un encuadre distinto.

Este script genera:

```text
data/processed/dataset_final_yolo_congestion.csv
data/processed/resumen_congestion_por_camara.csv
```

Comando:

```bash
python crear_congestion_yolo.py
```

---

### `crear_dataset_modelo.py`

Genera el dataset final utilizado para entrenar modelos tabulares.

Archivo generado:

```text
data/processed/dataset_modelo.csv
```

Variables principales:

```text
id_camara
hora
dia_semana
es_laboral
mes
nivel_congestion
```

El campo `nivel_congestion` es la variable objetivo.

Comando:

```bash
python crear_dataset_modelo.py
```

---

### `coords.py`

Actualiza el dataset limpio con:

```text
nombre_camara
latitud
longitud
zona_madrid
```

Este archivo es clave para la parte visual y de mapa.

Comando:

```bash
python coords.py
```

Archivo importante generado o actualizado:

```text
data/processed/dataset_final_limpio.csv
```

Este es el dataset que debe usarse para poner las cámaras en el mapa y para la aplicación web.

---

### `entrenar_random_forest_congestion.py`

Entrena el modelo final elegido: Random Forest.

Variables de entrada:

```text
id_camara
hora
dia_semana
es_laboral
mes
```

Variable objetivo:

```text
nivel_congestion
```

Comando:

```bash
python entrenar_random_forest_congestion.py
```

---

### `app.py`

Ejecuta la aplicación web desarrollada con Streamlit.

La aplicación utiliza únicamente:

```text
data/processed/dataset_final_limpio.csv
```

La web permite consultar:

- Resumen del dataset.
- Visualizaciones.
- Mapa de cámaras.
- Predicciones con Random Forest.
- Validación del dataset.
- Explorador de datos.

Comando:

```bash
streamlit run app.py
```

---

## Datasets Procesados

### `dataset_final_yolo_congestion.csv`

Dataset completo con información del ETL, detecciones de YOLO y niveles de congestión.

Contiene, entre otras columnas:

```text
id_registro
timestamp
id_camara
ruta_imagen
num_vehiculos
num_coches
num_motos
num_buses
num_trucks
score_congestion
nivel_congestion
congestion
```

Este dataset es el más completo para trazabilidad.

---

### `dataset_modelo.csv`

Dataset usado para entrenar el modelo final.

Contiene:

```text
id_camara
hora
dia_semana
es_laboral
mes
nivel_congestion
dia_semana_texto
nivel_congestion_texto
id_camara_original
```

Para entrenar el modelo:

```text
data/processed/dataset_modelo.csv
```

---

### `dataset_final_limpio.csv`

Dataset usado por la aplicación web y por el mapa.

Contiene:

```text
id_registro
timestamp
id_camara
nombre_camara
latitud
longitud
zona_madrid
intensidad_trafico
hora
dia_semana
es_laboral
score_congestion
nivel_congestion
congestion
```

Muy importante:

```text
La aplicación web usa únicamente:
data/processed/dataset_final_limpio.csv
```

Para poner las cámaras en el mapa:

```text
data/processed/dataset_final_limpio.csv
```

---

## Modelo Final Seleccionado

Se probaron varios modelos de clasificación:

| Modelo | Accuracy |
|---|---:|
| CNN con imágenes | 0.6695 |
| Random Forest | 0.6681 |
| Árbol de Decisión | 0.6595 |
| Gradient Boosting | 0.6553 |
| Red neuronal tabular | 0.6524 |
| XGBoost | 0.6453 |
| Regresión Logística | 0.5641 |

Aunque la CNN con imágenes obtuvo una accuracy ligeramente superior, se seleccionó Random Forest como modelo final porque:

- La diferencia con CNN fue mínima.
- Es más fácil de explicar.
- Tiene menor coste computacional.
- Entrena más rápido.
- Permite interpretar la importancia de variables.
- Se integra mejor con las variables tabulares del proyecto.
- Es más adecuado para una entrega clara y defendible.

Modelo final:

```text
Random Forest
Accuracy: 0.6681
random_state: 24
```

---

## Variables del Modelo Final

| Variable | Descripción |
|---|---|
| `id_camara` | Identificador de la cámara |
| `hora` | Hora del día |
| `dia_semana` | Día de la semana codificado o representado |
| `es_laboral` | Indica si el día es laborable |
| `mes` | Mes del año |

Variable objetivo:

```text
nivel_congestion
```

Mapeo:

| Valor | Nivel |
|---:|---|
| 1 | Fluido |
| 2 | Denso |
| 3 | Congestionado |

---

# Manual de Usuario sin Docker

## Objetivo del Manual

Este manual explica cómo ejecutar la aplicación web de TrafficVision sin utilizar Docker.

La aplicación permite visualizar el dataset final del proyecto, consultar gráficas, ver el mapa de cámaras y realizar predicciones del nivel de congestión mediante un modelo Random Forest.

La web utiliza únicamente el archivo:

```text
data/processed/dataset_final_limpio.csv
```

---

## Requisitos Previos

Antes de empezar, el usuario debe tener instalado:

```text
Python 3.9, 3.10 o 3.11
```

También es recomendable tener instalado:

```text
Visual Studio Code
```

Para comprobar si Python está instalado, abrir PowerShell y ejecutar:

```powershell
python --version
```

Debe aparecer algo parecido a:

```text
Python 3.10.x
```

o:

```text
Python 3.11.x
```

---

## Descargar o Descomprimir el Proyecto

Primero hay que tener la carpeta del proyecto descomprimida.

La carpeta principal debe llamarse algo parecido a:

```text
proyecto-computacion-I-main
```

Dentro de esa carpeta deben aparecer archivos como:

```text
app.py
requirements.txt
README.md
main_etl.py
entrenar_random_forest_congestion.py
data/
models/
src/
```

El archivo más importante para abrir la web es:

```text
app.py
```

El dataset principal de la web es:

```text
data/processed/dataset_final_limpio.csv
```

---

## Abrir el Proyecto en Visual Studio Code

Abrir Visual Studio Code.

Seleccionar:

```text
File > Open Folder
```

Elegir la carpeta:

```text
proyecto-computacion-I-main
```

Después abrir una terminal dentro de VS Code:

```text
Terminal > New Terminal
```

La terminal debe quedar situada en la carpeta raíz del proyecto.

Debe aparecer algo parecido a:

```powershell
PS C:\Users\...\proyecto-computacion-I-main>
```

---

## Crear Entorno Virtual

En la terminal, ejecutar:

```powershell
python -m venv venv
```

Esto crea una carpeta llamada:

```text
venv
```

Ese entorno virtual sirve para instalar las librerías del proyecto sin afectar al resto del ordenador.

---

## Instalar las Dependencias Necesarias

Para abrir la web y usar el Random Forest, se pueden instalar las librerías mínimas necesarias.

Ejecutar:

```powershell
.\venv\Scripts\python.exe -m pip install --upgrade pip
```

Después:

```powershell
.\venv\Scripts\python.exe -m pip install streamlit pandas numpy scikit-learn joblib plotly matplotlib pillow
```

Con esto debería ser suficiente para abrir la aplicación web.

También se puede instalar todo el archivo de dependencias:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Esta opción puede tardar más porque instala librerías adicionales usadas durante el desarrollo del proyecto.

---

## Ejecutar la Aplicación Web

Desde la misma terminal, ejecutar:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Al ejecutar ese comando, se abrirá automáticamente una página en el navegador.

La dirección será:

```text
http://localhost:8501
```

En caso de que no se abra automáticamente, copiar esa dirección y pegarla en el navegador.

---

## Uso de la Aplicación

La aplicación tiene un menú lateral con varias secciones.

### Inicio

En esta pantalla se muestra un resumen general del proyecto.

Aparecen métricas como:

```text
Registros
Columnas
Cámaras únicas
Zonas
Nivel más frecuente
Score medio
Días distintos
```

Estas métricas se calculan a partir de:

```text
data/processed/dataset_final_limpio.csv
```

---

### Resumen del Dataset

Esta sección muestra información más detallada del dataset:

```text
registros totales
número de columnas
completitud
rango temporal
niveles de congestión
cámaras utilizadas
zonas
valores nulos
```

También permite comprobar que el dataset está correctamente cargado.

---

### Visualizaciones

En esta sección se muestran gráficas basadas en los datos reales.

Entre ellas:

```text
registros por zona
niveles de congestión
score medio por hora
score medio por cámara
score medio por día de la semana
comparación entre días laborables y no laborables
registros a lo largo del tiempo
```

Estas gráficas ayudan a interpretar el comportamiento del tráfico en las cámaras analizadas.

---

### Mapa de Cámaras

Esta sección muestra un mapa interactivo con las cámaras utilizadas en el proyecto.

El mapa usa las columnas:

```text
id_camara
nombre_camara
latitud
longitud
zona_madrid
```

La información procede de:

```text
data/processed/dataset_final_limpio.csv
```

En el mapa debe aparecer una marca por cada cámara.

---

### Predicción Random Forest

Esta es la sección principal para realizar predicciones.

El modelo utilizado es:

```text
Random Forest
```

La accuracy de referencia del modelo final es:

```text
0.6681
```

La predicción se realiza a partir de las siguientes variables:

```text
cámara
hora
día de la semana
si es laborable o no
mes
```

El usuario debe seleccionar esos valores en la interfaz y pulsar:

```text
Predecir nivel de congestión
```

La aplicación devolverá uno de estos tres resultados:

| Resultado | Significado |
|---|---|
| Fluido | Tráfico bajo |
| Denso | Tráfico medio |
| Congestionado | Tráfico alto |

---

## Ejemplo de Predicción

Ejemplo de uso:

```text
Cámara: Arturo Soria
Hora: 8
Día de la semana: Monday
Laborable: Sí
Mes: 10
```

Después de pulsar el botón, la aplicación mostrará una predicción como:

```text
Denso
```

Esto significa que, según el modelo Random Forest, para esa cámara y esas condiciones temporales, el tráfico esperado sería de nivel medio.

---

## Archivos Necesarios para que Funcione la Web

Para que la aplicación funcione correctamente, deben existir estos archivos:

```text
app.py
data/processed/dataset_final_limpio.csv
requirements.txt
```

También deben mantenerse las carpetas:

```text
data/
src/
models/
```

Aunque la web actual usa principalmente `dataset_final_limpio.csv`, es recomendable conservar la estructura completa del proyecto.

---

## No es Necesario Usar Docker

Docker no es obligatorio.

La aplicación puede ejecutarse directamente con Python y Streamlit usando:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Por tanto, aunque Docker no funcione en un ordenador, la web puede abrirse igualmente siguiendo este manual.

---

## Errores Frecuentes

### Error: `No module named streamlit`

Significa que Streamlit no está instalado.

Solución:

```powershell
.\venv\Scripts\python.exe -m pip install streamlit
```

Después volver a ejecutar:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

---

### Error: `No module named pandas`

Solución:

```powershell
.\venv\Scripts\python.exe -m pip install pandas
```

---

### Error: `No module named sklearn`

Solución:

```powershell
.\venv\Scripts\python.exe -m pip install scikit-learn
```

---

### Error: `No module named plotly`

Solución:

```powershell
.\venv\Scripts\python.exe -m pip install plotly
```

---

### Error: no se encuentra `dataset_final_limpio.csv`

Comprobar que existe este archivo:

```text
data/processed/dataset_final_limpio.csv
```

La ruta debe ser exactamente esa.

Si el archivo no existe, la app no podrá cargar los datos.

---

### Error: el navegador no se abre automáticamente

Abrir manualmente esta dirección:

```text
http://localhost:8501
```

---

### Error: el puerto 8501 está ocupado

Puede ocurrir si ya hay otra app Streamlit abierta.

Cerrar la terminal anterior con:

```text
Ctrl + C
```

y volver a ejecutar:

```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

---

## Ejecución Rápida Resumida

Desde cero, los comandos principales son:

```powershell
cd ruta\del\proyecto\proyecto-computacion-I-main
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install streamlit pandas numpy scikit-learn joblib plotly matplotlib pillow
.\venv\Scripts\python.exe -m streamlit run app.py
```

Después abrir:

```text
http://localhost:8501
```

---

## Comprobación Final

La web está funcionando correctamente si:

```text
se abre TrafficVision en el navegador;
en Inicio aparecen los registros, cámaras y zonas;
en Mapa de cámaras aparecen las cámaras colocadas;
en Predicción Random Forest se puede seleccionar cámara, hora, día, laborable y mes;
al pulsar el botón aparece una predicción: Fluido, Denso o Congestionado.
```

---

## Ejecución Completa del Pipeline

Si se quiere reconstruir todo desde los datos originales en `data/raw/camaras/`, ejecutar:

```bash
python main_etl.py --skip-validation
python aplicar_yolo_dataset.py
python crear_congestion_yolo.py
python crear_dataset_modelo.py
python coords.py
python entrenar_random_forest_congestion.py
```

Después abrir la web:

```bash
streamlit run app.py
```

---

## Notas Metodológicas

La etiqueta de congestión no se asigna de forma aleatoria. Se obtiene a partir de las imágenes reales mediante detección de vehículos con YOLO.

No se utiliza `score_congestion` como variable de entrada del modelo final, porque ese score se usa para construir la variable objetivo. Incluirlo como variable de entrada supondría fuga de información.

La congestión se calcula por cámara porque cada cámara tiene un encuadre y una densidad visual distinta. Esto permite comparar imágenes dentro de la misma cámara de manera más justa.

---

## Limitaciones del Proyecto

El proyecto presenta varias limitaciones:

- El dataset contiene aproximadamente 3508 imágenes, una cantidad suficiente para una versión académica, pero limitada para un sistema real.
- Solo se utilizan 10 cámaras.
- La etiqueta de congestión se genera automáticamente mediante YOLO y un score ponderado.
- Algunas detecciones de vehículos pueden no ser perfectas debido a la resolución o perspectiva de las cámaras.
- El modelo podría mejorar con más imágenes, más cámaras y más datos históricos.

---

## Posibles Mejoras Futuras

Algunas mejoras futuras serían:

- Recopilar imágenes durante más tiempo.
- Aumentar el número de cámaras.
- Incorporar datos reales de intensidad de tráfico si estuvieran disponibles.
- Mejorar el etiquetado de congestión con validación manual.
- Usar modelos híbridos que combinen imagen, datos temporales y meteorología.
- Desplegar la aplicación en un servidor accesible online.
- Optimizar Docker para que sea más ligero.

---

## Contribuciones

Este proyecto es parte del curso de Computación I de la Universidad Europea de Madrid.

### Autor

- Matías Jackson

### Supervisión Académica

- Universidad Europea de Madrid
- Departamento de Computación

---

## Licencia

Este proyecto es de uso académico exclusivo para el curso de Computación I.

---

## Referencias

- DGT NAP - Punto de Acceso Nacional de Tráfico.
- Datos Abiertos Madrid - Portal de datos del Ayuntamiento.
- AEMET OpenData - API de datos meteorológicos.
- Datos.gob.es - Portal de datos abiertos del gobierno.
- Ultralytics YOLO - Detección de objetos.

---

## Contacto

Para consultas académicas:

- Universidad Europea de Madrid
- Curso: Computación I (2025/26)

---

**Versión**: 2.1  
**Fase**: A2 - ETL, Dataset Final, Modelado Predictivo y Aplicación Web  
**Última actualización**: Julio 2026