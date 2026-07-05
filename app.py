import streamlit as st
import pandas as pd
from pathlib import Path
import plotly.express as px

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# =========================
# CONFIGURACIÓN GENERAL
# =========================

st.set_page_config(
    page_title="TrafficVision",
    layout="wide"
)

BASE_DIR = Path(__file__).parent

# IMPORTANTE:
# Toda la aplicación trabaja únicamente con este dataset.
DATASET_PATH = BASE_DIR / "data" / "processed" / "dataset_final_limpio.csv"


# =========================
# PALETA Y ESTILOS
# =========================

PALETTE = {
    "neon_pink": "#FF2D95",
    "neon_purple": "#B026FF",
    "neon_cyan": "#00E5FF",
    "neon_blue": "#008CFF",
    "neon_green": "#39FF14",

    "peach": "#FF2D95",
    "lavender": "#B026FF",
    "ice_blue": "#00E5FF",
    "steel_blue": "#008CFF",

    "dark_blue": "#07111F",
    "snow": "#F7FAFC",
    "text": "#15202B"
}

CHART_COLORS = [
    PALETTE["neon_pink"],
    PALETTE["neon_purple"],
    PALETTE["neon_cyan"],
    PALETTE["neon_blue"],
    PALETTE["neon_green"]
]

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Poppins', sans-serif;
        }}

        .stApp {{
            background:
                radial-gradient(circle at top left, rgba(255,45,149,0.16) 0, transparent 30%),
                radial-gradient(circle at top right, rgba(0,229,255,0.16) 0, transparent 32%),
                radial-gradient(circle at bottom left, rgba(176,38,255,0.10) 0, transparent 28%),
                linear-gradient(135deg, #F8FAFC 0%, #EEF4FA 55%, #F6F9FF 100%);
            color: {PALETTE["text"]};
        }}

        section[data-testid="stSidebar"] {{
            background:
                radial-gradient(circle at top left, rgba(255,45,149,0.35), transparent 34%),
                radial-gradient(circle at bottom right, rgba(0,229,255,0.32), transparent 38%),
                linear-gradient(180deg, #07111F 0%, #101B35 100%);
        }}

        section[data-testid="stSidebar"] * {{
            color: white !important;
        }}

        section[data-testid="stSidebar"] .stRadio > label {{
            font-weight: 700;
            font-size: 1rem;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background: rgba(255, 255, 255, 0.10);
            padding: 0.55rem 0.75rem;
            border-radius: 14px;
            margin-bottom: 0.35rem;
            transition: all 0.2s ease;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(255, 255, 255, 0.22);
            transform: translateX(3px);
        }}

        h1 {{
            color: {PALETTE["dark_blue"]};
            font-size: 3rem !important;
            font-weight: 800 !important;
            letter-spacing: -1.5px;
        }}

        h2, h3 {{
            color: {PALETTE["dark_blue"]};
            font-weight: 750 !important;
        }}

        .main-header {{
            padding: 2rem 2rem;
            border-radius: 28px;
            background: linear-gradient(135deg, rgba(255,255,255,0.92), rgba(216,203,214,0.65));
            border: 1px solid rgba(120,151,181,0.28);
            box-shadow: 0 20px 50px rgba(0,229,255,0.16), 0 0 28px rgba(255,45,149,0.10);
            margin-bottom: 2rem;
        }}

        .main-header-title {{
            font-size: 3.1rem;
            font-weight: 800;
            color: {PALETTE["dark_blue"]};
            margin-bottom: 0.3rem;
        }}

        .main-header-subtitle {{
            font-size: 1.2rem;
            color: #566B7F;
            max-width: 900px;
        }}

        .soft-card {{
            background: rgba(255, 255, 255, 0.82);
            padding: 1.4rem;
            border-radius: 24px;
            border: 1px solid rgba(120,151,181,0.18);
            box-shadow: 0 14px 35px rgba(0,140,255,0.12), 0 0 22px rgba(255,45,149,0.08);
            margin-bottom: 1.2rem;
        }}

        .soft-card p {{
            font-size: 1.02rem;
            color: #4F6070;
            line-height: 1.7;
        }}

        .pill {{
            display: inline-block;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            background: linear-gradient(135deg, rgba(255,45,149,0.16), rgba(0,229,255,0.16));
            color: {PALETTE["dark_blue"]};
            font-weight: 700;
            font-size: 0.88rem;
            margin-right: 0.4rem;
            margin-bottom: 0.4rem;
        }}

        div[data-testid="stMetric"] {{
            background: rgba(255,255,255,0.86);
            padding: 1.2rem 1.3rem;
            border-radius: 22px;
            border: 1px solid rgba(120,151,181,0.20);
            box-shadow: 0 12px 28px rgba(48,71,94,0.10);
        }}

        div[data-testid="stMetric"] label {{
            color: #5C6F82 !important;
            font-weight: 600;
        }}

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            color: {PALETTE["dark_blue"]};
            font-weight: 800;
        }}

        .status-valid {{
            background: linear-gradient(135deg, {PALETTE["ice_blue"]}, {PALETTE["lavender"]});
            color: {PALETTE["dark_blue"]};
            padding: 1rem 1.25rem;
            border-radius: 18px;
            font-weight: 700;
            border: 1px solid rgba(120,151,181,0.25);
            margin-bottom: 1.2rem;
        }}

        .status-warning {{
            background: linear-gradient(135deg, {PALETTE["peach"]}, {PALETTE["lavender"]});
            color: {PALETTE["dark_blue"]};
            padding: 1rem 1.25rem;
            border-radius: 18px;
            font-weight: 700;
            border: 1px solid rgba(120,151,181,0.25);
            margin-bottom: 1.2rem;
        }}

        .prediction-box {{
            background: linear-gradient(135deg, rgba(255,45,149,0.14), rgba(0,229,255,0.18));
            padding: 1.5rem;
            border-radius: 24px;
            border: 1px solid rgba(120,151,181,0.25);
            box-shadow: 0 14px 35px rgba(0,140,255,0.12);
            margin-top: 1rem;
        }}

        .prediction-title {{
            font-size: 1.2rem;
            font-weight: 700;
            color: {PALETTE["dark_blue"]};
            margin-bottom: 0.5rem;
        }}

        .prediction-value {{
            font-size: 2.3rem;
            font-weight: 800;
            color: {PALETTE["dark_blue"]};
        }}

        .stDataFrame {{
            border-radius: 20px;
            overflow: hidden;
            box-shadow: 0 14px 35px rgba(48,71,94,0.08);
        }}

        .stButton > button,
        .stDownloadButton > button {{
            background: linear-gradient(135deg, {PALETTE["neon_pink"]}, {PALETTE["neon_blue"]});
            color: white;
            border: none;
            border-radius: 16px;
            padding: 0.7rem 1.2rem;
            font-weight: 700;
            box-shadow: 0 10px 25px rgba(48,71,94,0.18);
        }}

        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 14px 30px rgba(48,71,94,0.25);
        }}

        [data-testid="stAlert"] {{
            border-radius: 18px;
            border: none;
        }}

        .small-muted {{
            color: #66798B;
            font-size: 0.95rem;
        }}
    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# FUNCIONES GENERALES
# =========================

@st.cache_data
def load_dataset():
    if not DATASET_PATH.exists():
        return None

    df_loaded = pd.read_csv(DATASET_PATH)

    if "timestamp" in df_loaded.columns:
        df_loaded["timestamp"] = pd.to_datetime(df_loaded["timestamp"], errors="coerce")

    if "mes" not in df_loaded.columns and "timestamp" in df_loaded.columns:
        df_loaded["mes"] = df_loaded["timestamp"].dt.month

    return df_loaded


def apply_chart_style(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        font=dict(color=PALETTE["text"]),
        title_font=dict(size=20, color=PALETTE["dark_blue"]),
        legend=dict(
            bgcolor="rgba(255,255,255,0)",
            bordercolor="rgba(255,255,255,0)"
        ),
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def safe_bool_series(series):
    if series.dtype == bool:
        return series

    return series.astype(str).str.lower().isin(
        ["true", "1", "sí", "si", "yes", "laboral"]
    )


def clean_unique_count(series):
    return (
        series
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .nunique()
    )


def normalize_congestion_label(value):
    value_str = str(value).strip().lower()

    mapping = {
        "1": "Fluido",
        "fluido": "Fluido",
        "2": "Denso",
        "denso": "Denso",
        "3": "Congestionado",
        "congestionado": "Congestionado"
    }

    return mapping.get(value_str, str(value))


def get_day_order():
    return [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        "lunes",
        "martes",
        "miércoles",
        "miercoles",
        "jueves",
        "viernes",
        "sábado",
        "sabado",
        "domingo"
    ]


def classify_time_slot(hour):
    hour = int(hour)

    if 6 <= hour < 12:
        return "Mañana"
    elif 12 <= hour < 18:
        return "Tarde"
    elif 18 <= hour < 24:
        return "Noche"
    else:
        return "Madrugada"


# =========================
# FUNCIONES RANDOM FOREST
# =========================

def prepare_model_dataframe(df_input):
    required_cols = [
        "id_camara",
        "hora",
        "dia_semana",
        "es_laboral",
        "nivel_congestion"
    ]

    missing = [col for col in required_cols if col not in df_input.columns]

    if missing:
        return None, missing

    model_df = df_input.copy()

    if "mes" not in model_df.columns:
        if "timestamp" in model_df.columns:
            model_df["mes"] = pd.to_datetime(model_df["timestamp"], errors="coerce").dt.month
        else:
            model_df["mes"] = 1

    model_df = model_df[
        [
            "id_camara",
            "hora",
            "dia_semana",
            "es_laboral",
            "mes",
            "nivel_congestion"
        ]
    ].copy()

    model_df = model_df.dropna()

    if model_df.empty:
        return None, ["El dataset no tiene registros válidos para entrenar el modelo."]

    model_df["id_camara"] = model_df["id_camara"].astype(str)
    model_df["dia_semana"] = model_df["dia_semana"].astype(str)
    model_df["hora"] = pd.to_numeric(model_df["hora"], errors="coerce")
    model_df["mes"] = pd.to_numeric(model_df["mes"], errors="coerce")
    model_df["es_laboral"] = safe_bool_series(model_df["es_laboral"]).astype(int)
    model_df["nivel_congestion"] = model_df["nivel_congestion"].astype(str)

    model_df = model_df.dropna()

    return model_df, []


@st.cache_resource
def train_random_forest(df_input):
    model_df, errors = prepare_model_dataframe(df_input)

    if errors:
        return None, None, None, None, errors

    if model_df["nivel_congestion"].nunique() < 2:
        return None, None, None, None, [
            "La variable nivel_congestion tiene menos de 2 clases. No se puede entrenar el modelo."
        ]

    features = [
        "id_camara",
        "hora",
        "dia_semana",
        "es_laboral",
        "mes"
    ]

    X_raw = model_df[features].copy()
    y = model_df["nivel_congestion"].copy()

    X_encoded = pd.get_dummies(
        X_raw,
        columns=["id_camara", "dia_semana"],
        drop_first=False
    )

    stratify = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=0.2,
        random_state=24,
        stratify=stratify
    )

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=24,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    importances = pd.DataFrame(
        {
            "Variable": X_encoded.columns,
            "Importancia": model.feature_importances_
        }
    ).sort_values("Importancia", ascending=False)

    return model, list(X_encoded.columns), accuracy, importances, []


def build_prediction_row(id_camara, hora, dia_semana, es_laboral, mes):
    return pd.DataFrame(
        [
            {
                "id_camara": str(id_camara),
                "hora": int(hora),
                "dia_semana": str(dia_semana),
                "es_laboral": int(es_laboral),
                "mes": int(mes)
            }
        ]
    )


def encode_prediction_row(row_df, feature_columns):
    row_encoded = pd.get_dummies(
        row_df,
        columns=["id_camara", "dia_semana"],
        drop_first=False
    )

    row_encoded = row_encoded.reindex(columns=feature_columns, fill_value=0)

    return row_encoded


# =========================
# CARGA DE DATOS
# =========================

df = load_dataset()


# =========================
# SIDEBAR
# =========================

st.sidebar.title("TrafficVision")
st.sidebar.markdown("**Análisis Inteligente del Tráfico Urbano**")
st.sidebar.markdown("---")

section = st.sidebar.radio(
    "Navegación",
    [
        "Inicio",
        "Resumen del dataset",
        "Visualizaciones",
        "Mapa de cámaras",
        "Predicción Random Forest",
        "Validación",
        "Datos"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    <div style="font-size:0.9rem; line-height:1.5;">
        Proyecto de Computación I<br>
        Universidad Europea de Madrid
    </div>
    """,
    unsafe_allow_html=True
)


# =========================
# CABECERA
# =========================

st.markdown(
    """
    <div class="main-header">
        <div class="main-header-title">TrafficVision</div>
        <div class="main-header-subtitle">
            Análisis inteligente del tráfico urbano mediante cámaras, detección de vehículos,
            niveles de congestión y modelo predictivo Random Forest.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

if df is None:
    st.error("No se ha encontrado el archivo data/processed/dataset_final_limpio.csv")
    st.warning("Ejecuta primero los scripts necesarios para generar el dataset limpio.")
    st.stop()


# =========================
# INICIO
# =========================

if section == "Inicio":
    st.markdown(
        """
        <div class="soft-card">
            <h2>Panel de control del proyecto</h2>
            <p>
                Esta interfaz presenta los resultados finales del proyecto TrafficVision.
                Toda la web utiliza únicamente el archivo <strong>dataset_final_limpio.csv</strong>,
                que contiene las cámaras, zonas, coordenadas, score de congestión y nivel de tráfico.
            </p>
            <span class="pill">Dataset limpio</span>
            <span class="pill">Madrid</span>
            <span class="pill">Cámaras de tráfico</span>
            <span class="pill">YOLO</span>
            <span class="pill">Congestión</span>
            <span class="pill">Random Forest</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Registros", len(df))

    with col2:
        st.metric("Columnas", len(df.columns))

    with col3:
        camaras = df["id_camara"].nunique() if "id_camara" in df.columns else "N/A"
        st.metric("Cámaras únicas", camaras)

    with col4:
        zonas = clean_unique_count(df["zona_madrid"]) if "zona_madrid" in df.columns else "N/A"
        st.metric("Zonas", zonas)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        if "nivel_congestion" in df.columns:
            nivel_mas_frecuente = df["nivel_congestion"].mode().iloc[0]
            st.metric("Nivel más frecuente", normalize_congestion_label(nivel_mas_frecuente))
        else:
            st.metric("Nivel más frecuente", "N/A")

    with col2:
        if "score_congestion" in df.columns:
            st.metric("Score medio", round(df["score_congestion"].mean(), 2))
        else:
            st.metric("Score medio", "N/A")

    with col3:
        if "timestamp" in df.columns:
            st.metric("Días distintos", df["timestamp"].dt.date.nunique())
        else:
            st.metric("Días distintos", "N/A")

    st.markdown("---")

    st.subheader("Vista previa del dataset limpio")
    st.dataframe(df.head(20), use_container_width=True)


# =========================
# RESUMEN DEL DATASET
# =========================

elif section == "Resumen del dataset":
    st.header("Resumen del dataset limpio")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Registros totales", len(df))

    with col2:
        st.metric("Columnas", len(df.columns))

    with col3:
        completitud = round((1 - df.isna().sum().sum() / (df.shape[0] * df.shape[1])) * 100, 2)
        st.metric("Completitud", f"{completitud}%")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Rango temporal")
        if "timestamp" in df.columns:
            st.write("Fecha mínima:", df["timestamp"].min())
            st.write("Fecha máxima:", df["timestamp"].max())
            st.write("Días distintos:", df["timestamp"].dt.date.nunique())
        else:
            st.write("No hay columna timestamp.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Congestión")
        if "nivel_congestion" in df.columns:
            congestion_counts = df["nivel_congestion"].value_counts().reset_index()
            congestion_counts.columns = ["Nivel de congestión", "Registros"]
            congestion_counts["Nivel de congestión"] = congestion_counts["Nivel de congestión"].apply(
                normalize_congestion_label
            )
            st.dataframe(congestion_counts, use_container_width=True)
        else:
            st.write("No hay columna nivel_congestion.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Cámaras")
        if "id_camara" in df.columns:
            st.write("Cámaras únicas:", df["id_camara"].nunique())

            cam_cols = [
                col for col in [
                    "id_camara",
                    "nombre_camara",
                    "zona_madrid",
                    "latitud",
                    "longitud"
                ]
                if col in df.columns
            ]

            camaras_df = df[cam_cols].drop_duplicates().sort_values("id_camara")
            st.dataframe(camaras_df, use_container_width=True)
        else:
            st.write("No hay columna id_camara.")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.subheader("Zonas")
        if "zona_madrid" in df.columns:
            zonas_df = df["zona_madrid"].value_counts().reset_index()
            zonas_df.columns = ["Zona", "Registros"]
            st.dataframe(zonas_df, use_container_width=True)
        else:
            st.write("No hay columna zona_madrid.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("Columnas del dataset limpio")
    st.write(list(df.columns))

    st.subheader("Valores nulos por columna")
    nulls = df.isna().sum().reset_index()
    nulls.columns = ["Columna", "Valores nulos"]
    st.dataframe(nulls, use_container_width=True)


# =========================
# VISUALIZACIONES
# =========================

elif section == "Visualizaciones":
    st.header("Visualizaciones del dataset limpio")

    col1, col2 = st.columns(2)

    with col1:
        if "zona_madrid" in df.columns:
            st.subheader("Registros por zona")
            zona_counts = df["zona_madrid"].value_counts().reset_index()
            zona_counts.columns = ["Zona", "Registros"]

            fig = px.bar(
                zona_counts,
                x="Zona",
                y="Registros",
                color="Zona",
                title="Distribución de registros por zona",
                color_discrete_sequence=CHART_COLORS
            )
            fig = apply_chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hay columna zona_madrid para generar esta visualización.")

    with col2:
        if "nivel_congestion" in df.columns:
            st.subheader("Niveles de congestión")
            congestion_counts = df["nivel_congestion"].value_counts().reset_index()
            congestion_counts.columns = ["Nivel", "Registros"]
            congestion_counts["Nivel"] = congestion_counts["Nivel"].apply(normalize_congestion_label)

            fig = px.pie(
                congestion_counts,
                names="Nivel",
                values="Registros",
                title="Distribución de niveles de congestión",
                color_discrete_sequence=CHART_COLORS
            )
            fig = apply_chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hay columna nivel_congestion para generar esta visualización.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        if "hora" in df.columns and "score_congestion" in df.columns:
            st.subheader("Score medio por hora")
            hora_df = (
                df.groupby("hora")["score_congestion"]
                .mean()
                .reset_index()
                .sort_values("hora")
            )

            fig = px.line(
                hora_df,
                x="hora",
                y="score_congestion",
                markers=True,
                title="Evolución del score medio de congestión por hora",
                color_discrete_sequence=[PALETTE["dark_blue"]]
            )
            fig.update_traces(line=dict(width=4), marker=dict(size=9))
            fig = apply_chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hay columnas hora y score_congestion para esta visualización.")

    with col2:
        camera_col = "nombre_camara" if "nombre_camara" in df.columns else "id_camara"

        if camera_col in df.columns and "score_congestion" in df.columns:
            st.subheader("Score medio por cámara")
            camara_df = (
                df.groupby(camera_col)["score_congestion"]
                .mean()
                .reset_index()
                .sort_values("score_congestion", ascending=False)
            )

            fig = px.bar(
                camara_df,
                x=camera_col,
                y="score_congestion",
                color=camera_col,
                title="Score medio de congestión por cámara",
                color_discrete_sequence=CHART_COLORS
            )
            fig.update_layout(xaxis_tickangle=-35)
            fig = apply_chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hay columnas de cámara y score_congestion para esta visualización.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        if "dia_semana" in df.columns and "score_congestion" in df.columns:
            st.subheader("Score medio por día de la semana")
            dia_df = (
                df.groupby("dia_semana")["score_congestion"]
                .mean()
                .reset_index()
            )

            day_order = get_day_order()
            dia_df["orden"] = dia_df["dia_semana"].apply(
                lambda x: day_order.index(str(x)) if str(x) in day_order else 99
            )
            dia_df = dia_df.sort_values("orden").drop(columns=["orden"])

            fig = px.bar(
                dia_df,
                x="dia_semana",
                y="score_congestion",
                color="dia_semana",
                title="Score medio de congestión por día",
                color_discrete_sequence=CHART_COLORS
            )
            fig = apply_chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hay columnas dia_semana y score_congestion para esta visualización.")

    with col2:
        if "es_laboral" in df.columns and "score_congestion" in df.columns:
            st.subheader("Laboral vs no laboral")

            laboral_df = df.copy()
            laboral_df["tipo_dia"] = safe_bool_series(laboral_df["es_laboral"]).map(
                {True: "Laboral", False: "No laboral"}
            )

            laboral_grouped = (
                laboral_df.groupby("tipo_dia")["score_congestion"]
                .mean()
                .reset_index()
            )

            fig = px.bar(
                laboral_grouped,
                x="tipo_dia",
                y="score_congestion",
                color="tipo_dia",
                title="Score medio según tipo de día",
                color_discrete_sequence=CHART_COLORS
            )
            fig = apply_chart_style(fig)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No hay columnas es_laboral y score_congestion para esta visualización.")

    st.markdown("---")

    if "timestamp" in df.columns:
        st.subheader("Registros a lo largo del tiempo")

        time_counts = (
            df.groupby(df["timestamp"].dt.date)
            .size()
            .reset_index(name="Registros")
        )
        time_counts.columns = ["Fecha", "Registros"]

        fig = px.line(
            time_counts,
            x="Fecha",
            y="Registros",
            markers=True,
            title="Evolución temporal de registros",
            color_discrete_sequence=[PALETTE["dark_blue"]]
        )
        fig.update_traces(line=dict(width=4), marker=dict(size=9))
        fig = apply_chart_style(fig)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No hay columna timestamp para representar la evolución temporal.")


# =========================
# MAPA DE CÁMARAS
# =========================

elif section == "Mapa de cámaras":
    st.header("Mapa de cámaras")

    if "latitud" not in df.columns or "longitud" not in df.columns:
        st.error("El dataset limpio no contiene columnas de latitud y longitud.")
    else:
        map_df = df.dropna(subset=["latitud", "longitud"]).copy()

        if "id_camara" in map_df.columns:
            map_df = map_df.drop_duplicates(subset=["id_camara"])

        st.markdown(
            f"""
            <div class="soft-card">
                <h3>Ubicación de cámaras de tráfico</h3>
                <p>
                    Mostrando <strong>{len(map_df)}</strong> cámaras con coordenadas.
                    Los puntos se colorean por zona de Madrid.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        hover_cols = [
            col for col in [
                "id_camara",
                "nombre_camara",
                "zona_madrid",
                "intensidad_trafico",
                "nivel_congestion",
                "score_congestion"
            ]
            if col in map_df.columns
        ]

        hover_name = "nombre_camara" if "nombre_camara" in map_df.columns else "id_camara"

        fig = px.scatter_mapbox(
            map_df,
            lat="latitud",
            lon="longitud",
            color="zona_madrid" if "zona_madrid" in map_df.columns else None,
            hover_name=hover_name,
            hover_data=hover_cols,
            zoom=9,
            height=650,
            title="Mapa interactivo de cámaras",
            color_discrete_sequence=CHART_COLORS
        )

        fig.update_traces(marker=dict(size=14))

        fig.update_layout(
            mapbox_style="open-street-map",
            paper_bgcolor="rgba(255,255,255,0)",
            font=dict(color=PALETTE["text"]),
            title_font=dict(size=20, color=PALETTE["dark_blue"]),
            margin={"r": 0, "t": 50, "l": 0, "b": 0}
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Cámaras usadas en el mapa")

        cols_mapa = [
            col for col in [
                "id_camara",
                "nombre_camara",
                "zona_madrid",
                "latitud",
                "longitud"
            ]
            if col in map_df.columns
        ]

        st.dataframe(map_df[cols_mapa], use_container_width=True)


# =========================
# PREDICCIÓN RANDOM FOREST
# =========================

elif section == "Predicción Random Forest":
    st.header("Predicción con Random Forest")

    st.markdown(
        """
        <div class="soft-card">
            <h3>Modelo predictivo</h3>
            <p>
                Esta sección permite realizar predicciones con un modelo Random Forest.
                La métrica de referencia del modelo final es una accuracy de <strong>0.6681</strong>,
                obtenida durante la comparación de modelos. La predicción se basa en la cámara,
                la hora, el día de la semana, si es laborable y el mes.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <div class="soft-card">
            <h3>Preguntas rápidas basadas en los datos</h3>
            <p>
                Estas preguntas cerradas se responden automáticamente a partir del dataset limpio
                utilizado por la aplicación.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Pregunta 1: franja horaria con mayor score medio
    if "hora" in df.columns and "score_congestion" in df.columns:
        df_preguntas = df.copy()
        df_preguntas["franja_horaria"] = df_preguntas["hora"].apply(classify_time_slot)

        franja_scores = (
            df_preguntas.groupby("franja_horaria")["score_congestion"]
            .mean()
            .sort_values(ascending=False)
        )

        franja_mayor = franja_scores.index[0]
        score_franja = round(franja_scores.iloc[0], 2)

        opciones_franja = ["Mañana", "Tarde", "Noche", "Madrugada"]

        with st.expander("Pregunta 1: ¿En qué franja horaria hay más congestión media?"):
            st.radio(
                "Selecciona la respuesta correcta:",
                opciones_franja,
                index=opciones_franja.index(franja_mayor),
                disabled=True,
                key="pregunta_datos_1"
            )

            st.success(
                f"Respuesta correcta: {franja_mayor}. "
                f"Según el dataset, es la franja con mayor score medio de congestión ({score_franja})."
            )

    # Pregunta 2: zona más representada
    if "zona_madrid" in df.columns:
        zona_counts = df["zona_madrid"].value_counts()
        zona_mayor = zona_counts.index[0]
        registros_zona = int(zona_counts.iloc[0])

        opciones_zona = list(zona_counts.index)

        with st.expander("Pregunta 2: ¿Qué zona está más representada en el dataset?"):
            st.radio(
                "Selecciona la respuesta correcta:",
                opciones_zona,
                index=opciones_zona.index(zona_mayor),
                disabled=True,
                key="pregunta_datos_2"
            )

            st.success(
                f"Respuesta correcta: {zona_mayor}. "
                f"Es la zona con más registros en el dataset ({registros_zona} registros)."
            )

    # Pregunta 3: cámara con mayor score medio
    camera_col = "nombre_camara" if "nombre_camara" in df.columns else "id_camara"

    if camera_col in df.columns and "score_congestion" in df.columns:
        camara_scores = (
            df.groupby(camera_col)["score_congestion"]
            .mean()
            .sort_values(ascending=False)
        )

        camara_mayor = camara_scores.index[0]
        score_camara = round(camara_scores.iloc[0], 2)

        opciones_camara = list(camara_scores.index[:4])

        if camara_mayor not in opciones_camara:
            opciones_camara.append(camara_mayor)

        with st.expander("Pregunta 3: ¿Qué cámara tiene mayor score medio de congestión?"):
            st.radio(
                "Selecciona la respuesta correcta:",
                opciones_camara,
                index=opciones_camara.index(camara_mayor),
                disabled=True,
                key="pregunta_datos_3"
            )

            st.success(
                f"Respuesta correcta: {camara_mayor}. "
                f"Es la cámara con mayor score medio de congestión ({score_camara})."
            )

    # Pregunta 4: nivel de congestión más frecuente
    if "nivel_congestion" in df.columns:
        nivel_counts = df["nivel_congestion"].value_counts()
        nivel_mayor = nivel_counts.index[0]
        nivel_mayor_label = normalize_congestion_label(nivel_mayor)
        registros_nivel = int(nivel_counts.iloc[0])

        opciones_nivel = [
            normalize_congestion_label(nivel)
            for nivel in nivel_counts.index
        ]

        with st.expander("Pregunta 4: ¿Cuál es el nivel de congestión más frecuente?"):
            st.radio(
                "Selecciona la respuesta correcta:",
                opciones_nivel,
                index=opciones_nivel.index(nivel_mayor_label),
                disabled=True,
                key="pregunta_datos_4"
            )

            st.success(
                f"Respuesta correcta: {nivel_mayor_label}. "
                f"Es el nivel que más aparece en el dataset ({registros_nivel} registros)."
            )

    # Pregunta 5: laboral vs no laboral
    if "es_laboral" in df.columns and "score_congestion" in df.columns:
        laboral_df = df.copy()
        laboral_df["tipo_dia"] = safe_bool_series(laboral_df["es_laboral"]).map(
            {True: "Laboral", False: "No laboral"}
        )

        laboral_scores = (
            laboral_df.groupby("tipo_dia")["score_congestion"]
            .mean()
            .sort_values(ascending=False)
        )

        tipo_mayor = laboral_scores.index[0]
        score_tipo = round(laboral_scores.iloc[0], 2)

        opciones_laboral = ["Laboral", "No laboral"]

        with st.expander("Pregunta 5: ¿Dónde hay mayor score medio, en días laborables o no laborables?"):
            st.radio(
                "Selecciona la respuesta correcta:",
                opciones_laboral,
                index=opciones_laboral.index(tipo_mayor),
                disabled=True,
                key="pregunta_datos_5"
            )

            st.success(
                f"Respuesta correcta: {tipo_mayor}. "
                f"Según el dataset, tiene mayor score medio de congestión ({score_tipo})."
            )

    st.markdown("---")

    model, feature_columns, accuracy, importances, errors = train_random_forest(df)

    if errors:
        for error in errors:
            st.error(error)
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Modelo", "Random Forest")

        with col2:
            st.metric("Accuracy de referencia", "0.6681")

        with col3:
            st.metric("Registros usados", len(df))

        st.markdown("---")

        st.subheader("Realizar una predicción")

        camara_options = df[["id_camara"]].drop_duplicates().copy()

        if "nombre_camara" in df.columns:
            camara_names = (
                df[["id_camara", "nombre_camara"]]
                .drop_duplicates()
                .set_index("id_camara")["nombre_camara"]
                .to_dict()
            )
        else:
            camara_names = {}

        camara_options["id_camara"] = camara_options["id_camara"].astype(str)
        camara_options = camara_options.sort_values("id_camara")

        camara_labels = []
        label_to_id = {}

        for cam_id in camara_options["id_camara"]:
            nombre = camara_names.get(cam_id, "")

            if not nombre:
                try:
                    nombre = camara_names.get(int(cam_id), "")
                except ValueError:
                    nombre = ""

            label = f"{cam_id} - {nombre}" if nombre else str(cam_id)
            camara_labels.append(label)
            label_to_id[label] = cam_id

        col1, col2 = st.columns(2)

        with col1:
            selected_camera_label = st.selectbox(
                "Cámara",
                camara_labels
            )

            selected_camera = label_to_id[selected_camera_label]

            hora = st.slider(
                "Hora del día",
                min_value=0,
                max_value=23,
                value=8
            )

            mes_values = sorted(df["mes"].dropna().astype(int).unique()) if "mes" in df.columns else list(range(1, 13))

            mes = st.selectbox(
                "Mes",
                mes_values,
                index=0
            )

        with col2:
            if "dia_semana" in df.columns:
                day_values = list(df["dia_semana"].dropna().astype(str).unique())
                day_order = get_day_order()
                day_values = sorted(
                    day_values,
                    key=lambda x: day_order.index(x) if x in day_order else 99
                )
            else:
                day_values = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

            dia_semana = st.selectbox(
                "Día de la semana",
                day_values
            )

            es_laboral_text = st.selectbox(
                "¿Es día laborable?",
                ["Sí", "No"]
            )

            es_laboral = 1 if es_laboral_text == "Sí" else 0

        if st.button("Predecir nivel de congestión"):
            row = build_prediction_row(
                id_camara=selected_camera,
                hora=hora,
                dia_semana=dia_semana,
                es_laboral=es_laboral,
                mes=mes
            )

            row_encoded = encode_prediction_row(row, feature_columns)
            pred = model.predict(row_encoded)[0]

            pred_label = normalize_congestion_label(pred)

            st.markdown(
                f"""
                <div class="prediction-box">
                    <div class="prediction-title">Predicción del modelo</div>
                    <div class="prediction-value">{pred_label}</div>
                    <p>
                        Cámara: <strong>{selected_camera_label}</strong><br>
                        Hora: <strong>{hora}:00</strong><br>
                        Día: <strong>{dia_semana}</strong><br>
                        Laborable: <strong>{es_laboral_text}</strong><br>
                        Mes: <strong>{mes}</strong>
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

        st.markdown("---")

        st.subheader("Importancia de variables")

        top_importances = importances.head(15)

        fig = px.bar(
            top_importances,
            x="Importancia",
            y="Variable",
            orientation="h",
            title="Variables más importantes del Random Forest",
            color="Importancia",
            color_continuous_scale="Blues"
        )
        fig.update_layout(yaxis=dict(autorange="reversed"))
        fig = apply_chart_style(fig)
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Ver tabla completa de importancias"):
            st.dataframe(importances, use_container_width=True)


# =========================
# VALIDACIÓN
# =========================

elif section == "Validación":
    st.header("Validación del dataset limpio")

    st.markdown(
        """
        <div class="soft-card">
            <h3>Comprobaciones automáticas</h3>
            <p>
                Esta sección valida directamente el archivo <strong>dataset_final_limpio.csv</strong>,
                que es el único dataset utilizado por la aplicación.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    errores = []
    advertencias = []

    columnas_obligatorias = [
        "id_registro",
        "timestamp",
        "id_camara",
        "nombre_camara",
        "latitud",
        "longitud",
        "zona_madrid",
        "intensidad_trafico",
        "hora",
        "dia_semana",
        "es_laboral",
        "score_congestion",
        "nivel_congestion",
        "congestion"
    ]

    for col in columnas_obligatorias:
        if col not in df.columns:
            errores.append(f"Falta la columna obligatoria: {col}")

    if df.empty:
        errores.append("El dataset está vacío.")

    if "latitud" in df.columns and "longitud" in df.columns:
        coords_validas = df["latitud"].notna().all() and df["longitud"].notna().all()

        if not coords_validas:
            advertencias.append("Hay registros sin latitud o longitud.")
    else:
        coords_validas = False

    if "zona_madrid" in df.columns:
        zonas_unicas = clean_unique_count(df["zona_madrid"])

        if zonas_unicas < 2:
            advertencias.append("El dataset tiene menos de 2 zonas diferentes.")
    else:
        zonas_unicas = "N/A"

    if "id_camara" in df.columns:
        camaras_unicas = df["id_camara"].dropna().nunique()

        if camaras_unicas < 2:
            advertencias.append("El dataset tiene menos de 2 cámaras diferentes.")
    else:
        camaras_unicas = "N/A"

    completitud = round((1 - df.isna().sum().sum() / (df.shape[0] * df.shape[1])) * 100, 2)

    if errores:
        st.markdown(
            '<div class="status-warning">⚠️ Dataset con errores de validación.</div>',
            unsafe_allow_html=True
        )
    elif advertencias:
        st.markdown(
            '<div class="status-warning">⚠️ Dataset válido, pero con advertencias.</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="status-valid">✅ Dataset limpio válido para la aplicación.</div>',
            unsafe_allow_html=True
        )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Registros", len(df))

    with col2:
        st.metric("Completitud", f"{completitud}%")

    with col3:
        st.metric("Cámaras", camaras_unicas)

    with col4:
        st.metric("Zonas", zonas_unicas)

    st.markdown("---")

    st.subheader("Errores")
    if errores:
        for error in errores:
            st.error(error)
    else:
        st.success("No hay errores.")

    st.subheader("Advertencias")
    if advertencias:
        for warning in advertencias:
            st.warning(warning)
    else:
        st.success("No hay advertencias.")

    st.subheader("Valores nulos por columna")
    nulls = df.isna().sum().reset_index()
    nulls.columns = ["Columna", "Valores nulos"]
    st.dataframe(nulls, use_container_width=True)


# =========================
# DATOS
# =========================

elif section == "Datos":
    st.header("Dataset final limpio")

    st.markdown(
        """
        <div class="soft-card">
            <h3>Explorador de datos</h3>
            <p>
                Aquí puedes consultar el archivo <strong>dataset_final_limpio.csv</strong>,
                que es el único dataset utilizado por la aplicación.
                También puedes descargarlo en formato CSV.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.dataframe(df, use_container_width=True)

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Descargar CSV aquí",
        data=csv,
        file_name="dataset_final_limpio.csv",
        mime="text/csv"
    )