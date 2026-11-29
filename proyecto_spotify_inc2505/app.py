from concurrent.futures import ThreadPoolExecutor
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from scipy.stats import gaussian_kde
import streamlit as st
from src.procesamiento import (
    cargar_desde_disco,
    detectar_anomalias_tukey,
    ejecutar_inferencia,
    ejecutar_kmeans,
    limpiar_y_transformar,
    obtener_top10_cluster,
    procesar_archivos_subidos,
)

# --- CONFIGURACIÓN DE PÁGINA Y RUTAS ---
st.set_page_config(
    page_title="Databeats | Espacio Analítico de Spotify",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_DATA = os.path.join(BASE_DIR, "data")

# --- ESTILOS CSS PERSONALIZADOS (ESTÉTICA FIGMA DATABEATS / SPOTIFY) ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Fondo principal ultra oscuro */
    .stApp {
        background-color: #0B0B0B;
        color: #FFFFFF;
    }

    /* Compactar padding para caber en una sola vista sin scroll */
    .block-container {
        padding-top: 1.05rem !important;
        padding-bottom: 0.7rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 100% !important;
    }

    /* Sidebar oscuro */
    [data-testid="stSidebar"] {
        background-color: #111111;
        border-right: 1px solid #222222;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.25rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    /* Marca Databeats en Sidebar */
    .db-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 4px;
    }
    .db-logo-circle {
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background-color: #1DB954;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #000000;
        font-weight: 900;
        font-size: 16px;
        flex-shrink: 0;
    }
    .db-title {
        font-size: 23px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.5px;
    }
    .db-subtitle {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.6px;
        color: #8E8E8E;
        margin-bottom: 28px;
    }
    .sidebar-section-label {
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 1.2px;
        color: #6E6E6E;
        text-transform: uppercase;
        margin-top: 14px;
        margin-bottom: 8px;
    }

    /* Botones de navegación en Sidebar (rectángulos con esquinas redondeadas) */
    [data-testid="stSidebar"] div.stButton > button {
        width: 100%;
        justify-content: flex-start !important;
        text-align: left !important;
        border-radius: 12px !important;
        padding: 9px 14px !important;
        font-size: 13.5px !important;
        font-weight: 600 !important;
        transition: all 0.15s ease !important;
        margin-bottom: 2px !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"] {
        background-color: #171717 !important;
        color: #D4D4D4 !important;
        border: 1px solid #262626 !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover {
        background-color: #202020 !important;
        border-color: #1DB954 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background-color: #1DB954 !important;
        color: #000000 !important;
        border: 1px solid #1DB954 !important;
        font-weight: 700 !important;
    }

    /* Botones de subvista dentro del área principal (Informes) */
    div[data-testid="stHorizontalBlock"] div.stButton > button {
        border-radius: 12px !important;
        padding: 8px 18px !important;
        font-size: 13px !important;
        font-weight: 700 !important;
    }
    div[data-testid="stHorizontalBlock"] div.stButton > button[kind="primary"] {
        background-color: #1DB954 !important;
        color: #000000 !important;
        border: 1px solid #1DB954 !important;
    }
    div[data-testid="stHorizontalBlock"] div.stButton > button[kind="secondary"] {
        background-color: #161616 !important;
        color: #E0E0E0 !important;
        border: 1px solid #2A2A2A !important;
    }
    div[data-testid="stHorizontalBlock"] div.stButton > button[kind="secondary"]:hover {
        border-color: #1DB954 !important;
        color: #FFFFFF !important;
    }

    /* Tarjetas oscuras */
    .pulso-card {
        background-color: #151515;
        border: 1px solid #242424;
        border-radius: 14px;
        padding: 15px 18px;
        margin-bottom: 10px;
    }
    .kpi-card {
        background-color: #151515;
        border: 1px solid #242424;
        border-radius: 12px;
        padding: 13px 16px;
    }
    .kpi-label {
        font-size: 12px;
        color: #9A9A9A;
        font-weight: 500;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 26px;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.1;
    }
    .kpi-delta {
        font-size: 11px;
        color: #1DB954;
        font-weight: 600;
        margin-top: 4px;
    }

    /* Hero Banner del Lobby con efecto difuminado */
    .lobby-hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(125deg, rgba(29, 185, 84, 0.24) 0%, rgba(18, 38, 26, 0.85) 48%, rgba(20, 20, 20, 0.96) 100%);
        border: 1px solid rgba(29, 185, 84, 0.35);
        border-radius: 18px;
        padding: 24px 30px;
        margin-bottom: 14px;
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        box-shadow: 0 12px 36px rgba(0, 0, 0, 0.55);
    }
    .lobby-hero::before {
        content: "";
        position: absolute;
        top: -40px;
        right: -40px;
        width: 260px;
        height: 260px;
        background: radial-gradient(circle, rgba(29,185,84,0.35) 0%, rgba(29,185,84,0) 70%);
        filter: blur(22px);
        pointer-events: none;
    }
    .lobby-badge {
        display: inline-block;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: #1DB954;
        background-color: rgba(29, 185, 84, 0.14);
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .lobby-title {
        font-size: 32px;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.15;
        margin-bottom: 6px;
        letter-spacing: -0.8px;
    }
    .lobby-desc {
        font-size: 14.5px;
        color: #D0D0D0;
        max-width: 700px;
        line-height: 1.45;
    }

    /* Carrusel giratorio continuo en el Lobby */
    @keyframes girarCarrusel {
        0% { transform: translateX(0); }
        100% { transform: translateX(-50%); }
    }
    .carousel-viewport {
        overflow: hidden;
        width: 100%;
        padding: 6px 0 12px 0;
        mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
        -webkit-mask-image: linear-gradient(to right, transparent, black 3%, black 97%, transparent);
    }
    .carousel-track-anim {
        display: flex;
        gap: 14px;
        width: max-content;
        animation: girarCarrusel 34s linear infinite;
    }
    .carousel-viewport:hover .carousel-track-anim {
        animation-play-state: paused;
    }
    .carousel-card {
        width: 162px;
        background-color: #161616;
        border: 1px solid #262626;
        border-radius: 12px;
        padding: 10px;
        text-decoration: none;
        color: #FFFFFF;
        transition: transform 0.2s ease, border-color 0.2s ease;
        flex-shrink: 0;
    }
    .carousel-card:hover {
        transform: translateY(-4px);
        border-color: #1DB954;
    }
    .carousel-img {
        width: 100%;
        height: 138px;
        object-fit: cover;
        border-radius: 8px;
        margin-bottom: 8px;
    }
    .carousel-placeholder {
        width: 100%;
        height: 138px;
        border-radius: 8px;
        background: linear-gradient(135deg, #1E3226, #181818);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 34px;
        margin-bottom: 8px;
    }
    .carousel-track {
        font-size: 12.5px;
        font-weight: 700;
        color: #FFFFFF;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .carousel-artist {
        font-size: 11px;
        color: #9A9A9A;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-top: 2px;
    }

    /* Pie de página institucional en cápsula inferior derecha */
    .footer-wrapper {
        display: flex;
        justify-content: flex-end;
        margin-top: 10px;
    }
    .footer-pill {
        background-color: #161616;
        border: 1px solid #2A2A2A;
        border-radius: 10px;
        padding: 6px 16px;
        font-size: 11px;
        font-weight: 500;
        color: #FFFFFF;
        letter-spacing: 0.3px;
        display: inline-flex;
        align-items: center;
        gap: 10px;
    }
    .footer-dot {
        color: #1DB954;
        font-weight: 800;
    }

    /* Encabezados de sección */
    .section-header-title {
        font-size: 25px;
        font-weight: 800;
        color: #FFFFFF;
        margin-bottom: 0px;
        letter-spacing: -0.5px;
    }
    .section-header-sub {
        font-size: 12.5px;
        color: #8E8E8E;
        margin-bottom: 10px;
    }

    /* Mantener el sidebar siempre abierto y eliminar la franja superior vacía */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0px !important;
        min-height: 0px !important;
        pointer-events: none !important;
    }
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stSidebarCollapseButton"],
    button[kind="headerNoPadding"] {
        display: none !important;
    }
    section[data-testid="stSidebar"] {
        display: flex !important;
        visibility: visible !important;
        transform: none !important;
        width: 280px !important;
        min-width: 280px !important;
        max-width: 280px !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        width: 280px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- GESTIÓN DE SESIÓN Y PRIVACIDAD (ZERO-RETENTION) ---
if "df_usuario" not in st.session_state:
    st.session_state["df_usuario"] = None
if "info_carga" not in st.session_state:
    st.session_state["info_carga"] = None
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0
if "lobby_seed" not in st.session_state:
    st.session_state["lobby_seed"] = int(np.random.default_rng().integers(1, 100000))
if "seccion_activa" not in st.session_state:
    st.session_state["seccion_activa"] = "01 · Lobby"
if "subvista_informes" not in st.session_state:
    st.session_state["subvista_informes"] = "clusters"


@st.cache_data
def obtener_datos_base():
    return cargar_desde_disco(RUTA_DATA)


@st.cache_data(ttl=86400, show_spinner=False)
def obtener_portada_cancion(track_id, track_name, artist_name):
    """Obtiene la portada vía oEmbed de Spotify y usa iTunes Search API como respaldo."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    if pd.notna(track_id) and str(track_id).strip():
        url_oembed = f"https://open.spotify.com/oembed?url=https://open.spotify.com/track/{str(track_id).strip()}"
        try:
            resp = requests.get(url_oembed, headers=headers, timeout=3)
            if resp.status_code == 200:
                thumb = resp.json().get("thumbnail_url")
                if thumb:
                    return thumb
        except Exception:
            pass

    try:
        resp_itunes = requests.get(
            "https://itunes.apple.com/search",
            params={"term": f"{track_name} {artist_name}", "entity": "song", "limit": 1},
            headers=headers,
            timeout=3,
        )
        if resp_itunes.status_code == 200:
            resultados = resp_itunes.json().get("results", [])
            if resultados:
                artwork = resultados[0].get("artworkUrl100", "")
                if artwork:
                    return artwork.replace("100x100bb", "400x400bb")
    except Exception:
        pass

    return None


def obtener_portadas_en_lote(lista_canciones):
    """Consulta hasta 10 portadas simultáneamente en hilos paralelos para evitar bloqueos."""
    if not lista_canciones:
        return []
    with ThreadPoolExecutor(max_workers=10) as executor:
        futuros = [
            executor.submit(obtener_portada_cancion, tid, tname, aname)
            for tid, tname, aname in lista_canciones
        ]
        return [f.result() for f in futuros]


def render_footer_identidad():
    """Renderiza el pie de página en rectángulo redondeado con letras blancas separadas por puntos."""
    st.markdown(
        """
        <div class="footer-wrapper">
            <div class="footer-pill">
                <span>M.A.Diego</span>
                <span class="footer-dot">•</span>
                <span>N0.Control:23680069</span>
                <span class="footer-dot">•</span>
                <span>Proyecto Final</span>
                <span class="footer-dot">•</span>
                <span>Materia: AyED INC-2505</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def estilizar_plotly(fig, height=280):
    """Aplica el tema oscuro estilo Databeats/Spotify a las gráficas de Plotly."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#151515",
        plot_bgcolor="#151515",
        font=dict(color="#E0E0E0", family="Inter, sans-serif", size=11),
        margin=dict(t=36, b=26, l=26, r=18),
        title_font=dict(size=14, color="#FFFFFF"),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=10)),
    )
    fig.update_xaxes(gridcolor="#242424", zerolinecolor="#2E2E2E")
    fig.update_yaxes(gridcolor="#242424", zerolinecolor="#2E2E2E")
    return fig


def generar_narrativa_recomendacion(indice, nombre_segmento, fila_stats):
    """Genera una recomendación natural estilo Spotify Wrapped para el segmento seleccionado."""
    ordinales = ["primera", "segunda", "tercera", "cuarta", "quinta", "sexta"]
    ord_texto = ordinales[indice] if indice < len(ordinales) else f"#{indice + 1}"

    nombre_limpio = nombre_segmento.split(": ", 1)[-1]
    seg = fila_stats["Segundos_Promedio"]
    ret = fila_stats["Retencion_Pct"]
    bpm = fila_stats["BPM_Promedio"]
    plays = int(fila_stats["Reproducciones"])

    if "Skips" in nombre_limpio or ret < 30:
        return (
            f"⏭️ **Vaya... esta {ord_texto} recomendación es de {nombre_limpio}:** "
            f"Son esas {plays:,} reproducciones que sueles saltar en los primeros `{seg:.0f} segundos` "
            f"(apenas un `{ret:.0f}%` de retención). Te recomendamos depurarlas de tus playlists activas "
            "o escucharlas nuevamente sin adelantarlas para que estén sonando en tu Wrapped de este año."
        )
    elif "Inmersión Profunda" in nombre_limpio or ret >= 75:
        return (
            f"🔥 **Esta {ord_texto} recomendación es tu zona de {nombre_limpio}:** "
            f"Aquí se concentran tus verdaderos himnos ({plays:,} reproducciones con un `{ret:.0f}%` de retención "
            f"y `{seg:.0f} s` en promedio). ¡No las dejes sueltas! Júntalas en una playlist dedicada de favoritos "
            "para tener la banda sonora perfecta lista para liderar tu próximo Spotify Wrapped."
        )
    elif "Alta Energía" in nombre_limpio or "Tempo Acelerado" in nombre_limpio:
        return (
            f"⚡ **Tu {ord_texto} recomendación apunta hacia {nombre_limpio}:** "
            f"Agrupa canciones con un pulso acelerado de `{bpm:.0f} BPM` y `{ret:.0f}%` de retención. "
            "Son ideales para armar una playlist de entrenamiento, carretera o momentos donde necesites subir el ánimo al instante."
        )
    elif "Chill" in nombre_limpio:
        return (
            f"🌙 **Esta {ord_texto} recomendación es tu refugio de {nombre_limpio}:** "
            f"Reúne pistas suaves y relajadas (`{bpm:.0f} BPM`) que acompañan tus ratos de descanso o lectura con un `{ret:.0f}%` de retención. "
            "Te sugerimos agruparlas en una lista nocturna para desconectar al final del día."
        )
    else:
        return (
            f"🎧 **Esta {ord_texto} recomendación corresponde a tu {nombre_limpio}:** "
            f"Con `{plays:,} reproducciones`, `{bpm:.0f} BPM` y una retención intermedia del `{ret:.0f}%`, "
            "son canciones que disfrutas en rotación diaria sin cansarte. Mantenlas en tus mezclas cotidianas para equilibrar tus descubrimientos."
        )


def crear_diagrama_asimetria(serie):
    """Genera el diagrama dinámico de 3 paneles (Moda, Mediana 50/50 y Media)."""
    datos = serie.dropna().values
    if len(datos) < 5:
        return None

    limite_x = np.percentile(datos, 99)
    datos_vis = datos[datos <= limite_x]
    if len(datos_vis) < 5:
        return None

    kde = gaussian_kde(datos_vis, bw_method=0.25)
    x_grid = np.linspace(0, limite_x, 260)
    y_grid = kde(x_grid)
    y_max = float(np.max(y_grid))

    moda_val = float(x_grid[int(np.argmax(y_grid))])
    mediana_val = float(np.median(datos))
    media_val = float(np.mean(datos))

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        subplot_titles=(
            f"1. Moda ({moda_val:.1f} s): Pico de frecuencia",
            f"2. Mediana ({mediana_val:.1f} s): División exacta 50% / 50%",
            f"3. Media ({media_val:.1f} s): Centro de gravedad (arrastrada)",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=x_grid, y=y_grid, mode="lines", fill="tozeroy",
            fillcolor="rgba(160, 160, 160, 0.30)", line=dict(color="#E0E0E0", width=1.8),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig.add_shape(type="line", x0=moda_val, x1=moda_val, y0=0, y1=y_max, line=dict(color="#FF4B4B", width=3), row=1, col=1)
    fig.add_shape(
        type="line",
        x0=max(0, moda_val - limite_x * 0.08),
        x1=min(limite_x, moda_val + limite_x * 0.08),
        y0=y_max, y1=y_max,
        line=dict(color="#FFA500", width=3),
        row=1, col=1,
    )

    mask_izq = x_grid <= mediana_val
    mask_der = x_grid >= mediana_val
    fig.add_trace(
        go.Scatter(
            x=x_grid[mask_izq], y=y_grid[mask_izq], mode="lines", fill="tozeroy",
            fillcolor="rgba(212, 225, 87, 0.50)", line=dict(color="#E0E0E0", width=1.5),
            showlegend=False,
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_grid[mask_der], y=y_grid[mask_der], mode="lines", fill="tozeroy",
            fillcolor="rgba(29, 185, 84, 0.35)", line=dict(color="#E0E0E0", width=1.5),
            showlegend=False,
        ),
        row=2, col=1,
    )
    fig.add_shape(
        type="line", x0=mediana_val, x1=mediana_val, y0=0, y1=float(kde([mediana_val])[0]),
        line=dict(color="#1DB954", width=3), row=2, col=1,
    )
    fig.add_annotation(x=mediana_val * 0.5, y=y_max * 0.3, text="<b>50%</b>", showarrow=False, font=dict(size=12, color="white"), row=2, col=1)
    fig.add_annotation(x=mediana_val + (limite_x - mediana_val) * 0.25, y=y_max * 0.25, text="<b>50%</b>", showarrow=False, font=dict(size=12, color="white"), row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=x_grid, y=y_grid, mode="lines", fill="tozeroy",
            fillcolor="rgba(160, 160, 160, 0.30)", line=dict(color="#E0E0E0", width=1.8),
            showlegend=False,
        ),
        row=3, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[media_val], y=[-y_max * 0.1], mode="markers+text",
            marker=dict(symbol="triangle-up", size=14, color="#2979FF"),
            text=[f"▲ Media ({media_val:.1f} s)"], textposition="bottom center",
            textfont=dict(color="#82B1FF", size=11), showlegend=False,
        ),
        row=3, col=1,
    )

    for r in [1, 2, 3]:
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=True, zerolinecolor="#333333", range=[-y_max * 0.32 if r == 3 else 0, y_max * 1.2], row=r, col=1)
        fig.update_xaxes(showgrid=False, row=r, col=1)

    fig.update_xaxes(title_text="Segundos reproducidos", row=3, col=1)
    fig.update_layout(
        height=385,
        paper_bgcolor="#151515",
        plot_bgcolor="#151515",
        font=dict(color="#E0E0E0", size=11),
        margin=dict(t=32, b=32, l=16, r=16),
    )
    return fig


# =========================================================
# BARRA LATERAL IZQUIERDA (BOTONES CON ESQUINAS REDONDEADAS)
# =========================================================
with st.sidebar:
    st.markdown(
        """
        <div class="db-brand">
            <div class="db-logo-circle">ılı</div>
            <div class="db-title">Databeats</div>
        </div>
        <div class="db-subtitle">Espacio Analítico de Spotify</div>
        """,
        unsafe_allow_html=True,
    )

    botones_menu = [
        ("01 · Lobby", "🏠  Lobby"),
        ("02 · Resumen general", "📊  Resumen general"),
        ("03 · Audiencia", "👥  Audiencia"),
        ("04 · Explorador de datos", "🎛️  Explorador de datos"),
        ("05 · Correlaciones", "📈  Correlaciones"),
        ("06 · Informes", "📑  Informes"),
    ]

    for clave_sec, texto_btn in botones_menu:
        es_activa = st.session_state["seccion_activa"] == clave_sec
        if st.button(
            texto_btn,
            key=f"nav_{clave_sec}",
            type="primary" if es_activa else "secondary",
            use_container_width=True,
        ):
            st.session_state["seccion_activa"] = clave_sec
            st.rerun()

    st.markdown('<div class="sidebar-section-label">PRIVACIDAD Y FUENTE DE DATOS</div>', unsafe_allow_html=True)
    with st.expander("📂 Subir historial (.zip / .json)", expanded=False):
        st.caption("Procesamiento 100% en memoria RAM (Zero-Retention).")
        archivos_subidos = st.file_uploader(
            "Archivos de Spotify:",
            type=["zip", "json"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"uploader_{st.session_state['uploader_key']}",
        )
        c_b1, c_b2 = st.columns(2)
        btn_cargar = c_b1.button("🚀 Procesar", use_container_width=True)
        btn_eliminar = c_b2.button(
            "🗑️ Borrar",
            use_container_width=True,
            disabled=(st.session_state["df_usuario"] is None),
        )

        if btn_cargar:
            if archivos_subidos:
                with st.spinner("Procesando en RAM..."):
                    try:
                        df_proc, aceptados, ignorados = procesar_archivos_subidos(
                            archivos_subidos, RUTA_DATA
                        )
                        st.session_state["df_usuario"] = df_proc
                        st.session_state["info_carga"] = {
                            "aceptados": aceptados,
                            "ignorados": ignorados,
                        }
                        st.session_state["lobby_seed"] = int(np.random.default_rng().integers(1, 100000))
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
            else:
                st.warning("Selecciona un .zip o .json.")

        if btn_eliminar:
            st.session_state["df_usuario"] = None
            st.session_state["info_carga"] = None
            st.session_state["uploader_key"] += 1
            st.session_state["lobby_seed"] = int(np.random.default_rng().integers(1, 100000))
            st.rerun()

    st.markdown('<div class="sidebar-section-label">PARÁMETROS ESTADÍSTICOS</div>', unsafe_allow_html=True)
    k_clusters = st.slider(
        "Número de clústeres (k):",
        min_value=2,
        max_value=6,
        value=3,
    )

seccion = st.session_state["seccion_activa"]

# --- CARGA Y PREPARACIÓN DE DATOS ---
if st.session_state["df_usuario"] is not None:
    df_crudo = st.session_state["df_usuario"]
    modo_activo = "Datos Personales en RAM"
else:
    try:
        df_crudo = obtener_datos_base()
        modo_activo = "Catálogo Demo (Maharshi Pandya)"
    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        st.stop()

df_limpio, (lim_inf, lim_sup) = limpiar_y_transformar(
    df_crudo, aplicar_capping=True, factor_iqr=1.5
)

# =========================================================
# SECCIÓN 01 · LOBBY (BIENVENIDA + CARRUSEL GIRATORIO EN PARALELO)
# =========================================================
if seccion == "01 · Lobby":
    st.markdown(
        """
        <div class="lobby-hero">
            <div class="lobby-badge">DATABEATS EXPERIENCE</div>
            <div class="lobby-title">¿Qué tanto te conoces?<br>Descubre el impacto de tus canciones en tu día a día.</div>
            <div class="lobby-desc">
                Explora la huella sonora detrás de cada reproducción: identifica qué canciones acompañan tus mañanas,
                cuáles dominan tus noches y descubre tu propio perfil musical sin comprometer tu privacidad.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("#### 🎵 Selección aleatoria de tu universo musical")
    df_validas = df_crudo.copy()
    t_clean = df_validas["trackName"].fillna("").astype(str).str.strip().str.lower()
    a_clean = df_validas["artistName"].fillna("").astype(str).str.strip().str.lower()
    df_validas = df_validas[
        ~t_clean.isin(["", "unknown track", "unknown", "nan", "none"])
        & ~a_clean.isin(["", "unknown artist", "unknown", "nan", "none"])
    ]

    canciones_unicas = df_validas.drop_duplicates(subset=["trackName", "artistName"])
    muestra_lobby = canciones_unicas.sample(
        min(10, len(canciones_unicas)),
        random_state=st.session_state["lobby_seed"],
    )

    lote_lobby = [
        (
            row["track_id"] if "track_id" in row else None,
            str(row["trackName"]),
            str(row["artistName"]),
        )
        for _, row in muestra_lobby.iterrows()
    ]
    portadas_lobby = obtener_portadas_en_lote(lote_lobby)

    items_html = []
    for (_, row), portada in zip(muestra_lobby.iterrows(), portadas_lobby):
        tid = row["track_id"] if "track_id" in row else None
        tname = str(row["trackName"])
        aname = str(row["artistName"])

        if pd.notna(tid) and str(tid).strip():
            href = f"https://open.spotify.com/track/{str(tid).strip()}"
        else:
            q = f"{tname} {aname}".replace(" ", "%20")
            href = f"https://open.spotify.com/search/{q}"

        img_tag = (
            f'<img src="{portada}" class="carousel-img" />'
            if portada
            else '<div class="carousel-placeholder">🎵</div>'
        )
        items_html.append(
            f'<a href="{href}" target="_blank" class="carousel-card">'
            f"{img_tag}"
            f'<div class="carousel-track">{tname}</div>'
            f'<div class="carousel-artist">{aname}</div>'
            f"</a>"
        )

    pista_continua = "".join(items_html * 2)
    st.markdown(
        f'<div class="carousel-viewport"><div class="carousel-track-anim">{pista_continua}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Hecho para tu exploración")
    c_l1, c_l2, c_l3 = st.columns(3)
    with c_l1:
        st.markdown(
            """
            <div class="pulso-card">
                <div style="color:#1DB954;font-weight:800;font-size:16px;margin-bottom:3px;">01 · Panorama</div>
                <div style="font-weight:700;font-size:14.5px;">Resumen general</div>
                <div style="color:#9A9A9A;font-size:12px;">Tus métricas clave de escucha y retención en una vista.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_l2:
        st.markdown(
            """
            <div class="pulso-card">
                <div style="color:#7E57C2;font-weight:800;font-size:16px;margin-bottom:3px;">02 · Ritmo Horario</div>
                <div style="font-weight:700;font-size:14.5px;">Conoce tu audiencia interna</div>
                <div style="color:#9A9A9A;font-size:12px;">Compara cómo cambian tus hábitos entre el día y la noche.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_l3:
        st.markdown(
            """
            <div class="pulso-card">
                <div style="color:#FFA726;font-weight:800;font-size:16px;margin-bottom:3px;">03 · Perfiles</div>
                <div style="font-weight:700;font-size:14.5px;">Informes y recomendaciones</div>
                <div style="color:#9A9A9A;font-size:12px;">Descubre tus segmentos musicales y tu Top 10 por perfil.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# =========================================================
# SECCIÓN 02 · RESUMEN GENERAL
# =========================================================
elif seccion == "02 · Resumen general":
    st.markdown(
        f'<div class="section-header-title">Resumen general</div>'
        f'<div class="section-header-sub">Una visión completa de tus hábitos de reproducción · Fuente activa: {modo_activo}</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Reproducciones analizadas</div>'
        f'<div class="kpi-value">{len(df_limpio):,}</div><div class="kpi-delta">● 100% procesado en RAM</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Canciones únicas</div>'
        f'<div class="kpi-value">{df_limpio["trackName"].nunique():,}</div><div class="kpi-delta">● Catálogo enriquecido</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Tiempo promedio limpio</div>'
        f'<div class="kpi-value">{df_limpio["segundos_limpios"].mean():.1f} s</div><div class="kpi-delta">● Acotado con IQR</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Retención promedio</div>'
        f'<div class="kpi-value">{df_limpio["pct_retencion"].mean():.1f} %</div><div class="kpi-delta">● Proporción escuchada</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    col_r1, col_r2 = st.columns([1.45, 1])
    with col_r1:
        fig_hist = px.histogram(
            df_crudo,
            x="segundos_reproducidos",
            color="turno",
            nbins=35,
            barmode="overlay",
            color_discrete_map={
                "Día (06:00 - 18:59)": "#1DB954",
                "Noche (19:00 - 05:59)": "#7E57C2",
            },
            title="Distribución de tiempo reproducido por franja horaria",
            labels={"segundos_reproducidos": "Segundos reproducidos", "turno": "Turno"},
        )
        st.plotly_chart(estilizar_plotly(fig_hist, height=280), use_container_width=True)

    with col_r2:
        st.markdown(
            """
            <div class="pulso-card" style="height:280px;">
                <div style="font-weight:700;font-size:15px;color:#1DB954;margin-bottom:8px;">¿Qué hace esta sección?</div>
                <div style="font-size:12.5px;color:#CCCCCC;line-height:1.45;margin-bottom:10px;">
                    Sintetiza el volumen global de tu historial musical y muestra cuánto tiempo retienes cada pista antes de cambiarla, bajo un protocolo estricto de privacidad <b>Zero-Retention</b>.
                </div>
                <div style="font-weight:700;font-size:13px;color:#FFFFFF;margin-bottom:4px;">Cómo interpretar los resultados:</div>
                <ul style="font-size:12px;color:#B0B0B0;padding-left:18px;margin:0;line-height:1.45;">
                    <li><b>Picos cercanos a 0 s:</b> Representan <i>skips</i> o exploración rápida.</li>
                    <li><b>Retención &gt; 80%:</b> Pistas escuchadas prácticamente completas.</li>
                    <li><b>Comparativa Día vs. Noche:</b> Muestra en qué horario concentras mayor actividad.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer_identidad()

# =========================================================
# SECCIÓN 03 · AUDIENCIA (DÍA VS. NOCHE Y PRUEBA t)
# =========================================================
elif seccion == "03 · Audiencia":
    st.markdown(
        '<div class="section-header-title">Audiencia y Hábitos Horarios</div>'
        '<div class="section-header-sub">Comparación inferencial entre tu escucha diurna y nocturna (Prueba t de Student)</div>',
        unsafe_allow_html=True,
    )

    vista_u3 = st.radio(
        "Franja horaria:",
        options=["🌐 Ambos Turnos", "☀️ Día (06:00 - 18:59)", "🌙 Noche (19:00 - 05:59)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if vista_u3.startswith("☀️"):
        df_aud = df_crudo[df_crudo["turno"] == "Día (06:00 - 18:59)"]
        color_aud = {"Día (06:00 - 18:59)": "#1DB954"}
    elif vista_u3.startswith("🌙"):
        df_aud = df_crudo[df_crudo["turno"] == "Noche (19:00 - 05:59)"]
        color_aud = {"Noche (19:00 - 05:59)": "#7E57C2"}
    else:
        df_aud = df_crudo
        color_aud = {
            "Día (06:00 - 18:59)": "#1DB954",
            "Noche (19:00 - 05:59)": "#7E57C2",
        }

    inf = ejecutar_inferencia(df_limpio)

    col_a1, col_a2 = st.columns([1.2, 1])
    with col_a1:
        fig_box = px.box(
            df_aud,
            x="turno",
            y="segundos_reproducidos",
            color="turno",
            color_discrete_map=color_aud,
            title="Dispersión de tiempo escuchado por turno",
            labels={"segundos_reproducidos": "Segundos reproducidos", "turno": ""},
        )
        st.plotly_chart(estilizar_plotly(fig_box, height=295), use_container_width=True)

    with col_a2:
        decision_h0 = (
            "Se rechaza H₀: existe diferencia real entre día y noche."
            if inf["p_val_t"] < 0.05
            else "No se rechaza H₀: el tiempo promedio es estadísticamente similar."
        )
        st.markdown(
            f"""
            <div class="pulso-card" style="height:295px;">
                <div style="font-weight:700;font-size:15px;color:#1DB954;margin-bottom:6px;">Prueba t de Student (Día vs. Noche)</div>
                <div style="font-size:12px;color:#CCCCCC;margin-bottom:8px;">
                    Evalúa si la diferencia entre tu promedio diurno (<b>{inf['media_dia']:.1f} s</b>) y nocturno (<b>{inf['media_noche']:.1f} s</b>) es estadísticamente significativa.
                </div>
                <div style="background:#1E1E1E;padding:8px 12px;border-radius:8px;font-size:12px;margin-bottom:8px;">
                    <b>Estadístico t:</b> <code>{inf['t_stat']:.3f}</code> &nbsp;|&nbsp; <b>Valor p:</b> <code>{inf['p_val_t']:.4e}</code><br>
                    <b>IC 95% diferencia:</b> <code>[{inf['ic_95'][0]:.2f}, {inf['ic_95'][1]:.2f}] s</code>
                </div>
                <div style="font-weight:700;font-size:12.5px;color:#FFFFFF;margin-bottom:3px;">Cómo interpretar:</div>
                <ul style="font-size:11.5px;color:#B0B0B0;padding-left:16px;margin:0;line-height:1.4;">
                    <li><b>Si p &lt; 0.05:</b> El horario influye significativamente en cuánto tiempo escuchas cada canción.</li>
                    <li><b>Resultado actual:</b> {decision_h0}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer_identidad()

# =========================================================
# SECCIÓN 04 · EXPLORADOR DE DATOS (TUKEY, ASIMETRÍA Y LIMPIEZA)
# =========================================================
elif seccion == "04 · Explorador de datos":
    st.markdown(
        '<div class="section-header-title">Explorador de datos</div>'
        '<div class="section-header-sub">Detección de anomalías de Tukey, asimetría y transformación Antes vs. Después</div>',
        unsafe_allow_html=True,
    )

    tukey_info = detectar_anomalias_tukey(df_crudo["segundos_reproducidos"])
    cols_acusticas = ["tempo", "energy", "danceability", "duracion_cancion_seg"]
    nulos_antes = int(df_crudo[cols_acusticas].isna().sum().sum())

    col_e1, col_e2 = st.columns([0.95, 1.45])
    with col_e1:
        st.markdown(
            f"""
            <div class="pulso-card">
                <div style="font-weight:700;font-size:14px;color:#1DB954;margin-bottom:6px;">¿Qué hace esta sección?</div>
                <div style="font-size:12px;color:#CCCCCC;line-height:1.4;margin-bottom:10px;">
                    Detecta valores extremos con la regla de Tukey (<code>Q3 + 1.5·IQR = {tukey_info['lim_sup']:.1f} s</code>), acota picos mediante <b>Winsorización</b> e imputa <code>{nulos_antes:,}</code> nulos acústicos con la mediana.
                </div>
                <div style="font-weight:700;font-size:13px;color:#FFFFFF;margin-bottom:4px;">Cómo interpretar:</div>
                <ul style="font-size:11.5px;color:#B0B0B0;padding-left:16px;margin:0;line-height:1.4;">
                    <li><b>Moda &lt; Mediana &lt; Media:</b> Confirma asimetría positiva por <i>skips</i>.</li>
                    <li><b>Capping IQR:</b> Recorta extremos (<code>{tukey_info['total_outliers']}</code> outliers) sin borrar filas.</li>
                    <li><b>Escalado Z-Score:</b> Iguala escalas (μ=0, σ=1) para K-Means.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        comp_df = pd.DataFrame(
            {
                "Métrica": ["Media (s)", "Mediana (s)", "Desv. Est. (s)", "Nulos acústicos"],
                "Antes": [
                    round(df_crudo["segundos_reproducidos"].mean(), 1),
                    round(df_crudo["segundos_reproducidos"].median(), 1),
                    round(df_crudo["segundos_reproducidos"].std(), 1),
                    nulos_antes,
                ],
                "Después": [
                    round(df_limpio["segundos_limpios"].mean(), 1),
                    round(df_limpio["segundos_limpios"].median(), 1),
                    round(df_limpio["segundos_limpios"].std(), 1),
                    0,
                ],
            }
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True, height=170)

    with col_e2:
        vista_exp = st.radio(
            "Visualización:",
            options=[
                "📐 Asimetría (Moda / Mediana / Media)",
                "✂️ Winsorización (Antes vs. Después)",
                "⚖️ Escalado Z-Score",
            ],
            horizontal=True,
            label_visibility="collapsed",
        )

        if vista_exp.startswith("📐"):
            fig_asim = crear_diagrama_asimetria(df_crudo["segundos_reproducidos"])
            if fig_asim is not None:
                st.plotly_chart(fig_asim, use_container_width=True)
        elif vista_exp.startswith("✂️"):
            lim_vis = max(lim_sup * 1.35, df_crudo["segundos_reproducidos"].quantile(0.99))
            df_dist = pd.DataFrame(
                {
                    "Estado": (["Antes (Crudo)"] * len(df_crudo)) + (["Después (Capping)"] * len(df_limpio)),
                    "Segundos": pd.concat(
                        [df_crudo["segundos_reproducidos"].clip(upper=lim_vis), df_limpio["segundos_limpios"]],
                        ignore_index=True,
                    ),
                }
            )
            fig_w = px.histogram(
                df_dist, x="Segundos", color="Estado", nbins=40, barmode="overlay", opacity=0.65,
                color_discrete_map={"Antes (Crudo)": "#8E8E8E", "Después (Capping)": "#1DB954"},
                title="Recorte de cola derecha mediante Capping IQR",
            )
            fig_w.add_vline(x=lim_sup, line_dash="dash", line_color="#FF5252")
            st.plotly_chart(estilizar_plotly(fig_w, height=385), use_container_width=True)
        else:
            vars_r = ["segundos_limpios", "tempo", "energy", "danceability"]
            vars_z = ["segundos_limpios_z", "tempo_z", "energy_z", "danceability_z"]
            nombres_v = ["Segundos", "Tempo", "Energy", "Danceability"]
            muestra_z = df_limpio.sample(min(600, len(df_limpio)), random_state=42)
            rows_z = []
            for cr, cz, nv in zip(vars_r, vars_z, nombres_v):
                for v in muestra_z[cr]:
                    rows_z.append({"Etapa": "Sin Escalar", "Variable": nv, "Valor": v})
                for v in muestra_z[cz]:
                    rows_z.append({"Etapa": "Z-Score (μ=0, σ=1)", "Variable": nv, "Valor": v})
            fig_z = px.box(
                pd.DataFrame(rows_z), x="Variable", y="Valor", color="Etapa",
                color_discrete_map={"Sin Escalar": "#EF5350", "Z-Score (μ=0, σ=1)": "#1DB954"},
                title="Homogeneización de escalas antes de K-Means",
            )
            st.plotly_chart(estilizar_plotly(fig_z, height=385), use_container_width=True)

    render_footer_identidad()

# =========================================================
# SECCIÓN 05 · CORRELACIONES (REGRESIÓN LINEAL SIMPLE)
# =========================================================
elif seccion == "05 · Correlaciones":
    st.markdown(
        '<div class="section-header-title">Correlaciones</div>'
        '<div class="section-header-sub">Descubre cómo se conecta la duración de una canción con el tiempo que la escuchas</div>',
        unsafe_allow_html=True,
    )

    inf = ejecutar_inferencia(df_limpio)
    intensidad = (
        "Positiva fuerte"
        if inf["r_pearson"] >= 0.6
        else ("Positiva moderada" if inf["r_pearson"] >= 0.3 else "Débil")
    )

    col_c1, col_c2 = st.columns([1.55, 1])
    with col_c1:
        muestra_reg = df_limpio.sample(min(900, len(df_limpio)), random_state=42)
        fig_reg = px.scatter(
            muestra_reg,
            x="duracion_cancion_seg",
            y="segundos_limpios",
            trendline="ols",
            opacity=0.55,
            color_discrete_sequence=["#1DB954"],
            title="Más duración, ¿más tiempo de escucha? (Ajuste Lineal OLS)",
            labels={
                "duracion_cancion_seg": "Duración total de la pista (s)",
                "segundos_limpios": "Tiempo reproducido (s)",
            },
        )
        fig_reg.update_traces(line=dict(color="#FFFFFF", dash="dash"))
        st.plotly_chart(estilizar_plotly(fig_reg, height=340), use_container_width=True)

    with col_c2:
        st.markdown(
            f"""
            <div class="pulso-card" style="height:340px;">
                <div style="font-size:11px;font-weight:700;color:#8E8E8E;letter-spacing:1px;">CORRELACIÓN DE PEARSON (r)</div>
                <div style="display:flex;align-items:center;gap:12px;margin:4px 0 10px 0;">
                    <span style="font-size:38px;font-weight:800;color:#1DB954;">{inf['r_pearson']:.2f}</span>
                    <span style="background:rgba(29,185,84,0.16);color:#1DB954;padding:4px 10px;border-radius:999px;font-size:11px;font-weight:700;">↗ {intensidad}</span>
                </div>
                <div style="font-size:12px;color:#CCCCCC;line-height:1.5;margin-bottom:10px;">
                    <b>Coeficiente R²:</b> <code>{inf['r_squared']:.3f}</code> &nbsp;|&nbsp; <b>Valor p:</b> <code>{inf['p_val_reg']:.2e}</code><br>
                    <b>Ecuación:</b> <code>ŷ = {inf['intercept']:.1f} + {inf['slope']:.3f}x</code>
                </div>
                <div style="background:#14241A;border:1px solid #1DB95444;border-radius:10px;padding:10px 12px;">
                    <div style="font-weight:700;font-size:12.5px;color:#FFFFFF;margin-bottom:4px;">Del dato a la decisión:</div>
                    <ul style="font-size:11.5px;color:#C8E6C9;padding-left:16px;margin:0;line-height:1.4;">
                        <li>El modelo explica el <b>{inf['r_squared']*100:.1f}%</b> de la variabilidad observada.</li>
                        <li><b>Recuerda:</b> Correlación no implica causalidad; influyen el contexto de actividad y listas continuas.</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_footer_identidad()

# =========================================================
# SECCIÓN 06 · INFORMES (2 BOTONES REDONDEADOS + CARGA PARALELA)
# =========================================================
elif seccion == "06 · Informes":
    st.markdown(
        f'<div class="section-header-title">Informes y Segmentación</div>'
        f'<div class="section-header-sub">Perfiles musicales detectados con K-Means (k = {k_clusters})</div>',
        unsafe_allow_html=True,
    )

    b_inf1, b_inf2, _ = st.columns([1.15, 1.05, 2.2])
    with b_inf1:
        if st.button(
            "📊 Clústeres y Silueta",
            key="btn_inf_clusters",
            type="primary" if st.session_state["subvista_informes"] == "clusters" else "secondary",
            use_container_width=True,
        ):
            st.session_state["subvista_informes"] = "clusters"
            st.rerun()
    with b_inf2:
        if st.button(
            "✨ Conocer más",
            key="btn_inf_conocer",
            type="primary" if st.session_state["subvista_informes"] == "conocer_mas" else "secondary",
            use_container_width=True,
        ):
            st.session_state["subvista_informes"] = "conocer_mas"
            st.rerun()

    df_seg, df_sil = ejecutar_kmeans(df_limpio, k_seleccionado=k_clusters)
    resumen_seg = (
        df_seg.groupby("segmento_musical")
        .agg(
            Reproducciones=("trackName", "count"),
            Segundos_Promedio=("segundos_limpios", "mean"),
            Retencion_Pct=("pct_retencion", "mean"),
            BPM_Promedio=("tempo", "mean"),
            Energia_Promedio=("energy", "mean"),
        )
        .round(2)
        .reset_index()
        .sort_values("segmento_musical")
        .reset_index(drop=True)
    )

    if st.session_state["subvista_informes"] == "clusters":
        c_i1, c_i2 = st.columns([0.9, 1.3])
        with c_i1:
            fig_sil = px.line(
                df_sil, x="k", y="silueta", markers=True,
                color_discrete_sequence=["#1DB954"],
                title="Coeficiente de Silueta por k",
                labels={"k": "Clústeres (k)", "silueta": "Silueta"},
            )
            fig_sil.add_vline(x=k_clusters, line_dash="dash", line_color="#FFFFFF")
            st.plotly_chart(estilizar_plotly(fig_sil, height=195), use_container_width=True)

            mejor_k = int(df_sil.loc[df_sil["silueta"].idxmax(), "k"])
            mejor_sil = float(df_sil["silueta"].max())
            st.markdown(
                f"""
                <div class="pulso-card" style="padding:11px 14px;margin-bottom:8px;">
                    <div style="font-weight:700;font-size:13px;color:#1DB954;margin-bottom:3px;">Interpretación de la segmentación:</div>
                    <ul style="font-size:11.5px;color:#CCCCCC;padding-left:16px;margin:0;line-height:1.4;">
                        <li><b>Coeficiente de Silueta:</b> Mide qué tan bien separados están los grupos; el valor óptimo sugerido es <b>k = {mejor_k}</b> (<code>{mejor_sil:.2f}</code>).</li>
                        <li><b>Mapa K-Means:</b> Agrupa tus canciones según su duración escuchada, ritmo (BPM) y energía acústica.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with c_i2:
            muestra_km = df_seg.sample(min(1000, len(df_seg)), random_state=42)
            fig_km = px.scatter(
                muestra_km, x="tempo", y="segundos_limpios", color="segmento_musical",
                opacity=0.65,
                title=f"Mapa de Segmentos Musicales (k = {k_clusters})",
                labels={"tempo": "Tempo (BPM)", "segundos_limpios": "Segundos", "segmento_musical": "Segmento"},
            )
            st.plotly_chart(estilizar_plotly(fig_km, height=345), use_container_width=True)

    else:
        segmentos_disp = resumen_seg["segmento_musical"].tolist()
        seg_elegido = st.selectbox(
            "Selecciona el segmento a explorar:",
            options=segmentos_disp,
            label_visibility="collapsed",
        )

        idx_seg = segmentos_disp.index(seg_elegido)
        fila_sel = resumen_seg.iloc[idx_seg]
        texto_rec = generar_narrativa_recomendacion(idx_seg, seg_elegido, fila_sel)
        st.markdown(
            f'<div class="pulso-card" style="padding:10px 15px;margin-bottom:8px;font-size:12.5px;line-height:1.4;border-color:#1DB95455;">{texto_rec}</div>',
            unsafe_allow_html=True,
        )

        top10_df = obtener_top10_cluster(df_seg, seg_elegido)
        if top10_df.empty:
            st.info("No hay suficientes canciones reconocidas en este segmento.")
        else:
            lote_top10 = [
                (row["track_id"], row["trackName"], row["artistName"])
                for _, row in top10_df.iterrows()
            ]
            top10_df = top10_df.copy()
            top10_df["portada_url"] = obtener_portadas_en_lote(lote_top10)

            filas = [top10_df.iloc[:5], top10_df.iloc[5:10]]
            for fila_df in filas:
                if fila_df.empty:
                    continue
                cols = st.columns(5)
                for idx, (_, row) in enumerate(fila_df.iterrows()):
                    with cols[idx]:
                        portada_url = row["portada_url"]
                        if pd.notna(row["track_id"]) and str(row["track_id"]).strip():
                            href = f"https://open.spotify.com/track/{row['track_id']}"
                            btn_txt = "Abrir en Spotify"
                        else:
                            q = f"{row['trackName']} {row['artistName']}".replace(" ", "%20")
                            href = f"https://open.spotify.com/search/{q}"
                            btn_txt = "Buscar en Spotify"

                        img_html = (
                            f'<img src="{portada_url}" style="width:100%;height:78px;object-fit:cover;border-radius:7px;margin-bottom:4px;" />'
                            if portada_url
                            else '<div style="width:100%;height:78px;background:#1E3226;border-radius:7px;display:flex;align-items:center;justify-content:center;font-size:24px;margin-bottom:4px;">🎵</div>'
                        )
                        st.markdown(
                            f"""
                            <div style="background:#161616;border:1px solid #262626;border-radius:10px;padding:7px;margin-bottom:4px;">
                                {img_html}
                                <div style="font-size:11.5px;font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{row['trackName']}</div>
                                <div style="font-size:10px;color:#9A9A9A;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{row['artistName']}</div>
                                <div style="font-size:10px;color:#1DB954;margin:2px 0;">🔁 {int(row['reproducciones'])} plays · 🎯 {row['retencion_pct']:.0f}%</div>
                                <a href="{href}" target="_blank" style="display:block;text-align:center;background:#1DB954;color:#000;font-weight:700;font-size:10.5px;padding:3px 0;border-radius:6px;text-decoration:none;">{btn_txt}</a>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    render_footer_identidad()
