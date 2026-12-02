import gc
import inspect
import os
from html import escape as esc

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde
import streamlit as st

from src.estilos import COLOR, FUENTE_TEXTO, MARCA_SVG, PALETA_SEGMENTOS, css, ico, minificar
from src.portadas import GestorPortadas
from src.procesamiento import (
    PipelineAnalitico,
    cargar_desde_disco,
    detectar_anomalias_tukey,
    obtener_top10_cluster,
    procesar_archivos_subidos,
)

# --- CONFIGURACIÓN DE PÁGINA Y RUTAS ---
st.set_page_config(
    page_title="Databeats | Espacio Analítico de Spotify",
    page_icon=":material/graphic_eq:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUTA_DATA = os.path.join(BASE_DIR, "data")

COLOR_TURNO = {
    "Día (06:00 - 18:59)": COLOR["mandarina"],
    "Noche (19:00 - 05:59)": COLOR["violeta"],
}


def html(contenido):
    """Escribe HTML compacto (sin líneas vacías que Markdown interpretaría como código)."""
    st.markdown(minificar(contenido), unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def css_listo():
    return minificar(css())


st.markdown(css_listo(), unsafe_allow_html=True)


def _desactivar_traduccion_automatica():
    """
    Streamlit declara su página como inglés (lang="en"), así que Chrome ofrece traducirla. El traductor
    reescribe el DOM y React falla con "NotFoundError: removeChild". Se marca la página como español y no traducible.
    """
    if st.session_state.get("_notranslate"):
        return
    st.session_state["_notranslate"] = True
    try:
        import streamlit.components.v1 as components

        with st.container(key="nt"):
            components.html(
                """<script>
                const d = window.parent.document;
                d.documentElement.lang = "es";
                d.documentElement.setAttribute("translate", "no");
                d.body.classList.add("notranslate");
                if (!d.querySelector('meta[name="google"]')) {
                    const m = d.createElement("meta"); m.name = "google"; m.content = "notranslate"; d.head.appendChild(m);
                }
                </script>""",
                height=0,
            )
    except Exception:
        pass


_desactivar_traduccion_automatica()

# --- GESTIÓN DE SESIÓN Y PRIVACIDAD (ZERO-RETENTION) ---
_ESTADO_INICIAL = {
    "df_usuario": None,
    "pipeline_usuario": None,
    "info_carga": None,
    "carga_id": 0,
    "uploader_key": 0,
    "seccion_activa": "01 · Lobby",
    "subvista_informes": "clusters",
}
for _clave, _valor in _ESTADO_INICIAL.items():
    if _clave not in st.session_state:
        st.session_state[_clave] = _valor
if "lobby_seed" not in st.session_state:
    st.session_state["lobby_seed"] = int(np.random.default_rng().integers(1, 100000))


@st.cache_resource(show_spinner=False)
def pipeline_demo():
    """Datos de demostración + limpieza, calculados una sola vez y compartidos por todas las sesiones."""
    return PipelineAnalitico(cargar_desde_disco(RUTA_DATA))


@st.cache_resource(show_spinner=False)
def gestor_portadas():
    """Un único gestor (sesión HTTP + hilos + caché acotada) para todo el servidor."""
    return GestorPortadas(ruta_precalculadas=os.path.join(RUTA_DATA, "portadas_cache.json"))


_ANCHO_NUEVO = "width" in inspect.signature(st.plotly_chart).parameters


def grafica(fig, key=None):
    """Muestra una gráfica a todo el ancho, compatible con versiones nuevas y antiguas de Streamlit."""
    ancho = {"width": "stretch"} if _ANCHO_NUEVO else {"use_container_width": True}
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, key=key, **ancho)


# =========================================================
# COMPONENTES DE INTERFAZ
# =========================================================
def render_footer_identidad():
    html(
        """
        <div class="pie-id"><div class="pie-id-caja">
            <span>M.A.Diego</span><i></i><span>N0.Control:23680069</span><i></i>
            <span>Proyecto Final</span><i></i><span>Materia: AyED INC-2505</span>
        </div></div>
        """
    )


def encabezado(titulo, sub, chip=None):
    chip_html = f'<div class="chip-fuente">Fuente activa: {esc(chip)}</div>' if chip else ""
    html(
        f'<div class="cab-seccion"><div><div class="cab-titulo" role="heading" aria-level="2">{titulo}</div>'
        f'<div class="cab-sub">{sub}</div></div>{chip_html}</div>'
    )


def panel(contenido, alto=None, clase=""):
    estilo = f' style="min-height:{alto}px"' if alto else ""
    html(f'<div class="panel {clase}"{estilo}>{contenido}</div>')


def estilizar_plotly(fig, height=280, leyenda_abajo=False):
    """Tema Databeats para Plotly: fondo transparente (el panel lo pone el CSS), líneas finas y paleta de la marca."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLOR["texto"], family=FUENTE_TEXTO, size=12),
        margin=dict(t=46, b=74 if leyenda_abajo else 30, l=36, r=20),
        title_font=dict(size=14.5, color=COLOR["marfil"], family=FUENTE_TEXTO),
        title_x=0.02,
        title_xanchor="left",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=COLOR["tenue"])),
        hoverlabel=dict(bgcolor=COLOR["pino2"], font_color=COLOR["marfil"], bordercolor=COLOR["cresta"]),
    )
    if leyenda_abajo:
        fig.update_layout(
            legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0,
                        title_text="", bgcolor="rgba(0,0,0,0)", font=dict(size=11, color=COLOR["tenue"]))
        )
    fig.update_xaxes(gridcolor="rgba(190,225,210,.07)", zerolinecolor="rgba(190,225,210,.16)",
                     linecolor="rgba(190,225,210,.16)", title_font=dict(size=11.5, color=COLOR["tenue"]))
    fig.update_yaxes(gridcolor="rgba(190,225,210,.07)", zerolinecolor="rgba(190,225,210,.16)",
                     linecolor="rgba(190,225,210,.16)", title_font=dict(size=11.5, color=COLOR["tenue"]))
    return fig


# =========================================================
# CONSTRUCTORES DE GRÁFICAS (se usan en cada sección y en el Dashboard)
# =========================================================
def fig_histograma(df_crudo, height=300):
    fig = px.histogram(
        df_crudo, x="segundos_reproducidos", color="turno", nbins=35, barmode="overlay", opacity=0.8,
        color_discrete_map=COLOR_TURNO,
        title="Distribución de tiempo reproducido por franja horaria",
        labels={"segundos_reproducidos": "Segundos reproducidos", "turno": "Turno"},
    )
    return estilizar_plotly(fig, height, leyenda_abajo=True)


def fig_caja(df_aud, color_aud, height=320):
    fig = px.box(
        df_aud, x="turno", y="segundos_reproducidos", color="turno", color_discrete_map=color_aud,
        title="Dispersión de tiempo escuchado por turno",
        labels={"segundos_reproducidos": "Segundos reproducidos", "turno": ""},
    )
    return estilizar_plotly(fig, height, leyenda_abajo=True)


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
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.11,
        subplot_titles=(
            f"1. Moda ({moda_val:.1f} s): Pico de frecuencia",
            f"2. Mediana ({mediana_val:.1f} s): División exacta 50% / 50%",
            f"3. Media ({media_val:.1f} s): Centro de gravedad (arrastrada)",
        ),
    )
    fig.update_annotations(font=dict(size=12, color=COLOR["tenue"], family=FUENTE_TEXTO))

    gris_relleno = "rgba(159, 177, 169, 0.30)"
    linea = dict(color=COLOR["texto"], width=1.6)

    fig.add_trace(go.Scatter(x=x_grid, y=y_grid, mode="lines", fill="tozeroy", fillcolor=gris_relleno,
                             line=linea, showlegend=False), row=1, col=1)
    fig.add_shape(type="line", x0=moda_val, x1=moda_val, y0=0, y1=y_max,
                  line=dict(color=COLOR["coral"], width=3), row=1, col=1)
    fig.add_shape(type="line", x0=max(0, moda_val - limite_x * 0.08), x1=min(limite_x, moda_val + limite_x * 0.08),
                  y0=y_max, y1=y_max, line=dict(color=COLOR["mandarina"], width=3), row=1, col=1)

    mask_izq = x_grid <= mediana_val
    mask_der = x_grid >= mediana_val
    fig.add_trace(go.Scatter(x=x_grid[mask_izq], y=y_grid[mask_izq], mode="lines", fill="tozeroy",
                             fillcolor="rgba(244, 193, 93, 0.45)", line=linea, showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=x_grid[mask_der], y=y_grid[mask_der], mode="lines", fill="tozeroy",
                             fillcolor="rgba(95, 208, 165, 0.35)", line=linea, showlegend=False), row=2, col=1)
    fig.add_shape(type="line", x0=mediana_val, x1=mediana_val, y0=0, y1=float(kde([mediana_val])[0]),
                  line=dict(color=COLOR["menta"], width=3), row=2, col=1)
    fig.add_annotation(x=mediana_val * 0.5, y=y_max * 0.3, text="<b>50%</b>", showarrow=False,
                       font=dict(size=12, color="white"), row=2, col=1)
    fig.add_annotation(x=mediana_val + (limite_x - mediana_val) * 0.25, y=y_max * 0.25, text="<b>50%</b>",
                       showarrow=False, font=dict(size=12, color="white"), row=2, col=1)

    fig.add_trace(go.Scatter(x=x_grid, y=y_grid, mode="lines", fill="tozeroy", fillcolor=gris_relleno,
                             line=linea, showlegend=False), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=[media_val], y=[-y_max * 0.1], mode="markers+text",
        marker=dict(symbol="triangle-up", size=14, color=COLOR["violeta"]),
        text=[f"▲ Media ({media_val:.1f} s)"], textposition="bottom center",
        textfont=dict(color="#C9B8FF", size=11), showlegend=False), row=3, col=1)

    for r in [1, 2, 3]:
        fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=True, zerolinecolor="rgba(190,225,210,.16)",
                         range=[-y_max * 0.32 if r == 3 else 0, y_max * 1.2], row=r, col=1)
        fig.update_xaxes(showgrid=False, row=r, col=1)

    fig.update_xaxes(title_text="Segundos reproducidos", row=3, col=1)
    fig.update_layout(
        height=385, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLOR["texto"], family=FUENTE_TEXTO, size=11), margin=dict(t=32, b=32, l=16, r=16),
    )
    return fig


def fig_winsor(df_crudo, df_limpio, lim_sup, height=385):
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
    fig = px.histogram(
        df_dist, x="Segundos", color="Estado", nbins=40, barmode="overlay", opacity=0.7,
        color_discrete_map={"Antes (Crudo)": COLOR["gris"], "Después (Capping)": COLOR["mandarina"]},
        title="Recorte de cola derecha mediante Capping IQR",
    )
    fig.add_vline(x=lim_sup, line_dash="dash", line_color=COLOR["coral"])
    return estilizar_plotly(fig, height, leyenda_abajo=True)


def fig_zscore(df_limpio, height=385):
    vars_r = ["segundos_limpios", "tempo", "energy", "danceability"]
    vars_z = ["segundos_limpios_z", "tempo_z", "energy_z", "danceability_z"]
    nombres_v = ["Segundos", "Tempo", "Energy", "Danceability"]
    muestra_z = df_limpio.sample(min(600, len(df_limpio)), random_state=42)
    partes = []
    for cr, cz, nv in zip(vars_r, vars_z, nombres_v):
        partes.append(pd.DataFrame({"Etapa": "Sin Escalar", "Variable": nv, "Valor": muestra_z[cr].values}))
        partes.append(pd.DataFrame({"Etapa": "Z-Score (μ=0, σ=1)", "Variable": nv, "Valor": muestra_z[cz].values}))
    fig = px.box(
        pd.concat(partes, ignore_index=True), x="Variable", y="Valor", color="Etapa",
        color_discrete_map={"Sin Escalar": COLOR["gris"], "Z-Score (μ=0, σ=1)": COLOR["violeta"]},
        title="Homogeneización de escalas antes de K-Means",
    )
    return estilizar_plotly(fig, height, leyenda_abajo=True)


def fig_regresion(df_limpio, height=340):
    muestra_reg = df_limpio.sample(min(900, len(df_limpio)), random_state=42)
    x = muestra_reg["duracion_cancion_seg"].to_numpy(dtype=float)
    y = muestra_reg["segundos_limpios"].to_numpy(dtype=float)
    fig = px.scatter(
        muestra_reg, x="duracion_cancion_seg", y="segundos_limpios", opacity=0.55,
        color_discrete_sequence=[COLOR["mandarina"]],
        title="Más duración, ¿más tiempo de escucha? (Ajuste Lineal OLS)",
        labels={"duracion_cancion_seg": "Duración total de la pista (s)",
                "segundos_limpios": "Tiempo reproducido (s)"},
    )
    # Recta OLS calculada con numpy (el mismo ajuste de mínimos cuadrados) para no cargar statsmodels en RAM.
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() >= 2 and np.ptp(x[ok]) > 0:
        pendiente, origen = np.polyfit(x[ok], y[ok], 1)
        xs = np.array([x[ok].min(), x[ok].max()])
        fig.add_trace(go.Scatter(
            x=xs, y=origen + pendiente * xs, mode="lines", name="Ajuste OLS", showlegend=False,
            line=dict(color=COLOR["marfil"], dash="dash", width=2),
            hovertemplate=f"ŷ = {origen:.1f} + {pendiente:.3f}x<extra>Ajuste OLS</extra>",
        ))
    return estilizar_plotly(fig, height)


def fig_silueta(df_sil, k_clusters, height=250):
    fig = px.line(
        df_sil, x="k", y="silueta", markers=True, color_discrete_sequence=[COLOR["mandarina"]],
        title="Coeficiente de Silueta por k", labels={"k": "Clústeres (k)", "silueta": "Silueta"},
    )
    fig.add_vline(x=k_clusters, line_dash="dash", line_color=COLOR["marfil"])
    return estilizar_plotly(fig, height)


def fig_mapa(df_seg, k_clusters, height=345):
    muestra_km = df_seg.sample(min(1000, len(df_seg)), random_state=42)
    fig = px.scatter(
        muestra_km, x="tempo", y="segundos_limpios", color="segmento_musical", opacity=0.7,
        color_discrete_sequence=PALETA_SEGMENTOS,
        title=f"Mapa de Segmentos Musicales (k = {k_clusters})",
        labels={"tempo": "Tempo (BPM)", "segundos_limpios": "Segundos", "segmento_musical": "Segmento"},
    )
    return estilizar_plotly(fig, height, leyenda_abajo=True)


# =========================================================
# TEXTOS DINÁMICOS
# =========================================================
def generar_narrativa_recomendacion(indice, nombre_segmento, fila_stats):
    """Recomendación natural estilo Spotify Wrapped para el segmento seleccionado. Devuelve (icono, html)."""
    ordinales = ["primera", "segunda", "tercera", "cuarta", "quinta", "sexta"]
    ord_texto = ordinales[indice] if indice < len(ordinales) else f"#{indice + 1}"

    nombre_limpio = esc(nombre_segmento.split(": ", 1)[-1])
    seg = fila_stats["Segundos_Promedio"]
    ret = fila_stats["Retencion_Pct"]
    bpm = fila_stats["BPM_Promedio"]
    plays = int(fila_stats["Reproducciones"])

    if "Skips" in nombre_limpio or ret < 30:
        return "saltar", (
            f"<b>Vaya... esta {ord_texto} recomendación es de {nombre_limpio}:</b> "
            f"Son esas {plays:,} reproducciones que sueles saltar en los primeros <code>{seg:.0f} segundos</code> "
            f"(apenas un <code>{ret:.0f}%</code> de retención). Te recomendamos depurarlas de tus playlists activas "
            "o escucharlas nuevamente sin adelantarlas para que estén sonando en tu Wrapped de este año."
        )
    elif "Inmersión Profunda" in nombre_limpio or ret >= 75:
        return "corazon", (
            f"<b>Esta {ord_texto} recomendación es tu zona de {nombre_limpio}:</b> "
            f"Aquí se concentran tus verdaderos himnos ({plays:,} reproducciones con un <code>{ret:.0f}%</code> de retención "
            f"y <code>{seg:.0f} s</code> en promedio). ¡No las dejes sueltas! Júntalas en una playlist dedicada de favoritos "
            "para tener la banda sonora perfecta lista para liderar tu próximo Spotify Wrapped."
        )
    elif "Alta Energía" in nombre_limpio or "Tempo Acelerado" in nombre_limpio:
        return "rayo", (
            f"<b>Tu {ord_texto} recomendación apunta hacia {nombre_limpio}:</b> "
            f"Agrupa canciones con un pulso acelerado de <code>{bpm:.0f} BPM</code> y <code>{ret:.0f}%</code> de retención. "
            "Son ideales para armar una playlist de entrenamiento, carretera o momentos donde necesites subir el ánimo al instante."
        )
    elif "Chill" in nombre_limpio:
        return "luna", (
            f"<b>Esta {ord_texto} recomendación es tu refugio de {nombre_limpio}:</b> "
            f"Reúne pistas suaves y relajadas (<code>{bpm:.0f} BPM</code>) que acompañan tus ratos de descanso o lectura con un <code>{ret:.0f}%</code> de retención. "
            "Te sugerimos agruparlas en una lista nocturna para desconectar al final del día."
        )
    return "audifonos", (
        f"<b>Esta {ord_texto} recomendación corresponde a tu {nombre_limpio}:</b> "
        f"Con <code>{plays:,} reproducciones</code>, <code>{bpm:.0f} BPM</code> y una retención intermedia del <code>{ret:.0f}%</code>, "
        "son canciones que disfrutas en rotación diaria sin cansarte. Mantenlas en tus mezclas cotidianas para equilibrar tus descubrimientos."
    )


def tabla_antes_despues(df_crudo, df_limpio, nulos_antes):
    filas = [
        ("Media (s)", df_crudo["segundos_reproducidos"].mean(), df_limpio["segundos_limpios"].mean()),
        ("Mediana (s)", df_crudo["segundos_reproducidos"].median(), df_limpio["segundos_limpios"].median()),
        ("Desv. Est. (s)", df_crudo["segundos_reproducidos"].std(), df_limpio["segundos_limpios"].std()),
    ]
    cuerpo = "".join(
        f"<tr><td>{n}</td><td>{a:,.1f}</td><td>{d:,.1f}</td></tr>" for n, a, d in filas
    )
    cuerpo += f"<tr><td>Nulos acústicos</td><td>{nulos_antes:,}</td><td>0</td></tr>"
    html(
        '<table class="tabla-comp"><thead><tr><th>Métrica</th><th>Antes</th><th>Después</th></tr></thead>'
        f"<tbody>{cuerpo}</tbody></table>"
    )


# =========================================================
# BARRA LATERAL
# =========================================================
with st.sidebar:
    html(
        f"""
        <div class="marca">{MARCA_SVG}<div class="marca-nombre">Databeats</div></div>
        <div class="marca-sub">Espacio Analítico de Spotify</div>
        """
    )

    botones_menu = [
        ("01 · Lobby", "Lobby", "home"),
        ("02 · Resumen general", "Resumen general", "bar_chart"),
        ("03 · Audiencia", "Audiencia", "groups"),
        ("04 · Explorador de datos", "Explorador de datos", "tune"),
        ("05 · Correlaciones", "Correlaciones", "show_chart"),
        ("06 · Informes", "Informes", "description"),
        ("07 · Dashboard", "Dashboard", "space_dashboard"),
    ]

    for i, (clave_sec, texto_btn, icono) in enumerate(botones_menu):
        es_activa = st.session_state["seccion_activa"] == clave_sec
        if st.button(
            texto_btn,
            key=f"nav_{i}",
            icon=f":material/{icono}:",
            type="primary" if es_activa else "secondary",
        ):
            st.session_state["seccion_activa"] = clave_sec
            st.rerun()

    html('<div class="etiqueta-lateral">Privacidad y fuente de datos</div>')
    with st.container(key="panel_subida"):
        html(
            f"""
            <div class="panel-subida-titulo">{ico("subir", 17)} Subir historial (.zip / .json)</div>
            <div class="panel-subida-nota">Procesamiento 100% en memoria RAM (Zero-Retention).</div>
            """
        )
        archivos_subidos = st.file_uploader(
            "Archivos de Spotify:",
            type=["zip", "json"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"uploader_{st.session_state['uploader_key']}",
        )
        c_b1, c_b2 = st.columns(2)
        btn_cargar = c_b1.button("Procesar", key="btn_cargar", icon=":material/play_arrow:", type="primary")
        btn_eliminar = c_b2.button(
            "Borrar",
            key="btn_borrar",
            icon=":material/delete:",
            disabled=(st.session_state["df_usuario"] is None),
        )
        _usa_personales = st.session_state["df_usuario"] is not None
        html(
            f'<div class="estado-fuente{" activo" if _usa_personales else ""}">'
            f'{"Datos Personales en RAM" if _usa_personales else "Catálogo Demo (Maharshi Pandya)"}</div>'
        )

        if btn_cargar:
            if archivos_subidos:
                with st.spinner("Procesando en RAM..."):
                    try:
                        df_proc, aceptados, ignorados = procesar_archivos_subidos(archivos_subidos, RUTA_DATA)
                        st.session_state["pipeline_usuario"] = PipelineAnalitico(df_proc)
                        st.session_state["df_usuario"] = df_proc
                        st.session_state["info_carga"] = {"aceptados": aceptados, "ignorados": ignorados}
                        st.session_state["carga_id"] += 1
                        # Cambiar la clave vacía el cargador: los bytes del archivo subido se liberan de la RAM
                        st.session_state["uploader_key"] += 1
                        st.session_state["lobby_seed"] = int(np.random.default_rng().integers(1, 100000))
                        gc.collect()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error: {e}")
            else:
                st.warning("Selecciona un .zip o .json.")

        if btn_eliminar:
            st.session_state["df_usuario"] = None
            st.session_state["pipeline_usuario"] = None
            st.session_state["info_carga"] = None
            st.session_state["carga_id"] += 1
            st.session_state["uploader_key"] += 1
            st.session_state["lobby_seed"] = int(np.random.default_rng().integers(1, 100000))
            gc.collect()
            st.rerun()

    html('<div class="etiqueta-lateral">Parámetros estadísticos</div>')
    k_clusters = st.slider("Número de clústeres (k):", min_value=2, max_value=6, value=3)

seccion = st.session_state["seccion_activa"]

# --- CARGA Y PREPARACIÓN DE DATOS (se calculan una vez, no en cada clic) ---
if st.session_state["df_usuario"] is not None and st.session_state["pipeline_usuario"] is not None:
    pipe = st.session_state["pipeline_usuario"]
    modo_activo = "Datos Personales en RAM"
else:
    try:
        pipe = pipeline_demo()
        modo_activo = "Catálogo Demo (Maharshi Pandya)"
    except Exception as e:
        st.error(f"Error al cargar datos: {e}")
        st.stop()

df_crudo = pipe.df_crudo
df_limpio = pipe.df_limpio
lim_inf, lim_sup = pipe.limites
gp = gestor_portadas()


def _valido(serie):
    return ~serie.fillna("").astype(str).str.strip().str.lower().isin(
        ["", "unknown track", "unknown artist", "unknown", "nan", "none"]
    )


def _enlace_spotify(tid, tname, aname):
    if pd.notna(tid) and str(tid).strip():
        return f"https://open.spotify.com/track/{str(tid).strip()}", True
    q = f"{tname} {aname}".replace(" ", "%20")
    return f"https://open.spotify.com/search/{q}", False


# =========================================================
# SECCIÓN 01 · LOBBY
# =========================================================
if seccion == "01 · Lobby":
    html(
        """
        <div class="hero"><div class="hero-grano"></div><div class="hero-contenido">
            <div class="hero-insignia">Databeats Experience</div>
            <div class="hero-titulo">¿Qué tanto te conoces?<br>Descubre el impacto de tus canciones en tu día a día.</div>
            <div class="hero-desc">
                Explora la huella sonora detrás de cada reproducción: identifica qué canciones acompañan tus mañanas,
                cuáles dominan tus noches y descubre tu propio perfil musical sin comprometer tu privacidad.
            </div>
        </div></div>
        """
    )

    html(f'<div class="bloque-titulo">{ico("nota", 19)} Selección aleatoria de tu universo musical</div>')
    df_validas = df_crudo[_valido(df_crudo["trackName"]) & _valido(df_crudo["artistName"])]
    canciones_unicas = df_validas.drop_duplicates(subset=["trackName", "artistName"])
    muestra_lobby = canciones_unicas.sample(
        min(10, len(canciones_unicas)), random_state=st.session_state["lobby_seed"]
    )

    filas_lobby = [
        (row["track_id"] if "track_id" in row else None, str(row["trackName"]), str(row["artistName"]))
        for _, row in muestra_lobby.iterrows()
    ]
    portadas_lobby = gp.obtener_lote(filas_lobby)

    items_html = []
    for (tid, tname, aname), portada in zip(filas_lobby, portadas_lobby):
        href, _ = _enlace_spotify(tid, tname, aname)
        img_tag = (
            f'<img src="{esc(portada)}" class="disco-img" width="158" height="158" alt="" decoding="async" referrerpolicy="no-referrer" />'
            if portada
            else '<div class="disco-vacio"></div>'
        )
        items_html.append(
            f'<a href="{esc(href)}" target="_blank" rel="noopener noreferrer" class="disco">'
            f'{img_tag}<div class="disco-nombre">{esc(tname)}</div><div class="disco-artista">{esc(aname)}</div></a>'
        )

    pista_continua = "".join(items_html * 2)
    html(f'<div class="carrusel"><div class="carrusel-pista">{pista_continua}</div></div>')

    html('<div class="bloque-titulo">Hecho para tu exploración</div>')
    html(
        """
        <div class="rejilla-3">
            <div class="nota"><div class="nota-marca" style="color:#FF8549">01 · Panorama</div>
                <div class="nota-titulo">Resumen general</div>
                <div class="nota-texto">Tus métricas clave de escucha y retención en una vista.</div></div>
            <div class="nota"><div class="nota-marca" style="color:#A98BFF">02 · Ritmo Horario</div>
                <div class="nota-titulo">Conoce tu audiencia interna</div>
                <div class="nota-texto">Compara cómo cambian tus hábitos entre el día y la noche.</div></div>
            <div class="nota"><div class="nota-marca" style="color:#FF6B88">03 · Perfiles</div>
                <div class="nota-titulo">Informes y recomendaciones</div>
                <div class="nota-texto">Descubre tus segmentos musicales y tu Top 10 por perfil.</div></div>
        </div>
        """
    )

# =========================================================
# SECCIÓN 02 · RESUMEN GENERAL
# =========================================================
elif seccion == "02 · Resumen general":
    encabezado("Resumen general", "Una visión completa de tus hábitos de reproducción", chip=modo_activo)

    html(
        f"""
        <div class="banda-kpi">
            <div class="kpi"><div class="kpi-etq">Reproducciones analizadas</div>
                <div class="kpi-val">{len(df_limpio):,}</div><div class="kpi-pie">100% procesado en RAM</div></div>
            <div class="kpi"><div class="kpi-etq">Canciones únicas</div>
                <div class="kpi-val">{df_limpio["trackName"].nunique():,}</div><div class="kpi-pie">Catálogo enriquecido</div></div>
            <div class="kpi"><div class="kpi-etq">Tiempo promedio limpio</div>
                <div class="kpi-val">{df_limpio["segundos_limpios"].mean():.1f} s</div><div class="kpi-pie">Acotado con IQR</div></div>
            <div class="kpi"><div class="kpi-etq">Retención promedio</div>
                <div class="kpi-val">{df_limpio["pct_retencion"].mean():.1f} %</div><div class="kpi-pie">Proporción escuchada</div></div>
        </div>
        """
    )

    col_r1, col_r2 = st.columns([1.45, 1], gap="medium")
    with col_r1:
        grafica(fig_histograma(df_crudo, 300))
    with col_r2:
        panel(
            """
            <div class="panel-titulo acento">¿Qué hace esta sección?</div>
            <div class="panel-texto">Sintetiza el volumen global de tu historial musical y muestra cuánto tiempo retienes cada pista antes de cambiarla, bajo un protocolo estricto de privacidad <b>Zero-Retention</b>.</div>
            <div class="panel-sub">Cómo interpretar los resultados:</div>
            <ul class="panel-lista">
                <li><b>Picos cercanos a 0 s:</b> Representan <i>skips</i> o exploración rápida.</li>
                <li><b>Retención &gt; 80%:</b> Pistas escuchadas prácticamente completas.</li>
                <li><b>Comparativa Día vs. Noche:</b> Muestra en qué horario concentras mayor actividad.</li>
            </ul>
            """,
            alto=318,
        )

    render_footer_identidad()

# =========================================================
# SECCIÓN 03 · AUDIENCIA (DÍA VS. NOCHE Y PRUEBA t)
# =========================================================
elif seccion == "03 · Audiencia":
    encabezado(
        "Audiencia y Hábitos Horarios",
        "Comparación inferencial entre tu escucha diurna y nocturna (Prueba t de Student)",
    )

    _etiquetas_turno = {
        "ambos": "◐  Ambos Turnos",
        "dia": "○  Día (06:00 - 18:59)",
        "noche": "●  Noche (19:00 - 05:59)",
    }
    vista_u3 = st.radio(
        "Franja horaria:",
        options=list(_etiquetas_turno),
        format_func=_etiquetas_turno.get,
        horizontal=True,
        label_visibility="collapsed",
    )

    if vista_u3 == "dia":
        df_aud = df_crudo[df_crudo["turno"] == "Día (06:00 - 18:59)"]
        color_aud = {"Día (06:00 - 18:59)": COLOR["mandarina"]}
    elif vista_u3 == "noche":
        df_aud = df_crudo[df_crudo["turno"] == "Noche (19:00 - 05:59)"]
        color_aud = {"Noche (19:00 - 05:59)": COLOR["violeta"]}
    else:
        df_aud = df_crudo
        color_aud = COLOR_TURNO

    inf = pipe.inferencia

    col_a1, col_a2 = st.columns([1.2, 1], gap="medium")
    with col_a1:
        grafica(fig_caja(df_aud, color_aud, 320))

    with col_a2:
        decision_h0 = (
            "Se rechaza H₀: existe diferencia real entre día y noche."
            if inf["p_val_t"] < 0.05
            else "No se rechaza H₀: el tiempo promedio es estadísticamente similar."
        )
        panel(
            f"""
            <div class="panel-titulo acento">Prueba t de Student (Día vs. Noche)</div>
            <div class="panel-texto">Evalúa si la diferencia entre tu promedio diurno (<b>{inf['media_dia']:.1f} s</b>) y nocturno (<b>{inf['media_noche']:.1f} s</b>) es estadísticamente significativa.</div>
            <div class="panel-cifras">
                <b>Estadístico t:</b> <code>{inf['t_stat']:.3f}</code> &nbsp;|&nbsp; <b>Valor p:</b> <code>{inf['p_val_t']:.4e}</code><br>
                <b>IC 95% diferencia:</b> <code>[{inf['ic_95'][0]:.2f}, {inf['ic_95'][1]:.2f}] s</code>
            </div>
            <div class="panel-sub">Cómo interpretar:</div>
            <ul class="panel-lista">
                <li><b>Si p &lt; 0.05:</b> El horario influye significativamente en cuánto tiempo escuchas cada canción.</li>
                <li><b>Resultado actual:</b> {decision_h0}</li>
            </ul>
            """,
            alto=338,
        )

    render_footer_identidad()

# =========================================================
# SECCIÓN 04 · EXPLORADOR DE DATOS (TUKEY, ASIMETRÍA Y LIMPIEZA)
# =========================================================
elif seccion == "04 · Explorador de datos":
    encabezado(
        "Explorador de datos",
        "Detección de anomalías de Tukey, asimetría y transformación Antes vs. Después",
    )

    tukey_info = detectar_anomalias_tukey(df_crudo["segundos_reproducidos"])
    cols_acusticas = ["tempo", "energy", "danceability", "duracion_cancion_seg"]
    nulos_antes = int(df_crudo[cols_acusticas].isna().sum().sum())

    col_e1, col_e2 = st.columns([0.95, 1.45], gap="medium")
    with col_e1:
        panel(
            f"""
            <div class="panel-titulo acento">¿Qué hace esta sección?</div>
            <div class="panel-texto">Detecta valores extremos con la regla de Tukey (<code>Q3 + 1.5·IQR = {tukey_info['lim_sup']:.1f} s</code>), acota picos mediante <b>Winsorización</b> e imputa <code>{nulos_antes:,}</code> nulos acústicos con la mediana.</div>
            <div class="panel-sub">Cómo interpretar:</div>
            <ul class="panel-lista">
                <li><b>Moda &lt; Mediana &lt; Media:</b> Confirma asimetría positiva por <i>skips</i>.</li>
                <li><b>Capping IQR:</b> Recorta extremos (<code>{tukey_info['total_outliers']}</code> outliers) sin borrar filas.</li>
                <li><b>Escalado Z-Score:</b> Iguala escalas (μ=0, σ=1) para K-Means.</li>
            </ul>
            """
        )
        tabla_antes_despues(df_crudo, df_limpio, nulos_antes)

    with col_e2:
        _etiquetas_exp = {
            "asimetria": "△  Asimetría (Moda / Mediana / Media)",
            "winsor": "▭  Winsorización (Antes vs. Después)",
            "zscore": "≈  Escalado Z-Score",
        }
        vista_exp = st.radio(
            "Visualización:",
            options=list(_etiquetas_exp),
            format_func=_etiquetas_exp.get,
            horizontal=True,
            label_visibility="collapsed",
        )

        if vista_exp == "asimetria":
            fig_asim = crear_diagrama_asimetria(df_crudo["segundos_reproducidos"])
            if fig_asim is not None:
                grafica(fig_asim)
        elif vista_exp == "winsor":
            grafica(fig_winsor(df_crudo, df_limpio, lim_sup, 385))
        else:
            grafica(fig_zscore(df_limpio, 385))

    render_footer_identidad()

# =========================================================
# SECCIÓN 05 · CORRELACIONES (REGRESIÓN LINEAL SIMPLE)
# =========================================================
elif seccion == "05 · Correlaciones":
    encabezado(
        "Correlaciones",
        "Descubre cómo se conecta la duración de una canción con el tiempo que la escuchas",
    )

    inf = pipe.inferencia
    intensidad = (
        "Positiva fuerte"
        if inf["r_pearson"] >= 0.6
        else ("Positiva moderada" if inf["r_pearson"] >= 0.3 else "Débil")
    )

    col_c1, col_c2 = st.columns([1.55, 1], gap="medium")
    with col_c1:
        grafica(fig_regresion(df_limpio, 340))

    with col_c2:
        panel(
            f"""
            <div class="panel-sub" style="color:#9FB1A9">Correlación de Pearson (r)</div>
            <div class="pearson"><span class="pearson-r">{inf['r_pearson']:.2f}</span>
                <span class="pearson-chip">↗ {intensidad}</span></div>
            <div class="panel-texto">
                <b>Coeficiente R²:</b> <code>{inf['r_squared']:.3f}</code> &nbsp;|&nbsp; <b>Valor p:</b> <code>{inf['p_val_reg']:.2e}</code><br>
                <b>Ecuación:</b> <code>ŷ = {inf['intercept']:.1f} + {inf['slope']:.3f}x</code>
            </div>
            <div class="panel-inset">
                <div class="panel-sub">Del dato a la decisión:</div>
                <ul class="panel-lista">
                    <li>El modelo explica el <b>{inf['r_squared']*100:.1f}%</b> de la variabilidad observada.</li>
                    <li><b>Recuerda:</b> Correlación no implica causalidad; influyen el contexto de actividad y listas continuas.</li>
                </ul>
            </div>
            """,
            alto=358,
        )

    render_footer_identidad()

# =========================================================
# SECCIÓN 06 · INFORMES
# =========================================================
elif seccion == "06 · Informes":
    encabezado("Informes y Segmentación", f"Perfiles musicales detectados con K-Means (k = {k_clusters})")

    b_inf1, b_inf2, _ = st.columns([1.15, 1.05, 2.2])
    with b_inf1:
        if st.button(
            "Clústeres y Silueta",
            key="btn_inf_clusters",
            icon=":material/bubble_chart:",
            type="primary" if st.session_state["subvista_informes"] == "clusters" else "secondary",
        ):
            st.session_state["subvista_informes"] = "clusters"
            st.rerun()
    with b_inf2:
        if st.button(
            "Conocer más",
            key="btn_inf_conocer",
            icon=":material/library_music:",
            type="primary" if st.session_state["subvista_informes"] == "conocer_mas" else "secondary",
        ):
            st.session_state["subvista_informes"] = "conocer_mas"
            st.rerun()

    df_seg = pipe.segmentos(k_clusters)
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
        df_sil = pipe.siluetas
        c_i1, c_i2 = st.columns([0.9, 1.3], gap="medium")
        with c_i1:
            grafica(fig_silueta(df_sil, k_clusters, 215))

            mejor_k = int(df_sil.loc[df_sil["silueta"].idxmax(), "k"])
            mejor_sil = float(df_sil["silueta"].max())
            panel(
                f"""
                <div class="panel-titulo acento">Interpretación de la segmentación:</div>
                <ul class="panel-lista">
                    <li><b>Coeficiente de Silueta:</b> Mide qué tan bien separados están los grupos; el valor óptimo sugerido es <b>k = {mejor_k}</b> (<code>{mejor_sil:.2f}</code>).</li>
                    <li><b>Mapa K-Means:</b> Agrupa tus canciones según su duración escuchada, ritmo (BPM) y energía acústica.</li>
                </ul>
                """
            )
        with c_i2:
            grafica(fig_mapa(df_seg, k_clusters, 365))

    else:
        segmentos_disp = resumen_seg["segmento_musical"].tolist()
        seg_elegido = st.selectbox(
            "Selecciona el segmento a explorar:",
            options=segmentos_disp,
            label_visibility="collapsed",
        )

        idx_seg = segmentos_disp.index(seg_elegido)
        fila_sel = resumen_seg.iloc[idx_seg]
        icono_rec, texto_rec = generar_narrativa_recomendacion(idx_seg, seg_elegido, fila_sel)
        html(f'<div class="rec"><div class="rec-ico">{ico(icono_rec, 17)}</div><div>{texto_rec}</div></div>')

        top10_df = obtener_top10_cluster(df_seg, seg_elegido)
        if top10_df.empty:
            st.info("No hay suficientes canciones reconocidas en este segmento.")
        else:
            lote_top10 = [
                (row["track_id"], row["trackName"], row["artistName"]) for _, row in top10_df.iterrows()
            ]
            top10_df = top10_df.copy()
            top10_df["portada_url"] = gp.obtener_lote(lote_top10)

            filas = [top10_df.iloc[:5], top10_df.iloc[5:10]]
            for fila_df in filas:
                if fila_df.empty:
                    continue
                cols = st.columns(5, gap="small")
                for idx, (_, row) in enumerate(fila_df.iterrows()):
                    with cols[idx]:
                        href, es_id = _enlace_spotify(row["track_id"], row["trackName"], row["artistName"])
                        btn_txt = "Abrir en Spotify" if es_id else "Buscar en Spotify"
                        portada_url = row["portada_url"]
                        img_html = (
                            f'<img src="{esc(portada_url)}" class="cancion-img" alt="" loading="lazy" decoding="async" referrerpolicy="no-referrer" />'
                            if portada_url
                            else '<div class="cancion-vacio"></div>'
                        )
                        html(
                            f"""
                            <div class="cancion">
                                {img_html}
                                <div class="cancion-nombre">{esc(str(row['trackName']))}</div>
                                <div class="cancion-artista">{esc(str(row['artistName']))}</div>
                                <div class="cancion-datos">
                                    <span>{ico("repetir", 14)} {int(row['reproducciones'])} plays</span>
                                    <span>{ico("objetivo", 14)} {row['retencion_pct']:.0f}%</span>
                                </div>
                                <a class="cancion-enlace" href="{esc(href)}" target="_blank" rel="noopener noreferrer">{btn_txt} {ico("salir", 13)}</a>
                            </div>
                            """
                        )

        # Precarga en segundo plano de las portadas de los demás segmentos: al cambiar de segmento ya están listas
        firma_prefetch = (st.session_state["carga_id"], k_clusters)
        if st.session_state.get("prefetch_firma") != firma_prefetch:
            st.session_state["prefetch_firma"] = firma_prefetch
            for otro in segmentos_disp:
                if otro == seg_elegido:
                    continue
                t_otro = obtener_top10_cluster(df_seg, otro)
                if not t_otro.empty:
                    gp.precargar([(r.track_id, r.trackName, r.artistName) for r in t_otro.itertuples()])

    render_footer_identidad()

# =========================================================
# SECCIÓN 07 · DASHBOARD (TODAS LAS GRÁFICAS EN UNA VISTA)
# =========================================================
elif seccion == "07 · Dashboard":
    encabezado(
        "Dashboard",
        f"Todas las gráficas del análisis reunidas en una sola vista (k = {k_clusters})",
        chip=modo_activo,
    )

    html('<div class="grupo"><div class="grupo-titulo">Resumen general</div></div>')
    grafica(fig_histograma(df_crudo, 320), key="dash_hist")

    html('<div class="grupo"><div class="grupo-titulo">Audiencia</div></div>')
    grafica(fig_caja(df_crudo, COLOR_TURNO, 320), key="dash_caja")

    html('<div class="grupo"><div class="grupo-titulo">Explorador de datos</div></div>')
    d1, d2 = st.columns(2, gap="medium")
    with d1:
        fig_asim = crear_diagrama_asimetria(df_crudo["segundos_reproducidos"])
        if fig_asim is not None:
            grafica(fig_asim, key="dash_asim")
    with d2:
        grafica(fig_winsor(df_crudo, df_limpio, lim_sup, 385), key="dash_winsor")
    grafica(fig_zscore(df_limpio, 360), key="dash_z")

    html('<div class="grupo"><div class="grupo-titulo">Correlaciones</div></div>')
    grafica(fig_regresion(df_limpio, 360), key="dash_reg")

    html('<div class="grupo"><div class="grupo-titulo">Informes y segmentación</div></div>')
    df_sil = pipe.siluetas
    df_seg = pipe.segmentos(k_clusters)
    d3, d4 = st.columns([0.9, 1.3], gap="medium")
    with d3:
        grafica(fig_silueta(df_sil, k_clusters, 365), key="dash_sil")
    with d4:
        grafica(fig_mapa(df_seg, k_clusters, 365), key="dash_mapa")

    render_footer_identidad()
