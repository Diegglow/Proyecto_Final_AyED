import ctypes
import gc
import glob
import io
import json
import os
import re
import threading
import zipfile
from collections import OrderedDict
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def _normalizar_texto(serie):
    """Normaliza títulos y nombres de artistas de forma segura ante valores nulos (NaN/float)."""
    s = serie.fillna("").astype(str).str.lower().str.strip()
    # Elimina sufijos comunes como ' - remastered', '(feat. ...)', etc.
    s = s.str.replace(r"\s*[\(\[].*?[\)\]]", "", regex=True)
    s = s.str.replace(r"\s+-\s+.*$", "", regex=True)
    return s.str.strip()


# Solo estas 7 columnas del catálogo se usan en todo el proyecto (el CSV trae 21).
_COLS_CATALOGO = [
    "track_id", "track_name", "artists", "duration_ms", "tempo", "energy", "danceability",
]


def _liberar_memoria():
    """Devuelve a Linux la memoria que pandas ya no usa (importante en el plan gratuito de Render)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


@lru_cache(maxsize=1)
def _catalogo_ligero(ruta_catalogo):
    """
    Lee el catálogo UNA sola vez por proceso, con solo las columnas necesarias y ya normalizado.
    Antes se leía el CSV completo (21 columnas) y se normalizaban 114 mil filas en cada carga de historial.
    """
    cat = pd.read_csv(ruta_catalogo, usecols=_COLS_CATALOGO)
    cat["track_key"] = _normalizar_texto(cat["track_name"])
    cat["artist_key"] = _normalizar_texto(cat["artists"].astype(str).str.split(";").str[0])
    cols_acusticas = ["track_id", "duration_ms", "tempo", "energy", "danceability"]
    cat_unico = (
        cat.drop_duplicates(subset=["track_key", "artist_key"])[
            ["track_key", "artist_key"] + cols_acusticas
        ]
        .reset_index(drop=True)
    )
    del cat
    _liberar_memoria()
    return cat_unico


def _enriquecer_con_catalogo(df, ruta_data="data"):
    """Unidad 1 y 3: Cruza el historial con el catálogo acústico de maharshipandya conservando track_id."""
    columnas_validas = ["endTime", "artistName", "trackName", "msPlayed"]
    faltantes = [c for c in columnas_validas if c not in df.columns]
    if faltantes:
        raise ValueError(
            f"Los archivos JSON no tienen el formato de historial de Spotify. Faltan: {faltantes}"
        )

    df = df[columnas_validas].copy()
    df["endTime"] = pd.to_datetime(df["endTime"])
    df["segundos_reproducidos"] = df["msPlayed"] / 1000.0
    df["hora"] = df["endTime"].dt.hour
    df["turno"] = np.where(
        (df["hora"] >= 6) & (df["hora"] <= 18),
        "Día (06:00 - 18:59)",
        "Noche (19:00 - 05:59)",
    )

    df["track_key"] = _normalizar_texto(df["trackName"])
    df["artist_key"] = _normalizar_texto(df["artistName"])

    ruta_catalogo = os.path.join(ruta_data, "catalogo_spotify.csv")
    if os.path.exists(ruta_catalogo):
        # Limpieza específica para el formato de maharshipandya (artista principal antes de ';')
        cat_unico = _catalogo_ligero(ruta_catalogo)
        df = pd.merge(df, cat_unico, on=["track_key", "artist_key"], how="left")
    else:
        raise FileNotFoundError(
            "No se encontró 'data/catalogo_spotify.csv'. Guarda el dataset de Kaggle con ese nombre en /data."
        )

    df["duracion_cancion_seg"] = df["duration_ms"] / 1000.0
    return df.drop(columns=["track_key", "artist_key"])


def cargar_desde_disco(ruta_data="data"):
    """Carga los JSON personales si existen; si no, genera una muestra de prueba desde catalogo_spotify.csv."""
    archivos = sorted(glob.glob(os.path.join(ruta_data, "StreamingHistory_music_*.json")))
    if archivos:
        df = pd.concat([pd.read_json(f) for f in archivos], ignore_index=True)
        return _enriquecer_con_catalogo(df, ruta_data)

    # Modo Demostración usando canciones reales de catalogo_spotify.csv (incluyendo track_id)
    ruta_catalogo = os.path.join(ruta_data, "catalogo_spotify.csv")
    if not os.path.exists(ruta_catalogo):
        raise FileNotFoundError(
            "No se encontraron archivos StreamingHistory_music_*.json ni catalogo_spotify.csv en /data"
        )

    cat = pd.read_csv(ruta_catalogo, usecols=_COLS_CATALOGO).dropna(
        subset=["track_id", "track_name", "artists"]
    )
    rng = np.random.default_rng(42)

    # Seleccionar 250 canciones base y generar 1,000 reproducciones para que haya repeticiones reales en Top 10
    pool_canciones = cat.sample(min(250, len(cat)), random_state=42).copy()
    del cat
    indices_rep = rng.choice(pool_canciones.index, size=1000, replace=True)
    muestra = pool_canciones.loc[indices_rep].reset_index(drop=True)

    fechas = pd.date_range(end=pd.Timestamp.now(), periods=len(muestra), freq="45min")
    df_simulado = pd.DataFrame({
        "endTime": fechas,
        "artistName": muestra["artists"].astype(str).str.split(";").str[0].str.strip(),
        "trackName": muestra["track_name"].astype(str).str.strip(),
        "msPlayed": (
            muestra["duration_ms"] * rng.choice([0.05, 0.45, 0.95, 1.0, 1.7], size=len(muestra))
        ).astype(int),
        "track_id": muestra["track_id"].values,
        "duration_ms": muestra["duration_ms"].values,
        "tempo": muestra["tempo"].values,
        "energy": muestra["energy"].values,
        "danceability": muestra["danceability"].values,
    })

    # Inyectar un 8% de valores nulos simulados en atributos acústicos para demostrar la imputación de U3
    mask_nulos = rng.random(len(df_simulado)) < 0.08
    df_simulado.loc[mask_nulos, ["tempo", "energy", "danceability"]] = np.nan

    df_simulado["segundos_reproducidos"] = df_simulado["msPlayed"] / 1000.0
    df_simulado["duracion_cancion_seg"] = df_simulado["duration_ms"] / 1000.0
    df_simulado["hora"] = df_simulado["endTime"].dt.hour
    df_simulado["turno"] = np.where(
        (df_simulado["hora"] >= 6) & (df_simulado["hora"] <= 18),
        "Día (06:00 - 18:59)",
        "Noche (19:00 - 05:59)",
    )
    return df_simulado


def procesar_archivos_subidos(archivos_subidos, ruta_data="data"):
    """
    Lee archivos .zip o múltiples .json directamente en memoria RAM.
    Filtra estrictamente StreamingHistory_music_*.json e ignora archivos sensibles.
    """
    dataframes = []
    archivos_aceptados = []
    archivos_ignorados = []

    for archivo in archivos_subidos:
        nombre = archivo.name
        if nombre.lower().endswith(".zip"):
            try:
                archivo.seek(0)
                origen_zip = archivo  # el archivo subido ya es seekable: no hace falta copiarlo
            except Exception:
                origen_zip = io.BytesIO(archivo.read())
            with zipfile.ZipFile(origen_zip) as zf:
                for item in zf.namelist():
                    base_name = os.path.basename(item)
                    if not base_name or item.endswith("/"):
                        continue
                    if base_name.startswith("StreamingHistory_music_") and base_name.endswith(".json"):
                        with zf.open(item) as f:
                            data = json.load(f)
                            dataframes.append(pd.DataFrame(data))
                            archivos_aceptados.append(base_name)
                    else:
                        archivos_ignorados.append(base_name)
        elif nombre.startswith("StreamingHistory_music_") and nombre.endswith(".json"):
            data = json.load(archivo)
            dataframes.append(pd.DataFrame(data))
            archivos_aceptados.append(nombre)
        else:
            archivos_ignorados.append(nombre)

    if not dataframes:
        raise ValueError(
            "No se encontraron archivos válidos 'StreamingHistory_music_*.json' en tu selección."
        )

    df_unido = pd.concat(dataframes, ignore_index=True)
    del dataframes
    df_procesado = _enriquecer_con_catalogo(df_unido, ruta_data)
    del df_unido
    _liberar_memoria()
    return df_procesado, archivos_aceptados, archivos_ignorados


def detectar_anomalias_tukey(serie):
    """Unidad 2: Regla de Tukey (IQR) para detección de valores atípicos."""
    q1 = serie.quantile(0.25)
    q3 = serie.quantile(0.75)
    iqr = q3 - q1
    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr
    outliers = serie[(serie < lim_inf) | (serie > lim_sup)]
    return {
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "lim_inf": lim_inf,
        "lim_sup": lim_sup,
        "total_outliers": len(outliers),
        "pct_outliers": (len(outliers) / len(serie)) * 100 if len(serie) > 0 else 0,
    }


def limpiar_y_transformar(df, aplicar_capping=True, factor_iqr=1.5):
    """Unidad 3: Imputación por mediana, Capping (Winsorización) y Escalado."""
    df_limpio = df.copy()

    cols_imputar = ["tempo", "energy", "danceability", "duracion_cancion_seg"]
    for col in cols_imputar:
        if col in df_limpio.columns:
            mediana = df_limpio[col].median()
            df_limpio[col] = df_limpio[col].fillna(mediana)

    q1 = df_limpio["segundos_reproducidos"].quantile(0.25)
    q3 = df_limpio["segundos_reproducidos"].quantile(0.75)
    iqr = q3 - q1
    lim_inf = max(0.0, q1 - factor_iqr * iqr)
    lim_sup = q3 + factor_iqr * iqr

    if aplicar_capping:
        df_limpio["segundos_limpios"] = df_limpio["segundos_reproducidos"].clip(
            lower=lim_inf, upper=lim_sup
        )
    else:
        df_limpio["segundos_limpios"] = df_limpio["segundos_reproducidos"]

    df_limpio["pct_retencion"] = (
        (df_limpio["segundos_limpios"] / df_limpio["duracion_cancion_seg"]) * 100
    ).clip(0, 100)

    scaler_z = StandardScaler()
    scaler_mm = MinMaxScaler()

    features_cluster = ["segundos_limpios", "tempo", "energy", "danceability"]
    df_limpio[[f"{c}_z" for c in features_cluster]] = scaler_z.fit_transform(
        df_limpio[features_cluster]
    )
    df_limpio["tempo_minmax"] = scaler_mm.fit_transform(df_limpio[["tempo"]])

    return df_limpio, (lim_inf, lim_sup)


def ejecutar_inferencia(df_limpio):
    """Unidad 4: Prueba t de Student (IC 95%) y Regresión Lineal Simple."""
    grupo_dia = df_limpio[df_limpio["turno"].str.startswith("Día")]["segundos_limpios"]
    grupo_noche = df_limpio[df_limpio["turno"].str.startswith("Noche")]["segundos_limpios"]

    t_stat, p_val_t = stats.ttest_ind(grupo_dia, grupo_noche, equal_var=False)
    diff_medias = grupo_dia.mean() - grupo_noche.mean()
    se_diff = np.sqrt(
        (grupo_dia.var(ddof=1) / len(grupo_dia)) + (grupo_noche.var(ddof=1) / len(grupo_noche))
    )
    df_welch = (
        (grupo_dia.var(ddof=1) / len(grupo_dia) + grupo_noche.var(ddof=1) / len(grupo_noche)) ** 2
    ) / (
        ((grupo_dia.var(ddof=1) / len(grupo_dia)) ** 2) / (len(grupo_dia) - 1)
        + ((grupo_noche.var(ddof=1) / len(grupo_noche)) ** 2) / (len(grupo_noche) - 1)
    )
    ic_95 = stats.t.interval(0.95, df=df_welch, loc=diff_medias, scale=se_diff)

    reg = stats.linregress(df_limpio["duracion_cancion_seg"], df_limpio["segundos_limpios"])
    residuos = df_limpio["segundos_limpios"] - (
        reg.intercept + reg.slope * df_limpio["duracion_cancion_seg"]
    )

    return {
        "media_dia": grupo_dia.mean(),
        "media_noche": grupo_noche.mean(),
        "diff_medias": diff_medias,
        "t_stat": t_stat,
        "p_val_t": p_val_t,
        "ic_95": ic_95,
        "slope": reg.slope,
        "intercept": reg.intercept,
        "r_pearson": reg.rvalue,
        "r_squared": reg.rvalue**2,
        "p_val_reg": reg.pvalue,
        "residuos": residuos,
    }


_COLS_Z = ["segundos_limpios_z", "tempo_z", "energy_z", "danceability_z"]


def calcular_siluetas(df_limpio):
    """Unidad 5: coeficiente de silueta para k = 2..6 (no depende del k elegido en el slider)."""
    X = df_limpio[_COLS_Z].values

    if len(X) > 3000:
        idx_sample = np.random.default_rng(42).choice(len(X), 3000, replace=False)
        X_sil = X[idx_sample]
    else:
        X_sil = X

    k_rango = list(range(2, 7))
    siluetas = []
    for k in k_rango:
        km_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
        etiquetas_temp = km_temp.fit_predict(X_sil)
        siluetas.append(silhouette_score(X_sil, etiquetas_temp))

    return pd.DataFrame({"k": k_rango, "silueta": siluetas})


def segmentar_kmeans(df_limpio, k_seleccionado=3):
    """Unidad 5: segmentación K-Means con nombres dinámicos para el k elegido."""
    X = df_limpio[_COLS_Z].values

    km_final = KMeans(n_clusters=k_seleccionado, random_state=42, n_init=10)
    df_resultado = df_limpio.copy()
    df_resultado["cluster"] = km_final.fit_predict(X)

    # Ordenar clústeres de menor a mayor tiempo reproducido
    stats_cluster = (
        df_resultado.groupby("cluster")
        .agg(
            seg=("segundos_limpios", "mean"),
            ret=("pct_retencion", "mean"),
            bpm=("tempo", "mean"),
            ene=("energy", "mean"),
        )
        .sort_values("seg")
    )

    mapa_nombres = {}
    usados = set()

    for i, (cluster_id, fila) in enumerate(stats_cluster.iterrows()):
        if i == 0 and fila["ret"] < 30:
            etiqueta = "Skips / Exploración Rápida"
        elif i == len(stats_cluster) - 1 and fila["ret"] >= 75:
            etiqueta = "Inmersión Profunda / Favoritas"
        elif fila["bpm"] >= 140 and fila["ene"] >= 0.65:
            etiqueta = "Alta Energía / Ritmo Intenso"
        elif fila["bpm"] >= 140 and fila["ene"] < 0.65:
            etiqueta = "Tempo Acelerado / Melódico"
        elif fila["ene"] < 0.50:
            etiqueta = "Modo Chill / Ambiente Tranquilo"
        else:
            etiqueta = "Escucha Estándar / Casual"

        # Evitar nombres duplicados si dos clústeres caen en la misma categoría
        if etiqueta in usados:
            etiqueta = f"{etiqueta} (Variante {i + 1})"
        usados.add(etiqueta)

        mapa_nombres[cluster_id] = f"{i}: {etiqueta}"

    df_resultado["segmento_musical"] = df_resultado["cluster"].map(mapa_nombres)
    return df_resultado


def ejecutar_kmeans(df_limpio, k_seleccionado=3):
    """Unidad 5: Evaluación de Coeficiente de Silueta y Segmentación K-Means (misma salida de siempre)."""
    return segmentar_kmeans(df_limpio, k_seleccionado), calcular_siluetas(df_limpio)


class PipelineAnalitico:
    """
    Calcula cada resultado UNA sola vez y lo reutiliza en cada interacción.
    Antes la app repetía limpieza, inferencia y K-Means (5 ajustes + silueta) en cada clic o movimiento del slider.
    """

    _MAX_K_EN_MEMORIA = 2  # solo se conservan los 2 últimos k para no multiplicar el DataFrame en RAM

    def __init__(self, df_crudo):
        self.df_crudo = df_crudo
        self.df_limpio, self.limites = limpiar_y_transformar(
            df_crudo, aplicar_capping=True, factor_iqr=1.5
        )
        self._inferencia = None
        self._siluetas = None
        self._segmentos = OrderedDict()
        self._lock = threading.Lock()

    @property
    def inferencia(self):
        with self._lock:
            if self._inferencia is None:
                self._inferencia = ejecutar_inferencia(self.df_limpio)
            return self._inferencia

    @property
    def siluetas(self):
        with self._lock:
            if self._siluetas is None:
                self._siluetas = calcular_siluetas(self.df_limpio)
            return self._siluetas

    def segmentos(self, k):
        with self._lock:
            if k in self._segmentos:
                self._segmentos.move_to_end(k)
                return self._segmentos[k]
            df_seg = segmentar_kmeans(self.df_limpio, k_seleccionado=k)
            self._segmentos[k] = df_seg
            while len(self._segmentos) > self._MAX_K_EN_MEMORIA:
                self._segmentos.popitem(last=False)
            return df_seg


def obtener_top10_cluster(df_seg, segmento_seleccionado):
    """Obtiene las 10 canciones más escuchadas del clúster excluyendo pistas 'Unknown'."""
    sub = df_seg[df_seg["segmento_musical"] == segmento_seleccionado].copy()
    if sub.empty:
        return pd.DataFrame()

    # Filtrar canciones irreconocibles ('Unknown Track', 'Unknown Artist' o nulos)
    track_clean = sub["trackName"].fillna("").astype(str).str.strip().str.lower()
    artist_clean = sub["artistName"].fillna("").astype(str).str.strip().str.lower()

    mask_validos = (
        ~track_clean.isin(["", "unknown track", "unknown", "nan", "none"])
        & ~artist_clean.isin(["", "unknown artist", "unknown", "nan", "none"])
    )
    sub = sub[mask_validos]

    if sub.empty:
        return pd.DataFrame()

    if "track_id" not in sub.columns:
        sub["track_id"] = None

    top10 = (
        sub.groupby(["trackName", "artistName"], as_index=False)
        .agg(
            reproducciones=("segundos_limpios", "count"),
            tiempo_total_min=("segundos_limpios", lambda s: round(s.sum() / 60.0, 1)),
            retencion_pct=("pct_retencion", "mean"),
            bpm=("tempo", "mean"),
            track_id=("track_id", "first"),
        )
        .sort_values(by=["reproducciones", "tiempo_total_min"], ascending=False)
        .head(10)
    )
    return top10