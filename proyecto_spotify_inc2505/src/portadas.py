"""
Obtención de portadas de canciones (carrusel del Lobby y "Conocer más" del Informe).

Por qué existe este módulo
--------------------------
Las imágenes NO se guardan en el servidor: el navegador las descarga directo del CDN de Spotify / Apple.
Lo que sí consume recursos de Render es la forma de OBTENER la URL de cada portada. Antes:
  * cada petición abría una conexión HTTPS nueva (handshake TLS cada vez),
  * se creaba un ThreadPoolExecutor nuevo en cada ejecución de la página,
  * la página esperaba hasta 3 s + 3 s por canción (oEmbed y luego iTunes) sin un tope global,
  * un fallo momentáneo se guardaba en caché 24 h (la canción se quedaba sin portada todo el día),
  * la caché no tenía límite de tamaño.

Ahora:
  * una sola sesión HTTP con conexiones reutilizables (keep-alive),
  * un único grupo de hilos compartido por todo el servidor,
  * la página espera como máximo `espera` segundos; lo que no alcance a llegar se muestra como
    marcador y aparece en la siguiente interacción (ya queda en caché),
  * los fallos se recuerdan solo unos minutos,
  * caché LRU de tamaño fijo y lectura opcional de `data/portadas_cache.json` (portadas precalculadas),
  * `precargar()` permite traer en segundo plano las portadas del siguiente segmento sin bloquear.
"""

import json
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, wait

import requests
from requests.adapters import HTTPAdapter

_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
_TIMEOUT = (2, 3)  # (conexión, lectura) en segundos


def _texto_valido(valor):
    if valor is None:
        return None
    t = str(valor).strip()
    return t if t and t.lower() not in ("nan", "none") else None


class GestorPortadas:
    def __init__(self, ruta_precalculadas=None, max_items=800, hilos=6,
                 ttl_ok=7 * 86400, ttl_fallo=300):
        self._cache = OrderedDict()  # clave -> (url | None, expira)
        self._pendientes = {}        # clave -> Future
        self._lock = threading.Lock()
        self._max_items = max_items
        self._ttl_ok = ttl_ok
        self._ttl_fallo = ttl_fallo
        self._pool = ThreadPoolExecutor(max_workers=hilos, thread_name_prefix="portadas")
        self._http = requests.Session()
        adaptador = HTTPAdapter(pool_connections=4, pool_maxsize=hilos + 2, max_retries=0)
        self._http.mount("https://", adaptador)
        self._http.headers.update(_HEADERS)
        self._cargar_precalculadas(ruta_precalculadas)

    # ------------------------------------------------------------------ caché
    @staticmethod
    def _clave(track_id, track_name, artist_name):
        tid = _texto_valido(track_id)
        if tid:
            return ("id", tid)
        return ("q", str(track_name).strip().lower(), str(artist_name).strip().lower())

    def _leer(self, clave):
        with self._lock:
            item = self._cache.get(clave)
            if item is None:
                return False, None
            url, expira = item
            if expira < time.time():
                del self._cache[clave]
                return False, None
            self._cache.move_to_end(clave)
            return True, url

    def _guardar(self, clave, url):
        ttl = self._ttl_ok if url else self._ttl_fallo
        with self._lock:
            self._cache[clave] = (url, time.time() + ttl)
            self._cache.move_to_end(clave)
            while len(self._cache) > self._max_items:
                self._cache.popitem(last=False)

    def _cargar_precalculadas(self, ruta):
        """Lee data/portadas_cache.json ({track_id: url}) si existe; esas canciones no requieren red."""
        if not ruta or not os.path.exists(ruta):
            return
        try:
            with open(ruta, encoding="utf-8") as f:
                datos = json.load(f)
        except Exception:
            return
        vigencia = time.time() + 365 * 86400
        for tid, url in datos.items():
            if tid and url:
                self._cache[("id", str(tid))] = (url, vigencia)
        self._max_items = max(self._max_items, len(self._cache) + 200)

    # ------------------------------------------------------------------ red
    def _consultar(self, track_id, track_name, artist_name):
        tid = _texto_valido(track_id)
        if tid:
            try:
                r = self._http.get(
                    "https://open.spotify.com/oembed",
                    params={"url": f"https://open.spotify.com/track/{tid}"},
                    timeout=_TIMEOUT,
                )
                if r.status_code == 200:
                    miniatura = r.json().get("thumbnail_url")
                    if miniatura:
                        return miniatura
            except Exception:
                pass

        try:
            r = self._http.get(
                "https://itunes.apple.com/search",
                params={"term": f"{track_name} {artist_name}", "entity": "song", "limit": 1},
                timeout=_TIMEOUT,
            )
            if r.status_code == 200:
                resultados = r.json().get("results", [])
                if resultados:
                    arte = resultados[0].get("artworkUrl100", "")
                    if arte:
                        # 300 px bastan para tarjetas de ~160 px (incluso en pantallas retina)
                        return arte.replace("100x100bb", "300x300bb")
        except Exception:
            pass
        return None

    def _trabajo(self, clave, track_id, track_name, artist_name):
        try:
            url = self._consultar(track_id, track_name, artist_name)
            self._guardar(clave, url)
            return url
        finally:
            with self._lock:
                self._pendientes.pop(clave, None)

    def _lanzar(self, clave, track_id, track_name, artist_name):
        """Envía la consulta al grupo de hilos (una sola vez por canción aunque la pidan varios)."""
        with self._lock:
            futuro = self._pendientes.get(clave)
            if futuro is None:
                futuro = self._pool.submit(self._trabajo, clave, track_id, track_name, artist_name)
                self._pendientes[clave] = futuro
            return futuro

    # ------------------------------------------------------------------ API
    def obtener_lote(self, canciones, espera=4.5):
        """
        canciones: lista de (track_id, track_name, artist_name).
        Devuelve una lista de URLs (o None) en el mismo orden. Nunca espera más de `espera` s en total.
        """
        resultados = [None] * len(canciones)
        faltantes = []  # (indice, clave, futuro)
        for i, (tid, tname, aname) in enumerate(canciones):
            clave = self._clave(tid, tname, aname)
            hay, url = self._leer(clave)
            if hay:
                resultados[i] = url
            else:
                faltantes.append((i, clave, self._lanzar(clave, tid, tname, aname)))

        if faltantes:
            wait([f for _, _, f in faltantes], timeout=espera)
            for i, clave, futuro in faltantes:
                if futuro.done() and not futuro.cancelled():
                    try:
                        resultados[i] = futuro.result()
                    except Exception:
                        resultados[i] = None
        return resultados

    def precargar(self, canciones):
        """Trae portadas en segundo plano, sin bloquear la página (para el siguiente segmento, por ejemplo)."""
        for tid, tname, aname in canciones:
            clave = self._clave(tid, tname, aname)
            hay, _ = self._leer(clave)
            if not hay:
                self._lanzar(clave, tid, tname, aname)

    def tamano_cache(self):
        with self._lock:
            return len(self._cache)
