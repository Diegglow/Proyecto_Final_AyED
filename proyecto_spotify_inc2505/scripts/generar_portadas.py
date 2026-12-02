"""
OPCIONAL: precalcula las portadas de las canciones del modo demo y las guarda en data/portadas_cache.json.
Con ese archivo en el repositorio, el Lobby y "Conocer más" del modo demo cargan sin consultar internet.

Uso (desde la carpeta del proyecto, con internet):
    python scripts/generar_portadas.py
Luego sube data/portadas_cache.json a tu repositorio de git.
"""
import json
import os
import sys
import time

import requests

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
from src.procesamiento import cargar_desde_disco  # noqa: E402

DATA = os.path.join(RAIZ, "data")
SALIDA = os.path.join(DATA, "portadas_cache.json")


def main():
    df = cargar_desde_disco(DATA)
    ids = [t for t in df["track_id"].dropna().astype(str).unique() if t.strip()]
    print(f"{len(ids)} canciones del modo demo")
    sesion = requests.Session()
    sesion.headers["User-Agent"] = "Mozilla/5.0"
    previo = json.load(open(SALIDA, encoding="utf-8")) if os.path.exists(SALIDA) else {}
    for i, tid in enumerate(ids, 1):
        if tid in previo:
            continue
        try:
            r = sesion.get("https://open.spotify.com/oembed",
                           params={"url": f"https://open.spotify.com/track/{tid}"}, timeout=5)
            url = r.json().get("thumbnail_url") if r.status_code == 200 else None
            if url:
                previo[tid] = url
        except Exception:
            pass
        if i % 25 == 0:
            print(f"  {i}/{len(ids)}")
        time.sleep(0.15)
    with open(SALIDA, "w", encoding="utf-8") as f:
        json.dump(previo, f)
    print(f"Guardadas {len(previo)} portadas en {SALIDA}")


if __name__ == "__main__":
    main()
