"""
Sistema visual de Databeats.

Paleta tomada de la imagen de referencia (anillos ondulados en capas, degradado violeta -> naranja,
grano fino y bordes verdes):
    Bosque #0C1814 · Pino #11231D · Cresta #3F7F66 · Ultravioleta #34005E · Ciruela #A03761
    Mandarina #FF8549 · Marfil #FEFCFA
Tipografía: Unbounded (títulos y cifras) + Figtree (texto).
"""

import base64
import math
import random

# ----------------------------------------------------------------------------------------------
# Paleta compartida con las gráficas de Plotly
# ----------------------------------------------------------------------------------------------
COLOR = {
    "bosque": "#0C1814",
    "pino": "#11231D",
    "pino2": "#162B24",
    "linea": "#24423A",
    "cresta": "#3F7F66",
    "marfil": "#FEFCFA",
    "texto": "#E9EFEC",
    "tenue": "#9FB1A9",
    "mandarina": "#FF8549",
    "violeta": "#A98BFF",
    "coral": "#FF6B88",
    "menta": "#5FD0A5",
    "ambar": "#F4C15D",
    "azul": "#6AB0FF",
    "gris": "#8FA39A",
}
PALETA_SEGMENTOS = [
    COLOR["mandarina"], COLOR["violeta"], COLOR["coral"],
    COLOR["menta"], COLOR["ambar"], COLOR["azul"],
]
FUENTE_TEXTO = "Figtree, 'Segoe UI', system-ui, sans-serif"


# ----------------------------------------------------------------------------------------------
# Utilidades de HTML
# ----------------------------------------------------------------------------------------------
def minificar(html):
    """
    Quita sangrías y líneas en blanco. Markdown corta un bloque HTML en la primera línea vacía y
    trata lo que sigue (con sangría) como código, así que el HTML de la app siempre va compacto.
    """
    return " ".join(linea.strip() for linea in str(html).splitlines() if linea.strip())


_ICONOS = {  # trazos tipo Feather (MIT), 24x24
    "nota": '<path d="M9 18V5l12-2v13"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="16" r="3"/>',
    "repetir": '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/>'
               '<polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
    "objetivo": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "salir": '<line x1="7" y1="17" x2="17" y2="7"/><polyline points="7 7 17 7 17 17"/>',
    "saltar": '<polygon points="5 4 15 12 5 20 5 4"/><line x1="19" y1="5" x2="19" y2="19"/>',
    "rayo": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "luna": '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
    "audifonos": '<path d="M3 18v-6a9 9 0 0 1 18 0v6"/>'
                 '<path d="M21 19a2 2 0 0 1-2 2h-1a2 2 0 0 1-2-2v-3a2 2 0 0 1 2-2h3zM3 19a2 2 0 0 0 2 2h1a2 2 0 0 0 2-2v-3a2 2 0 0 0-2-2H3z"/>',
    "corazon": '<path d="M20.84 4.61a5.5 5.5 0 0 0-7.78 0L12 5.67l-1.06-1.06a5.5 5.5 0 0 0-7.78 7.78l1.06 1.06L12 21.23l7.78-7.78 1.06-1.06a5.5 5.5 0 0 0 0-7.78z"/>',
    "subir": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/>'
             '<line x1="12" y1="3" x2="12" y2="15"/>',
}


def ico(nombre, tam=16):
    """Icono lineal minimalista en SVG (hereda el color del texto)."""
    return (
        f'<svg class="ico" width="{tam}" height="{tam}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{_ICONOS[nombre]}</svg>'
    )


MARCA_SVG = (
    '<svg width="38" height="38" viewBox="0 0 36 36" aria-hidden="true">'
    '<circle cx="18" cy="18" r="18" fill="#FEFCFA"/>'
    '<rect x="9.4" y="18" width="3.8" height="8" rx="1.9" fill="#5E1B7A"/>'
    '<rect x="16.1" y="10" width="3.8" height="16" rx="1.9" fill="#A03761"/>'
    '<rect x="22.8" y="14.5" width="3.8" height="11.5" rx="1.9" fill="#E2693F"/>'
    "</svg>"
)


# ----------------------------------------------------------------------------------------------
# Anillos ondulados del hero (generados por código, sin imágenes externas)
# ----------------------------------------------------------------------------------------------
def _hex(c):
    return [int(c[i:i + 2], 16) for i in (1, 3, 5)]


def _mezcla(c1, c2, t):
    a, b = _hex(c1), _hex(c2)
    return "#%02x%02x%02x" % tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _contorno(cx, cy, radio, lobulos, amp, filo, fase):
    """Curva cerrada y suave con 'lóbulos'; `filo` (0-1) pasa de onda suave a festón de galleta."""
    n = lobulos * 8
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        suave = math.sin(lobulos * th + fase)
        festón = 2 * abs(math.sin((lobulos * th + fase) / 2)) - 1
        r = radio + amp * ((1 - filo) * suave + filo * festón)
        pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))

    def medio(p, q):
        return ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)

    d = "M%.0f %.0f" % medio(pts[-1], pts[0])
    for k in range(n):
        p, q = pts[k], pts[(k + 1) % n]
        m = medio(p, q)
        d += "Q%.0f %.0f %.0f %.0f" % (p[0], p[1], m[0], m[1])
    return d + "Z"


def _svg_anillos():
    ancho, alto, cx, cy = 1600, 700, 1390, 350
    rng = random.Random(7)
    anillos = [  # de afuera hacia adentro: radio, lóbulos, amplitud, filo
        (745, 8, 20, 0.00), (650, 10, 17, 0.00), (558, 12, 15, 0.10), (472, 14, 13, 0.20),
        (392, 17, 11, 0.40), (318, 20, 9, 0.55), (250, 24, 7, 0.70), (190, 28, 6, 0.85),
    ]
    defs, capas = [], []
    for i, (radio, lob, amp, filo) in enumerate(anillos):
        t = 1 - i / (len(anillos) - 1)  # 1 = anillo exterior, 0 = interior
        arriba = _mezcla("#34005E", "#101F1A", t ** 0.75)
        medio = _mezcla("#A03761", "#1A322C", t ** 0.8)
        abajo = _mezcla("#FF8549", "#2E5646", t ** 0.7)
        defs.append(
            f'<linearGradient id="g{i}" gradientUnits="userSpaceOnUse" x1="0" y1="120" x2="0" y2="590">'
            f'<stop offset="0" stop-color="{arriba}"/><stop offset=".55" stop-color="{medio}"/>'
            f'<stop offset="1" stop-color="{abajo}"/></linearGradient>'
        )
        d = _contorno(cx, cy, radio, lob, amp, filo, rng.uniform(0, 6.28))
        if t > 0.3:  # filo verde claro a la derecha de los anillos exteriores
            capas.append(
                f'<path d="{d}" transform="translate(7 0)" fill="none" stroke="#4E9A7B" '
                f'stroke-opacity="{0.20 + 0.25 * t:.2f}" stroke-width="2.4"/>'
            )
        capas.append(
            f'<path d="{d}" fill="url(#g{i})" stroke="#040A08" stroke-opacity=".30" stroke-width="11" '
            f'stroke-linejoin="round" paint-order="stroke"/>'
        )
    defs.append(
        '<radialGradient id="disco" cx=".38" cy=".3" r=".95"><stop offset="0" stop-color="#FFFFFF"/>'
        '<stop offset=".62" stop-color="#F8EEF3"/><stop offset="1" stop-color="#E4BDC9"/></radialGradient>'
        '<filter id="suave" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="16"/></filter>'
    )
    disco = (
        f'<circle cx="{cx}" cy="{cy + 14}" r="150" fill="#000" opacity=".45" filter="url(#suave)"/>'
        f'<circle cx="{cx}" cy="{cy}" r="150" fill="url(#disco)"/>'
        f'<rect x="{cx - 66}" y="{cy - 12}" width="36" height="68" rx="18" fill="#5E1B7A"/>'
        f'<rect x="{cx - 18}" y="{cy - 66}" width="36" height="122" rx="18" fill="#A03761"/>'
        f'<rect x="{cx + 30}" y="{cy - 36}" width="36" height="92" rx="18" fill="#E2693F"/>'
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ancho}" height="{alto}" viewBox="0 0 {ancho} {alto}">'
        f'<defs>{"".join(defs)}</defs>{"".join(capas)}{disco}</svg>'
    )


def _svg_grano():
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="180" height="180">'
        '<filter id="n"><feTurbulence type="fractalNoise" baseFrequency=".85" numOctaves="2" stitchTiles="stitch"/>'
        '<feColorMatrix values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .9 0"/></filter>'
        '<rect width="100%" height="100%" filter="url(#n)"/></svg>'
    )


def _uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


# ----------------------------------------------------------------------------------------------
# CSS global
# ----------------------------------------------------------------------------------------------
_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700&family=Unbounded:wght@400;500;600&display=swap');

:root{
  --bosque:#0C1814; --pino:#11231D; --pino2:#162B24; --linea:rgba(190,225,210,.11); --linea-fuerte:#24423A;
  --cresta:#3F7F66; --violeta:#34005E; --violeta-claro:#A98BFF; --ciruela:#A03761; --coral:#FF6B88;
  --mandarina:#FF8549; --marfil:#FEFCFA; --texto:#E9EFEC; --tenue:#9FB1A9;
  --display:'Unbounded','Trebuchet MS','Segoe UI',sans-serif;
  --cuerpo:'Figtree','Segoe UI',system-ui,sans-serif;
}

html, body, .stApp, [class*="css"]{ font-family:var(--cuerpo); }
.stApp{ background:var(--bosque); color:var(--texto); }
.stApp p, .stApp li, .stApp label{ font-family:var(--cuerpo); }
[data-testid="stIconMaterial"], span[class*="material-symbols"]{
  font-family:"Material Symbols Rounded" !important; font-feature-settings:"liga"; font-style:normal;
  letter-spacing:normal; text-transform:none; white-space:nowrap; flex:none;
}

/* ---------- Lienzo ---------- */
.block-container, [data-testid="stMainBlockContainer"]{
  padding:2.2rem 2.6rem 2rem 2.6rem !important; max-width:100% !important;
}
[data-testid="stMain"] [data-testid="stVerticalBlock"]{ gap:1.05rem; }
#MainMenu, footer{ visibility:hidden; }
[data-testid="stHeader"]{ background:transparent !important; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"]{ display:none !important; }

/* ---------- Barra lateral ---------- */
[data-testid="stSidebar"]{ background:#0A130F; border-right:1px solid var(--linea); }
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{ padding:0; }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"]{ padding:1.6rem 1.2rem 1.4rem 1.2rem !important; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{ gap:.3rem; }

@media (min-width:900px){
  [data-testid="stHeader"]{ height:0 !important; min-height:0 !important; pointer-events:none; }
  [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"],
  [data-testid="collapsedControl"]{ display:none !important; }
  section[data-testid="stSidebar"]{
    transform:none !important; visibility:visible !important;
    width:290px !important; min-width:290px !important; max-width:290px !important;
  }
}

.marca{ display:flex; align-items:center; gap:12px; margin-bottom:2px; }
.marca-nombre{ font:600 19px/1 var(--display); color:var(--marfil); letter-spacing:-.02em; }
.marca-sub{ font-size:12.5px; color:var(--tenue); margin:6px 0 26px 50px; }
.etiqueta-lateral{ font:600 12.5px/1 var(--cuerpo); color:var(--tenue); margin:26px 0 10px 4px; letter-spacing:.01em; }

/* ---------- Botones (todos en píldora, salvo la navegación) ---------- */
.stButton > button, [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"]{
  width:100%; min-height:40px; border-radius:999px; padding:0 18px; font:600 13.5px var(--cuerpo);
  transition:background .16s ease, border-color .16s ease, color .16s ease, box-shadow .16s ease;
}
.stButton > button p{ margin:0; font:inherit; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"]{
  background:var(--marfil); color:#0C1814; border:1px solid var(--marfil);
}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover{
  background:#FFFFFF; color:#0C1814; border-color:#FFFFFF; box-shadow:0 0 0 4px rgba(255,133,73,.28);
}
.stButton > button[kind="secondary"], button[data-testid="stBaseButton-secondary"]{
  background:transparent; color:var(--texto); border:1px solid var(--linea-fuerte);
}
.stButton > button[kind="secondary"]:hover, button[data-testid="stBaseButton-secondary"]:hover{
  background:rgba(255,255,255,.04); border-color:var(--cresta); color:var(--marfil);
}
.stButton > button:disabled{ opacity:.38; }
.stButton > button:focus-visible, [data-testid="stFileUploaderDropzone"] button:focus-visible{
  outline:2px solid var(--mandarina); outline-offset:3px; box-shadow:none;
}

/* Navegación lateral */
[class*="st-key-nav_"] .stButton > button{
  justify-content:flex-start !important; text-align:left; gap:12px; border-radius:14px; min-height:44px; padding:0 14px;
  background:transparent !important; border:1px solid transparent !important; color:#C3D0CA !important; box-shadow:none !important;
}
[class*="st-key-nav_"] .stButton > button:hover{ background:rgba(255,255,255,.05) !important; color:var(--marfil) !important; border-color:transparent !important; }
[class*="st-key-nav_"] .stButton > button[kind="primary"], [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]{
  background:rgba(255,133,73,.13) !important; color:var(--marfil) !important;
  box-shadow:inset 3px 0 0 var(--mandarina) !important;
}
[class*="st-key-nav_"] [data-testid="stIconMaterial"]{ color:var(--tenue); font-size:21px; }
[class*="st-key-nav_"] button[kind="primary"] [data-testid="stIconMaterial"],
[class*="st-key-nav_"] button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"]{ color:var(--mandarina); }

/* Botones de subvista del Informe: píldoras compactas */
[class*="st-key-btn_inf_"] .stButton > button{ min-height:42px; font-size:13.5px; }

/* ---------- Subida de historial ---------- */
.st-key-panel_subida{
  border:1px solid var(--linea); border-radius:22px; padding:16px 14px 14px 14px;
  background:linear-gradient(170deg, rgba(52,0,94,.26) 0%, rgba(17,35,29,.9) 58%);
}
.st-key-panel_subida [data-testid="stHorizontalBlock"]{ gap:.5rem; }
.st-key-panel_subida .stButton > button{ padding:0 10px; font-size:13px; gap:6px; }
.panel-subida-titulo{ display:flex; align-items:center; gap:9px; font:600 13.5px var(--cuerpo); color:var(--marfil); }
.panel-subida-titulo .ico{ color:var(--mandarina); }
.panel-subida-nota{ font-size:12px; line-height:1.5; color:var(--tenue); margin:6px 0 12px 0; }
[data-testid="stFileUploader"] section, [data-testid="stFileUploaderDropzone"]{
  border:1.5px dashed rgba(255,133,73,.5) !important; border-radius:16px !important;
  background:rgba(12,24,20,.72) !important; padding:18px 12px !important;
  flex-direction:column !important; align-items:center !important; gap:12px !important; text-align:center;
  transition:border-color .16s ease, background .16s ease;
}
[data-testid="stFileUploaderDropzone"]:hover{ border-color:var(--mandarina) !important; background:rgba(255,133,73,.07) !important; }
[data-testid="stFileUploaderDropzoneInstructions"]{ flex-direction:column; align-items:center; gap:4px; text-align:center; }
[data-testid="stFileUploaderDropzoneInstructions"] span:first-of-type{ font-size:0 !important; line-height:0; }
[data-testid="stFileUploaderDropzoneInstructions"] span:first-of-type::before{
  content:"Arrastra aquí tu historial"; font:600 13.5px/1.4 var(--cuerpo); color:var(--marfil); display:block;
}
[data-testid="stFileUploaderDropzoneInstructions"] small{ font-size:0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] small::after{
  content:"Hasta 200 MB por archivo · ZIP o JSON"; font:400 11.5px/1.4 var(--cuerpo); color:var(--tenue);
}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]{
  font-size:0 !important; min-height:36px; border-radius:999px; padding:0 18px; background:transparent;
  border:1px solid var(--cresta); color:var(--marfil);
}
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]::after{ content:"Examinar archivos"; font:600 12.5px var(--cuerpo); }
[data-testid="stFileUploaderDropzone"] button[data-testid="stBaseButton-secondary"]:hover{ background:var(--marfil); color:#0C1814; border-color:var(--marfil); }
[data-testid="stFileUploaderFile"]{ border-radius:12px; background:rgba(255,255,255,.04); max-width:100%; }
[data-testid="stFileUploaderDeleteBtn"] button{ width:auto; min-height:0; padding:4px; border:none; background:transparent; font-size:inherit !important; }
[data-testid="stFileUploaderDeleteBtn"] button::after{ content:none !important; }
.st-key-nt{ position:absolute; width:0; height:0; overflow:hidden; }
.estado-fuente{
  display:flex; align-items:center; gap:9px; font-size:12px; color:var(--tenue); margin:12px 2px 4px 2px;
}
.estado-fuente::before{ content:""; width:8px; height:8px; border-radius:50%; background:var(--cresta); flex:none; }
.estado-fuente.activo{ color:var(--marfil); }
.estado-fuente.activo::before{ background:var(--mandarina); box-shadow:0 0 0 4px rgba(255,133,73,.2); }

/* Control deslizante, selector y radios */
[data-testid="stSlider"] label p, [data-testid="stSelectbox"] label p{ font:500 13px var(--cuerpo); color:var(--tenue); }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"]{ color:var(--tenue); }
div[data-baseweb="select"] > div{ background:var(--pino) !important; border:1px solid var(--linea-fuerte) !important; border-radius:14px !important; min-height:46px; }
div[data-baseweb="select"] > div:hover{ border-color:var(--cresta) !important; }

div[role="radiogroup"]{ gap:8px !important; flex-wrap:wrap; }
div[role="radiogroup"] > label{
  background:transparent; border:1px solid var(--linea-fuerte); border-radius:999px; padding:7px 16px !important;
  margin:0 !important; transition:background .16s ease, border-color .16s ease; cursor:pointer;
}
div[role="radiogroup"] > label:hover{ border-color:var(--cresta); background:rgba(255,255,255,.03); }
div[role="radiogroup"] > label > div:first-child{ display:none !important; }
div[role="radiogroup"] > label p{ font:600 13px var(--cuerpo); color:var(--texto); margin:0; }
div[role="radiogroup"] > label:has(input:checked){ background:var(--marfil); border-color:var(--marfil); }
div[role="radiogroup"] > label:has(input:checked) p{ color:#0C1814; }
div[role="radiogroup"] > label:has(input:focus-visible){ outline:2px solid var(--mandarina); outline-offset:3px; }

/* Gráficas: cada una vive en su propio panel */
[data-testid="stPlotlyChart"]{
  background:var(--pino); border:1px solid var(--linea); border-radius:22px; padding:12px 10px 4px 10px; overflow:hidden;
}

/* ---------- Encabezado de sección ---------- */
.cab-seccion{ display:flex; align-items:flex-end; justify-content:space-between; gap:24px; flex-wrap:wrap; margin-bottom:6px; }
.cab-titulo{ font:500 clamp(22px,2vw,28px)/1.15 var(--display); color:var(--marfil); letter-spacing:-.02em; margin:0; }
.cab-sub{ font-size:14px; color:var(--tenue); margin-top:8px; max-width:68ch; line-height:1.5; }
.chip-fuente{
  display:inline-flex; align-items:center; gap:9px; font:500 12.5px var(--cuerpo); color:var(--texto);
  border:1px solid var(--linea-fuerte); border-radius:999px; padding:7px 14px; background:rgba(255,255,255,.03);
}
.chip-fuente::before{ content:""; width:7px; height:7px; border-radius:50%; background:var(--mandarina); }

.bloque-titulo{ display:flex; align-items:center; gap:10px; font:500 17px var(--display); color:var(--marfil); letter-spacing:-.01em; margin:10px 0 2px 0; }
.bloque-titulo .ico{ color:var(--mandarina); }

/* ---------- Hero del Lobby ---------- */
.hero{
  position:relative; overflow:hidden; isolation:isolate; border-radius:30px; min-height:340px;
  padding:48px 52px; margin-bottom:10px; background:#0E1D18; border:1px solid var(--linea);
  display:flex; align-items:center;
}
.hero::before{
  content:""; position:absolute; inset:0; z-index:-3;
  background:url("__ANILLOS__") right center / auto 142% no-repeat;
}
.hero::after{
  content:""; position:absolute; inset:0; z-index:-1;
  background:linear-gradient(90deg, rgba(12,24,20,.97) 0%, rgba(12,24,20,.82) 30%, rgba(12,24,20,0) 58%);
}
.hero-grano{
  position:absolute; inset:0; z-index:-2; pointer-events:none; opacity:.30; mix-blend-mode:overlay;
  background:url("__GRANO__");
}
.hero-contenido{ max-width:580px; }
.hero-insignia{
  display:inline-flex; align-items:center; gap:9px; font:600 12.5px var(--cuerpo); color:var(--texto);
  border:1px solid rgba(254,252,250,.22); background:rgba(254,252,250,.06); border-radius:999px; padding:6px 14px; margin-bottom:20px;
}
.hero-insignia::before{ content:""; width:7px; height:7px; border-radius:50%; background:var(--mandarina); }
.hero-titulo{ font:500 clamp(21px,2.15vw,31px)/1.28 var(--display); color:var(--marfil); letter-spacing:-.02em; margin:0 0 16px 0; }
.hero-desc{ font-size:15px; line-height:1.62; color:#C7D3CD; max-width:56ch; }
@media (max-width:900px){
  .hero{ padding:32px 24px; }
  .hero::before{ background-position:140% center; opacity:.55; }
}

/* ---------- Carrusel ---------- */
@keyframes girar{ from{ transform:translateX(0); } to{ transform:translateX(-50%); } }
.carrusel{
  overflow:hidden; width:100%; padding:10px 0 6px 0;
  -webkit-mask-image:linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent);
  mask-image:linear-gradient(90deg, transparent, #000 4%, #000 96%, transparent);
}
.carrusel-pista{ display:flex; width:max-content; animation:girar 42s linear infinite; }
.carrusel:hover .carrusel-pista{ animation-play-state:paused; }
.disco{ width:158px; margin-right:20px; flex:none; text-decoration:none !important; color:inherit !important; }
.disco-img, .disco-vacio{
  width:158px; height:158px; border-radius:18px; display:block; object-fit:cover; margin-bottom:11px;
  background:var(--pino2); transition:transform .22s ease, box-shadow .22s ease;
}
.disco-vacio{
  background:
    radial-gradient(circle at 50% 50%, #FEFCFA 0 13%, transparent 14%),
    repeating-radial-gradient(circle at 50% 50%, #3B1466 0 9px, #1A322C 9px 18px);
}
.disco:hover .disco-img, .disco:hover .disco-vacio{ transform:translateY(-5px); box-shadow:0 14px 28px -10px rgba(255,133,73,.45); }
.disco:focus-visible{ outline:2px solid var(--mandarina); outline-offset:4px; border-radius:18px; }
.disco-nombre{ font:600 13.5px var(--cuerpo); color:var(--marfil); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.disco-artista{ font-size:12.5px; color:var(--tenue); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; margin-top:2px; }
@media (prefers-reduced-motion:reduce){
  .carrusel-pista{ animation:none; }
  .carrusel{ overflow-x:auto; -webkit-mask-image:none; mask-image:none; }
}

/* ---------- Paneles ---------- */
.panel{ background:var(--pino); border:1px solid var(--linea); border-radius:22px; padding:22px 24px; }
.panel-titulo{ font:500 14.5px/1.3 var(--display); color:var(--marfil); letter-spacing:-.01em; margin-bottom:10px; }
.panel-titulo.acento{ color:var(--mandarina); }
.panel-texto{ font-size:13.5px; line-height:1.6; color:#C9D5CF; margin-bottom:12px; }
.panel-sub{ font:600 13px var(--cuerpo); color:var(--marfil); margin:4px 0 6px 0; }
.panel-lista{ font-size:13px; line-height:1.6; color:#B5C4BD; padding-left:18px; margin:0; }
.panel-lista li{ margin-bottom:4px; }
.panel-inset{ background:rgba(255,133,73,.07); border:1px solid rgba(255,133,73,.24); border-radius:16px; padding:14px 16px; }
.panel-inset .panel-lista{ color:#F0D8CB; }
.panel-cifras{ background:rgba(255,255,255,.045); border-radius:14px; padding:12px 15px; font-size:13px; line-height:1.9; margin-bottom:12px; }
.stApp code, .panel code{ background:rgba(255,255,255,.08); color:#FFD9C4; padding:2px 7px; border-radius:7px; font-size:.9em; }

.rejilla-3{ display:grid; grid-template-columns:repeat(3,1fr); gap:16px; }
@media (max-width:900px){ .rejilla-3{ grid-template-columns:1fr; } }
.nota{ background:var(--pino); border:1px solid var(--linea); border-radius:22px; padding:22px 24px; }
.nota-marca{ display:flex; align-items:center; gap:10px; font:500 14px var(--display); margin-bottom:10px; letter-spacing:-.01em; }
.nota-marca::before{ content:""; width:11px; height:11px; border-radius:50%; background:currentColor; flex:none; }
.nota-titulo{ font:600 15px var(--cuerpo); color:var(--marfil); margin-bottom:4px; }
.nota-texto{ font-size:13px; line-height:1.55; color:var(--tenue); }

/* ---------- Indicadores ---------- */
.banda-kpi{
  display:grid; grid-template-columns:repeat(4,1fr); background:var(--pino);
  border:1px solid var(--linea); border-radius:24px; overflow:hidden;
}
.kpi{ padding:22px 26px; border-left:1px solid var(--linea); }
.kpi:first-child{ border-left:none; }
.kpi-etq{ font-size:13px; color:var(--tenue); margin-bottom:10px; }
.kpi-val{ font:500 clamp(22px,2vw,29px)/1.1 var(--display); color:var(--marfil); letter-spacing:-.02em; }
.kpi-pie{ font-size:12px; color:var(--tenue); margin-top:12px; display:flex; align-items:center; gap:8px; }
.kpi-pie::before{ content:""; width:6px; height:6px; border-radius:50%; background:var(--mandarina); flex:none; }
@media (max-width:900px){
  .banda-kpi{ grid-template-columns:repeat(2,1fr); }
  .kpi:nth-child(3){ border-left:none; }
  .kpi:nth-child(n+3){ border-top:1px solid var(--linea); }
}

.tabla-comp{ width:100%; border-collapse:collapse; font-size:13px; background:var(--pino); border:1px solid var(--linea); border-radius:18px; overflow:hidden; }
.tabla-comp th{ text-align:left; font:600 12.5px var(--cuerpo); color:var(--tenue); padding:11px 16px; border-bottom:1px solid var(--linea); }
.tabla-comp td{ padding:10px 16px; color:var(--texto); border-bottom:1px solid rgba(190,225,210,.06); font-variant-numeric:tabular-nums; }
.tabla-comp tr:last-child td{ border-bottom:none; }
.tabla-comp td:nth-child(n+2), .tabla-comp th:nth-child(n+2){ text-align:right; }
.tabla-comp td:last-child{ color:var(--mandarina); font-weight:600; }

.pearson{ display:flex; align-items:center; gap:14px; margin:2px 0 12px 0; flex-wrap:wrap; }
.pearson-r{ font:500 40px/1 var(--display); color:var(--mandarina); letter-spacing:-.03em; }
.pearson-chip{ background:rgba(255,133,73,.15); color:#FFB98F; padding:5px 12px; border-radius:999px; font:600 12px var(--cuerpo); }

/* ---------- Recomendación y tarjetas de canciones ---------- */
.rec{
  display:flex; gap:14px; align-items:flex-start; background:var(--pino); border:1px solid rgba(255,133,73,.32);
  border-radius:20px; padding:16px 20px; font-size:13.5px; line-height:1.6; color:#DCE5E0;
}
.rec-ico{ flex:none; width:34px; height:34px; border-radius:50%; display:grid; place-items:center; background:rgba(255,133,73,.15); color:var(--mandarina); }
.rec b{ color:var(--marfil); }
.cancion{ background:var(--pino); border:1px solid var(--linea); border-radius:20px; padding:10px 10px 12px 10px; }
.cancion-img, .cancion-vacio{ width:100%; aspect-ratio:5/4; object-fit:cover; border-radius:13px; display:block; margin-bottom:10px; background:var(--pino2); }
.cancion-vacio{
  background:
    radial-gradient(circle at 50% 50%, #FEFCFA 0 10%, transparent 11%),
    repeating-radial-gradient(circle at 50% 50%, #3B1466 0 8px, #1A322C 8px 16px);
}
.cancion-nombre{ font:600 13px var(--cuerpo); color:var(--marfil); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding:0 4px; }
.cancion-artista{ font-size:12px; color:var(--tenue); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding:0 4px; margin-top:1px; }
.cancion-datos{ display:flex; gap:14px; font-size:12px; color:#C9D5CF; margin:9px 4px 11px 4px; }
.cancion-datos span{ display:inline-flex; align-items:center; gap:5px; }
.cancion-datos .ico{ color:var(--mandarina); }
.cancion-enlace{
  display:flex; align-items:center; justify-content:center; gap:7px; margin:0 2px; border:1px solid var(--cresta); border-radius:999px;
  padding:7px 0; font:600 12px var(--cuerpo); color:var(--marfil) !important; text-decoration:none !important;
  transition:background .16s ease, color .16s ease, border-color .16s ease;
}
.cancion-enlace:hover{ background:var(--marfil); color:#0C1814 !important; border-color:var(--marfil); }
.cancion-enlace:focus-visible{ outline:2px solid var(--mandarina); outline-offset:3px; }

/* ---------- Dashboard ---------- */
.grupo{ display:flex; align-items:baseline; gap:14px; margin:20px 0 2px 0; padding-top:20px; border-top:1px solid var(--linea); }
.grupo:first-of-type{ border-top:none; padding-top:0; margin-top:6px; }
.grupo-titulo{ font:500 16px var(--display); color:var(--marfil); letter-spacing:-.01em; }

/* ---------- Pie ---------- */
.pie-id{ display:flex; justify-content:flex-end; margin-top:18px; }
.pie-id-caja{
  display:inline-flex; flex-wrap:wrap; align-items:center; gap:8px 14px; font-size:12px; color:var(--texto);
  border:1px solid var(--linea-fuerte); border-radius:999px; padding:8px 20px; background:rgba(255,255,255,.03);
}
.pie-id-caja i{ width:4px; height:4px; border-radius:50%; background:var(--mandarina); display:inline-block; }
"""


def css():
    """CSS listo para inyectar (incluye los anillos del hero y el grano como imágenes incrustadas)."""
    return "<style>" + _CSS.replace("__ANILLOS__", _uri(_svg_anillos())).replace("__GRANO__", _uri(_svg_grano())) + "</style>"
