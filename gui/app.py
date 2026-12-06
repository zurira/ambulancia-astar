"""gui/app.py – Visualizador de rutas de ambulancia con A*-LR.

Uso:  python -m gui.app
Clic en mapa : cerrar/abrir calle  |  Rueda : zoom  |  Ctrl+S : PNG  |  Esc : salir

Comportamiento de la animación:
  - Reproducir : avanza automáticamente a la velocidad configurada
  - Pausa      : detiene la animación; la ruta NO aparece hasta terminar
  - Paso       : avanza exactamente 1 evento por clic
  - Reset      : borra la animación y vuelve al inicio
  - La ruta final (rojo/azul) solo aparece cuando la animación llega al último evento
"""
from __future__ import annotations
import math, time
from dataclasses import dataclass, field
from typing import Optional
import pygame
from core.generator import generate_scenario, generate_queries
from core.landmarks import preprocess as compute_preprocess
from core.model import GRID_SEP, Preprocess, Query, Scenario, Solution, decode_state
from core.search import search

# ══════════════════════════════════════════════════════════════════════════════
# LAYOUT
# ══════════════════════════════════════════════════════════════════════════════
WIN_W, WIN_H = 1440, 860
LEFT_W  = 234
RIGHT_W = 272
MAP_X0  = LEFT_W + 3
MAP_Y0  = 3
MAP_W   = WIN_W - LEFT_W - RIGHT_W - 9
MAP_H   = WIN_H - 6
RIGHT_X = MAP_X0 + MAP_W + 3
FPS     = 60

# ══════════════════════════════════════════════════════════════════════════════
# PALETA
# ══════════════════════════════════════════════════════════════════════════════
BG      = (18,  20,  26)
PANEL   = (28,  30,  40)
BORDER  = (60,  65,  85)
TEXT    = (220, 222, 235)
DIM     = (120, 125, 148)
ACCENT  = (72,  156, 255)
BTN     = (42,  46,  62)
BTNHOV  = (58,  65,  90)
BTNON   = (72,  156, 255)
MAPBG   = (14,  16,  22)

ROAD_LO = (45,  95,  55)
ROAD_MD = (190, 145,  25)
ROAD_HI = (200,  45,  40)
AVE_T   = (70,  110, 190)
CLOSED  = (65,  65,  72)
CLOSEDX = (180,  50,  50)

C_BASE  = (40,  220, 120)
C_PAT   = (255, 200,  40)
C_HOSP  = (80,  180, 255)

# Colores animación (etapa 0 / etapa 1)
FRONT0  = (255, 230,  40);  FRONT1 = (160, 255, 100)   # frontera  — amarillo / verde
EXPD0   = (255, 100,  10);  EXPD1  = (255, 170,  60)   # expandido — naranja vivo
DISC0   = (80,   80,  95);  DISC1  = (60,   68,  90)   # descartado — gris
PATH0   = (255,  60,  40);  PATH1  = (40,  190, 255)   # ruta — rojo / azul

GOOD    = (80,  220,  80)
BAD     = (220,  60,  60)

# ══════════════════════════════════════════════════════════════════════════════
# UTILIDADES
# ══════════════════════════════════════════════════════════════════════════════
def lerp(a, b, t):
    t = max(0., min(1., t))
    return tuple(int(a[i] + (b[i]-a[i])*t) for i in range(3))

def road_col(mv, mlo, mhi, avenue):
    t = 0. if mhi <= mlo else (mv-mlo)/(mhi-mlo)
    c = lerp(ROAD_LO, ROAD_MD, t*2) if t < .5 else lerp(ROAD_MD, ROAD_HI, (t-.5)*2)
    return lerp(c, AVE_T, .35) if avenue else c

def seg_d2(px, py, ax, ay, bx, by):
    dx, dy = bx-ax, by-ay
    if not dx and not dy:
        return (px-ax)**2 + (py-ay)**2
    t = max(0., min(1., ((px-ax)*dx + (py-ay)*dy) / (dx*dx+dy*dy)))
    return (px-ax-t*dx)**2 + (py-ay-t*dy)**2

def ev_col(etype, stage):
    s = min(stage, 1)
    if etype == "generado":  return (FRONT0, FRONT1)[s]
    if etype == "expandido": return (EXPD0,  EXPD1)[s]
    if etype in ("descartado_cerrado", "descartado_sin_mejora"):
        return (DISC0, DISC1)[s]
    return None

# ══════════════════════════════════════════════════════════════════════════════
# VIEWPORT
# ══════════════════════════════════════════════════════════════════════════════
class VP:
    def __init__(self, graph, x0, y0, w, h):
        self.x0 = x0; self.y0 = y0; self.w = w; self.h = h
        self.zoom = 1.0; self._px = 0.0; self._py = 0.0
        xs, ys = graph.xs, graph.ys
        self._wx0 = min(xs) - GRID_SEP*.5;  self._wy0 = min(ys) - GRID_SEP*.5
        self._wx1 = max(xs) + GRID_SEP*.5;  self._wy1 = max(ys) + GRID_SEP*.5
        m = 12
        sx = (w-2*m) / max(self._wx1-self._wx0, 1)
        sy = (h-2*m) / max(self._wy1-self._wy0, 1)
        self._bs = min(sx, sy)
        self._bx = x0 + m + (w-2*m - self._bs*(self._wx1-self._wx0)) / 2
        self._by = y0 + m + (h-2*m - self._bs*(self._wy1-self._wy0)) / 2

    @property
    def sc(self): return self._bs * self.zoom

    def w2s(self, wx, wy):
        return (int(self._bx + self._px + (wx-self._wx0)*self.sc),
                int(self._by + self._py + (self._wy1-wy)*self.sc))

    def s2w(self, sx, sy):
        return ((sx - self._bx - self._px) / self.sc + self._wx0,
                self._wy1 - (sy - self._by - self._py) / self.sc)

    def zoom_at(self, sx, sy, f):
        nz = max(.1, min(30., self.zoom*f))
        wx, wy = self.s2w(sx, sy)
        self.zoom = nz
        nsx = int(self._bx + self._px + (wx-self._wx0)*self.sc)
        nsy = int(self._by + self._py + (self._wy1-wy)*self.sc)
        self._px += sx - nsx;  self._py += sy - nsy

    @property
    def nr(self): return max(1, min(6, int(4*self.sc/10)))
    @property
    def ew(self): return max(1, min(4, int(2*self.sc/10)))
    @property
    def sr(self): return max(9, self.nr+6)

# ══════════════════════════════════════════════════════════════════════════════
# SUPERFICIES
# ══════════════════════════════════════════════════════════════════════════════
def make_map(sc: Scenario, vp: VP, q: Optional[Query]) -> pygame.Surface:
    s = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
    s.fill((0, 0, 0, 0))
    g = sc.graph; xs, ys = g.xs, g.ys; m = sc.m; cl = sc.closed
    ew = max(1, vp.ew)
    om  = [m[e.id] for e in g.edges if e.id not in cl]
    mlo = min(om) if om else 1.0
    mhi = max(om) if om else 1.0

    for e in g.edges:
        p0 = vp.w2s(xs[e.src], ys[e.src])
        p1 = vp.w2s(xs[e.dst], ys[e.dst])
        if e.id in cl:
            pygame.draw.line(s, CLOSED, p0, p1, max(1, ew))
            mx_ = (p0[0]+p1[0])//2;  my_ = (p0[1]+p1[1])//2;  d = max(5, ew*2)
            pygame.draw.line(s, CLOSEDX, (mx_-d, my_-d), (mx_+d, my_+d), 1)
            pygame.draw.line(s, CLOSEDX, (mx_+d, my_-d), (mx_-d, my_+d), 1)
        else:
            c = road_col(m[e.id], mlo, mhi, e.avenue)
            pygame.draw.line(s, c, p0, p1, ew)
            rev = any(g.edges[ei].dst == e.src
                      for ei in g.adj[e.dst] if g.edges[ei].src == e.dst)
            if not rev:
                tx = p0[0] + (p1[0]-p0[0])*2//3
                ty = p0[1] + (p1[1]-p0[1])*2//3
                a  = math.atan2(p1[1]-p0[1], p1[0]-p0[0])
                az = max(5, ew*3)
                pts = [(int(tx+az*math.cos(a)),    int(ty+az*math.sin(a))),
                       (int(tx+az*math.cos(a+2.4)), int(ty+az*math.sin(a+2.4))),
                       (int(tx+az*math.cos(a-2.4)), int(ty+az*math.sin(a-2.4)))]
                pygame.draw.polygon(s, c, pts)

    sr = vp.sr
    for h in sc.hospitals:
        sx, sy = vp.w2s(xs[h], ys[h])
        pygame.draw.circle(s, C_HOSP, (sx, sy), sr)
        pygame.draw.circle(s, (200, 235, 255), (sx, sy), sr, 2)
        hf = max(3, sr//2)
        pygame.draw.line(s, (255,255,255), (sx-hf, sy), (sx+hf, sy), 2)
        pygame.draw.line(s, (255,255,255), (sx, sy-hf), (sx, sy+hf), 2)

    if q:
        px, py = vp.w2s(xs[q.patient], ys[q.patient])
        pygame.draw.circle(s, C_PAT,  (px, py), sr)
        pygame.draw.circle(s, (255, 245, 120), (px, py), sr, 2)
        bx, by = vp.w2s(xs[q.base], ys[q.base])
        pygame.draw.circle(s, C_BASE, (bx, by), sr)
        pygame.draw.circle(s, (120, 255, 190), (bx, by), sr, 2)
    return s


def make_path(sc: Scenario, sol: Solution, vp: VP) -> pygame.Surface:
    s = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
    s.fill((0, 0, 0, 0))
    if not sol.found or not sol.path_edges:
        return s
    g = sc.graph; xs, ys = g.xs, g.ys
    pw = max(5, vp.ew + 4)
    for i, eid in enumerate(sol.path_edges):
        e   = g.edges[eid]
        stg = decode_state(sol.path_states[i])[1]
        c   = PATH0 if stg == 0 else PATH1
        pygame.draw.line(s, c,
                         vp.w2s(xs[e.src], ys[e.src]),
                         vp.w2s(xs[e.dst], ys[e.dst]), pw)
    return s


def _draw_event(surf: pygame.Surface, sc: Scenario, vp: VP,
                etype: str, nid: int, stg: int, nr: int, ew: int) -> None:
    """Dibuja un único evento sobre surf."""
    c = ev_col(etype, stg)
    if c is None:
        return
    g = sc.graph; xs, ys = g.xs, g.ys
    px, py = vp.w2s(xs[nid], ys[nid])

    # Para nodos generados/expandidos dibuja también la arista que los alcanzó
    # (la arista entrante más probable: la que tiene menor t0 entre las radj).
    # Esto hace visible el "frente de búsqueda" avanzando por el grafo.
    if etype in ("generado", "expandido"):
        edge_col = lerp(c, (10, 10, 20), 0.55)
        # Busca la arista entrante cuyo src ya fue visitado (heurística visual)
        for eid in g.radj[nid]:
            e = g.edges[eid]
            if e.id in sc.closed:
                continue
            sx2, sy2 = vp.w2s(xs[e.src], ys[e.src])
            pygame.draw.line(surf, edge_col, (sx2, sy2), (px, py), ew)

    # Círculo del nodo — tamaño distinguible
    pygame.draw.circle(surf, c, (px, py), nr)
    # Borde blanco brillante para expandidos (los más importantes), oscuro para el resto
    brd = (255, 255, 255) if etype == "expandido" else (30, 30, 30)
    pygame.draw.circle(surf, brd, (px, py), nr, 2)


def make_anim_from_scratch(sc: Scenario, sol: Solution, vp: VP,
                            upto: int, vis: int) -> pygame.Surface:
    """Reconstruye la capa de animación desde 0 hasta el evento upto."""
    s = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
    s.fill((0, 0, 0, 0))
    if sol.events is None:
        return s
    nr = max(6, vp.nr+4);  ew = max(2, vp.ew+1)
    for i in range(upto):
        etype, nid, stg = sol.events[i]
        if vis != -1 and stg != vis:
            continue
        _draw_event(s, sc, vp, etype, nid, stg, nr, ew)
    return s


def pick_edge(sc: Scenario, vp: VP, sx, sy) -> Optional[int]:
    wx, wy = vp.s2w(sx, sy)
    g = sc.graph; xs, ys = g.xs, g.ys
    best = None;  bd = math.inf
    for e in g.edges:
        d = seg_d2(wx, wy, xs[e.src], ys[e.src], xs[e.dst], ys[e.dst])
        if d < bd:
            bd = d;  best = e.id
    return best

# ══════════════════════════════════════════════════════════════════════════════
# WIDGETS
# ══════════════════════════════════════════════════════════════════════════════
class Btn:
    def __init__(self, r, label, font, toggle=False):
        self.r = pygame.Rect(r);  self.lbl = label
        self.font = font;  self.toggle = toggle
        self.on = False;  self.hov = False

    def handle(self, ev) -> bool:
        if ev.type == pygame.MOUSEMOTION:
            self.hov = self.r.collidepoint(ev.pos)
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self.r.collidepoint(ev.pos):
                if self.toggle:
                    self.on = not self.on
                return True
        return False

    def draw(self, s):
        bg = BTNON if (self.on and self.toggle) else (BTNHOV if self.hov else BTN)
        pygame.draw.rect(s, bg, self.r, border_radius=5)
        pygame.draw.rect(s, BORDER, self.r, 1, border_radius=5)
        t = self.font.render(self.lbl, True, TEXT)
        s.blit(t, t.get_rect(center=self.r.center))


class Sel:
    def __init__(self, r, label, font, opts, idx=0):
        self.r = pygame.Rect(r);  self.lbl = label
        self.font = font;  self.opts = opts
        self.idx = idx % len(opts)
        bw = 22
        self._l = pygame.Rect(r[0],           r[1], bw,       r[3])
        self._r = pygame.Rect(r[0]+r[2]-bw,   r[1], bw,       r[3])
        self._m = pygame.Rect(r[0]+bw,         r[1], r[2]-2*bw, r[3])

    @property
    def val(self): return self.opts[self.idx]

    def handle(self, ev) -> bool:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            if self._l.collidepoint(ev.pos):
                self.idx = (self.idx-1) % len(self.opts); return True
            if self._r.collidepoint(ev.pos):
                self.idx = (self.idx+1) % len(self.opts); return True
        return False

    def draw(self, s):
        s.blit(self.font.render(self.lbl, True, DIM), (self.r.x, self.r.y-13))
        for b in (self._l, self._r):
            pygame.draw.rect(s, BTN, b, border_radius=3)
        pygame.draw.rect(s, BORDER, self._m)
        pygame.draw.rect(s, BORDER, self.r, 1, border_radius=3)
        for txt, b in [("<", self._l), (">", self._r)]:
            t = self.font.render(txt, True, TEXT)
            s.blit(t, t.get_rect(center=b.center))
        v = self.font.render(str(self.val), True, ACCENT)
        s.blit(v, v.get_rect(center=self._m.center))


class Sld:
    def __init__(self, r, label, font, lo, hi, val, integer=False):
        self.r = pygame.Rect(r);  self.lbl = label;  self.font = font
        self.lo = lo;  self.hi = hi;  self.val = val
        self.integer = integer;  self._d = False

    @property
    def ival(self): return int(round(self.val))

    def _upd(self, mx):
        t = max(0., min(1., (mx-self.r.x) / max(1, self.r.w)))
        v = self.lo + t*(self.hi-self.lo)
        self.val = round(v) if self.integer else v

    def handle(self, ev) -> bool:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.r.collidepoint(ev.pos):
            self._d = True;  self._upd(ev.pos[0]);  return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            self._d = False
        if ev.type == pygame.MOUSEMOTION and self._d:
            self._upd(ev.pos[0]);  return True
        return False

    def draw(self, s):
        v = str(self.ival) if self.integer else f"{self.val:.1f}"
        s.blit(self.font.render(f"{self.lbl}: {v}", True, DIM), (self.r.x, self.r.y-13))
        tr = pygame.Rect(self.r.x, self.r.centery-2, self.r.w, 4)
        pygame.draw.rect(s, BORDER, tr, border_radius=2)
        fw = int((self.val-self.lo) / max(1e-9, self.hi-self.lo) * self.r.w)
        pygame.draw.rect(s, ACCENT, pygame.Rect(self.r.x, self.r.centery-2, fw, 4), border_radius=2)
        pygame.draw.circle(s, ACCENT, (self.r.x+fw, self.r.centery), 7)


class TxtIn:
    def __init__(self, r, label, font, default="42"):
        self.r = pygame.Rect(r);  self.lbl = label
        self.font = font;  self.txt = str(default);  self.active = False

    @property
    def ival(self):
        try: return int(self.txt)
        except: return 42

    def handle(self, ev) -> bool:
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self.active = self.r.collidepoint(ev.pos)
        if ev.type == pygame.KEYDOWN and self.active:
            if ev.key == pygame.K_BACKSPACE: self.txt = self.txt[:-1]
            elif ev.unicode.isdigit():       self.txt += ev.unicode
            return True
        return False

    def draw(self, s):
        s.blit(self.font.render(self.lbl, True, DIM), (self.r.x, self.r.y-13))
        pygame.draw.rect(s, BTNON if self.active else BTN, self.r, border_radius=3)
        pygame.draw.rect(s, BORDER, self.r, 1, border_radius=3)
        t = self.font.render(self.txt, True, TEXT)
        s.blit(t, t.get_rect(midleft=(self.r.x+5, self.r.centery)))

# ══════════════════════════════════════════════════════════════════════════════
# ESTADO
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class St:
    sc:    Optional[Scenario]       = None
    q:     Optional[Query]          = None
    pre:   Optional[Preprocess]     = None
    qs:    list                     = field(default_factory=list)
    vp:    Optional[VP]             = None
    sol:   Optional[Solution]       = None   # con events (para animación)
    sol_t: Optional[Solution]       = None   # sin events (time_ms limpio)
    msurf: Optional[pygame.Surface] = None   # mapa base
    asurf: Optional[pygame.Surface] = None   # capa de animación (acumula)
    psurf: Optional[pygame.Surface] = None   # ruta final

    # Estado de la animación
    ev_idx:  int   = 0      # siguiente evento a procesar
    running: bool  = False  # True = animación avanzando
    paused:  bool  = False  # True = pausado (running=False, pero no terminó)
    done:    bool  = False  # True = todos los eventos procesados

    # Medición de tiempo de animación
    anim_ms: float = 0.0
    t0_ns:   float = 0.0    # ns al iniciar/reanudar
    acc_ns:  int   = 0      # ns acumulados antes de pausa

    # Filtro de etapa visible (-1 = ambas)
    vis:     int   = -1

    # Config activa
    algo:   str = "astar_lr"
    level:  str = "facil"
    k_lm:   int = 4
    strat:  str = "sectores"
    q_idx:  int = 0

    msg:    str = "Listo."
    err:    str = ""

# ══════════════════════════════════════════════════════════════════════════════
# BÚSQUEDA
# ══════════════════════════════════════════════════════════════════════════════
def run_search(st: St) -> None:
    if not st.sc or not st.q:
        st.err = "Sin escenario cargado."; return
    if st.algo == "astar_lr" and not st.pre:
        st.err = "Falta preproceso para A*-LR."; return
    st.err = ""

    # 1. Búsqueda limpia → tiempo real sin overhead de eventos (§1.10)
    st.sol_t = search(st.algo, st.sc, st.q, st.pre, record_events=False)
    # 2. Búsqueda con eventos → para la animación
    st.sol   = search(st.algo, st.sc, st.q, st.pre, record_events=True)
    st.sol.time_ms = st.sol_t.time_ms

    # Reiniciar toda la animación
    st.ev_idx  = 0;  st.running = False;  st.paused = False;  st.done = False
    st.anim_ms = 0.; st.t0_ns = 0.;       st.acc_ns = 0
    st.asurf = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
    st.asurf.fill((0, 0, 0, 0))

    # La ruta se precalcula pero NO se muestra hasta que done=True
    st.psurf = make_path(st.sc, st.sol, st.vp) if st.sol.found else None

    st.msg = ("Listo. Pulsa Reproducir para ver la busqueda."
              if st.sol.found else "SIN SOLUCION: paciente aislado.")


def load(st: St, ctrl: dict) -> None:
    st.err = ""; st.msg = "Generando escenario..."
    st.algo  = ctrl["algo"].val
    st.level = ctrl["level"].val
    st.k_lm  = ctrl["k_lm"].ival
    st.strat = ctrl["strat"].val
    st.q_idx = ctrl["qsel"].idx

    li = {"facil": 0, "medio": 1, "dificil": 2}.get(st.level, 0)
    try:
        sc = generate_scenario(st.level, 1000+li)
        qs = generate_queries(sc, n=30, seed=2000+li)
    except Exception as e:
        st.err = f"Error generando: {e}"; return

    if st.q_idx >= len(qs):
        st.q_idx = len(qs)-1;  ctrl["qsel"].idx = st.q_idx

    st.sc = sc;  st.q = qs[st.q_idx];  st.qs = qs;  st.pre = None

    if st.algo == "astar_lr":
        st.msg = "Preprocesando landmarks..."
        try:
            st.pre = compute_preprocess(sc.graph, sc.hospitals, st.k_lm, st.strat, 3000)
        except Exception as e:
            st.err = f"Error preproceso: {e}"; return

    st.vp    = VP(sc.graph, MAP_X0, MAP_Y0, MAP_W, MAP_H)
    st.msurf = make_map(sc, st.vp, st.q)
    run_search(st)


def reload(st: St) -> None:
    """Rebusca conservando viewport (zoom/pan) y SIN recalcular preproceso."""
    if not st.sc or not st.q or not st.vp:
        return
    st.msurf = make_map(st.sc, st.vp, st.q)
    run_search(st)

# ══════════════════════════════════════════════════════════════════════════════
# AVANCE DE ANIMACIÓN
# ══════════════════════════════════════════════════════════════════════════════
def advance(st: St, n: int) -> None:
    """Procesa los siguientes n eventos y los pinta en st.asurf."""
    if not st.sol or not st.sol.events or not st.asurf:
        return
    evs   = st.sol.events
    total = len(evs)
    nr    = max(6, st.vp.nr + 4)
    ew    = max(2, st.vp.ew + 1)

    end = min(st.ev_idx + n, total)
    for i in range(st.ev_idx, end):
        etype, nid, stg = evs[i]
        if st.vis != -1 and stg != st.vis:
            continue
        _draw_event(st.asurf, st.sc, st.vp, etype, nid, stg, nr, ew)

    st.ev_idx = end

    if st.ev_idx >= total:
        # Animación completa
        st.done    = True
        st.running = False
        st.paused  = False
        if st.t0_ns > 0:
            st.acc_ns += time.perf_counter_ns() - int(st.t0_ns)
        st.anim_ms = st.acc_ns / 1_000_000.0
        st.msg = "Busqueda completada. Ruta mostrada."

# ══════════════════════════════════════════════════════════════════════════════
# CONTROLES
# ══════════════════════════════════════════════════════════════════════════════
def make_ctrl(f) -> dict:
    cx = 8;  cw = LEFT_W-16;  bh = 22;  y = 28

    def ny(h=bh, g=16):
        nonlocal y;  v = y;  y += h+g;  return v

    w = {}
    y += 10
    w["algo"]  = Sel((cx, ny(bh,18), cw, bh), "Algoritmo", f,
                     ["bfs","ucs","astar_euclid","astar_lr"], idx=3)
    y += 10
    w["level"] = Sel((cx, ny(bh,18), cw, bh), "Nivel", f,
                     ["facil","medio","dificil"], idx=0)
    y += 8
    w["qsel"]  = Sel((cx, ny(bh,18), cw, bh), "Consulta #", f,
                     list(range(30)), idx=0)
    y += 8
    w["seed"]  = TxtIn((cx, ny(bh,18), cw, bh), "Semilla", f, "42")
    y += 8
    w["k_lm"]  = Sld((cx, ny(bh,18), cw, bh), "k landmarks", f, 0, 8, 4, integer=True)
    y += 8
    w["strat"] = Sel((cx, ny(bh,18), cw, bh), "Estrategia LM", f,
                     ["sectores","lejano","aleatoria"], idx=0)
    y += 8
    w["stage"] = Sel((cx, ny(bh,18), cw, bh), "Ver etapa", f,
                     ["ambas","0","1"], idx=0)
    y += 6
    w["btn_load"] = Btn((cx, ny(bh+4, 10), cw, bh+4), "CARGAR Y BUSCAR", f)
    y += 6
    w["speed"] = Sld((cx, ny(bh,16), cw, bh), "Veloc. (ev/frame)", f, 1, 30, 1, integer=True)
    y += 4
    w["delay"] = Sld((cx, ny(bh,16), cw, bh), "Retardo (ms/frame)", f, 0, 500, 80, integer=True)
    y += 4
    hw = (cw-4) // 2
    r1 = y;  y += bh+6
    r2 = y;  y += bh+10
    w["btn_play"]  = Btn((cx,       r1, hw, bh), "Reproducir", f)
    w["btn_pause"] = Btn((cx+hw+4,  r1, hw, bh), "Pausa",      f, toggle=True)
    w["btn_step"]  = Btn((cx,       r2, hw, bh), "Paso",       f)
    w["btn_rst"]   = Btn((cx+hw+4,  r2, hw, bh), "Reset",      f)
    w["btn_png"]   = Btn((cx, ny(bh, 6), cw, bh), "Guardar PNG", f)
    return w

# ══════════════════════════════════════════════════════════════════════════════
# PANEL DE MÉTRICAS (derecho)
# ══════════════════════════════════════════════════════════════════════════════
def draw_panel(surf, st: St, fsm, fmd):
    rx, ry, rw, rh = RIGHT_X, 4, RIGHT_W-4, WIN_H-8
    pygame.draw.rect(surf, PANEL,  (rx, ry, rw, rh), border_radius=6)
    pygame.draw.rect(surf, BORDER, (rx, ry, rw, rh), 1, border_radius=6)
    y = ry+8;  lh = 19

    def hdr(t, c=ACCENT):
        nonlocal y
        surf.blit(fmd.render(t, True, c), (rx+8, y));  y += lh+2

    def row(l, v, vc=TEXT, bold=False):
        nonlocal y
        fn = fmd if bold else fsm
        surf.blit(fsm.render(l, True, DIM), (rx+8, y))
        vt = fn.render(str(v), True, vc)
        surf.blit(vt, (rx+rw-vt.get_width()-8, y));  y += lh

    def sep():
        nonlocal y;  y += 2
        pygame.draw.line(surf, BORDER, (rx+6, y), (rx+rw-6, y));  y += 4

    hdr("=== METRICAS ===");  sep()
    sol = st.sol_t or st.sol
    if not sol:
        surf.blit(fsm.render("Sin resultados.", True, DIM), (rx+8, y));  return

    row("Algoritmo:", st.algo, ACCENT)
    row("Nivel:",     st.level)
    row("Consulta #:", st.q_idx)
    sep()

    if sol.found: row("Estado:", "SOLUCION ENCONTRADA", GOOD, bold=True)
    else:         row("Estado:", "SIN SOLUCION",        BAD,  bold=True)
    sep()

    hdr("--- Tiempos ---", DIM)
    row("T. busqueda:", f"{sol.time_ms:.3f} ms", ACCENT, bold=True)

    if st.anim_ms > 0:
        row("T. animacion:", f"{st.anim_ms:.1f} ms", ACCENT, bold=True)
    elif st.running and not st.paused and st.t0_ns > 0:
        cur = (st.acc_ns + time.perf_counter_ns() - int(st.t0_ns)) / 1e6
        row("T. animacion:", f"{cur:.1f} ms...", DIM)
    else:
        row("T. animacion:", "---", DIM)

    if st.pre and st.algo == "astar_lr":
        row("T. preproceso:", f"{st.pre.time_ms:.1f} ms")
        row("Landmarks k=", len(st.pre.landmarks))
    sep()

    hdr("--- Busqueda ---", DIM)
    if sol.found:
        row("Costo total:", f"{sol.cost:.2f} s", (200, 255, 200), bold=True)
        row("Pasos:",       sol.steps)
    row("Expandidos:",  sol.expanded,  TEXT, bold=True)
    row("Generados:",   sol.generated)
    row("Descartados:", sol.discarded)
    if sol.b_star:
        row("b*:", f"{sol.b_star:.4f}", (255, 210, 80), bold=True)

    if st.sol and st.sol.events:
        sep()
        hdr("--- Animacion ---", DIM)
        tot = len(st.sol.events)
        pct = int(100 * st.ev_idx / max(1, tot))
        row("Eventos:",   tot)
        row("Progreso:",  f"{st.ev_idx}/{tot} ({pct}%)")
        if st.done:          estado = "Completada"
        elif st.paused:      estado = "Pausada"
        elif st.running:     estado = "Corriendo"
        else:                estado = "Lista"
        row("Estado anim:", estado)
    sep()

    hdr("--- Leyenda ---", DIM)
    items = [
        (FRONT0, "Frontera (etapa 0)"),  (FRONT1, "Frontera (etapa 1)"),
        (EXPD0,  "Expandido (etapa 0)"), (EXPD1,  "Expandido (etapa 1)"),
        (DISC0,  "Descartado"),
        (PATH0,  "Ruta base -> paciente"), (PATH1, "Ruta pac. -> hosp."),
        (C_BASE, "Base"),    (C_PAT,  "Paciente"), (C_HOSP, "Hospital"),
        (ROAD_LO,"Trafico bajo"), (ROAD_MD,"Trafico medio"), (ROAD_HI,"Trafico alto"),
        (CLOSED, "Calle cerrada"),
    ]
    for c, nm in items:
        if y > ry+rh-16: break
        pygame.draw.rect(surf, c,      (rx+8,  y+4, 11, 11))
        pygame.draw.rect(surf, BORDER, (rx+8,  y+4, 11, 11), 1)
        surf.blit(fsm.render(nm, True, DIM), (rx+23, y));  y += lh

# ══════════════════════════════════════════════════════════════════════════════
# PANEL DE CONTROLES (izquierdo)
# ══════════════════════════════════════════════════════════════════════════════
def draw_left(surf, ctrl, st: St, fsm, fmd):
    pygame.draw.rect(surf, PANEL,  (0, 0, LEFT_W, WIN_H), border_radius=5)
    pygame.draw.rect(surf, BORDER, (0, 0, LEFT_W, WIN_H), 1, border_radius=5)
    surf.blit(fmd.render("CONTROLES", True, ACCENT), (8, 8))
    for w in ctrl.values():
        w.draw(surf)
    # Mensaje de estado al fondo del panel
    msg = st.err or st.msg
    col = BAD if st.err else DIM
    words = msg.split();  lines = [];  cur = ""
    for wd in words:
        if len(cur)+len(wd)+1 <= 30: cur = (cur+" "+wd).strip()
        else: lines.append(cur);     cur = wd
    lines.append(cur)
    by = WIN_H - len(lines)*14 - 6
    for ln in lines:
        surf.blit(fsm.render(ln, True, col), (8, by));  by += 14

# ══════════════════════════════════════════════════════════════════════════════
# BUCLE PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════
def run_app():
    pygame.init()
    pygame.display.set_caption("Ambulancia A*-LR — Visualizador")
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    clock  = pygame.time.Clock()

    fsm = pygame.font.SysFont("segoeui", 12)
    fmd = pygame.font.SysFont("segoeui", 13, bold=True)
    flg = pygame.font.SysFont("segoeui", 26, bold=True)

    st   = St()
    ctrl = make_ctrl(fsm)
    load(st, ctrl)          # carga inicial automática

    app_on = True
    while app_on:
        clock.tick(FPS)

        # ── EVENTOS ───────────────────────────────────────────────────
        for ev in pygame.event.get():

            if ev.type == pygame.QUIT:
                app_on = False;  break

            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    app_on = False;  break
                if ev.key == pygame.K_s and pygame.key.get_mods() & pygame.KMOD_CTRL:
                    fn = f"captura_{int(time.time())}.png"
                    pygame.image.save(screen, fn);  st.msg = f"PNG: {fn}"

            # Zoom — solo sobre el mapa
            if ev.type == pygame.MOUSEWHEEL and st.vp:
                mx, my = pygame.mouse.get_pos()
                if MAP_X0 <= mx < MAP_X0+MAP_W and MAP_Y0 <= my < MAP_Y0+MAP_H:
                    st.vp.zoom_at(mx, my, 1.15 if ev.y > 0 else 1/1.15)
                    if st.sc and st.q:
                        st.msurf = make_map(st.sc, st.vp, st.q)
                        if st.sol and st.sol.events:
                            st.asurf = make_anim_from_scratch(
                                st.sc, st.sol, st.vp, st.ev_idx, st.vis)
                        if st.sol and st.sol.found:
                            st.psurf = make_path(st.sc, st.sol, st.vp)

            # Clic en mapa → cerrar/abrir arista
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                mx, my = ev.pos
                if MAP_X0 <= mx < MAP_X0+MAP_W and MAP_Y0 <= my < MAP_Y0+MAP_H:
                    if st.sc and st.vp:
                        eid = pick_edge(st.sc, st.vp, mx, my)
                        if eid is not None:
                            if eid in st.sc.closed:
                                st.sc.closed.discard(eid)
                                st.msg = f"Arista {eid} abierta. Rebuscando..."
                            else:
                                st.sc.closed.add(eid)
                                st.msg = f"Arista {eid} cerrada. Rebuscando..."
                            reload(st)   # preproceso intacto
                    continue            # no pasar a widgets de control

            # Sliders / selectores / textbox (todo excepto botones)
            for k, w in ctrl.items():
                if not k.startswith("btn_"):
                    w.handle(ev)

            # ── Botones ───────────────────────────────────────────────

            if ctrl["btn_load"].handle(ev):
                load(st, ctrl);  continue

            if ctrl["btn_play"].handle(ev):
                if st.sol and st.sol.events:
                    # Si terminó o está en el inicio, reiniciar la animación
                    if st.done or st.ev_idx == 0:
                        st.ev_idx = 0;  st.done = False;  st.acc_ns = 0
                        st.asurf = pygame.Surface((WIN_W, WIN_H), pygame.SRCALPHA)
                        st.asurf.fill((0, 0, 0, 0))
                    st.running = True;  st.paused = False
                    ctrl["btn_pause"].on = False
                    st.t0_ns = float(time.perf_counter_ns())
                    st.msg = "Reproduciendo busqueda..."
                else:
                    st.msg = "Carga primero un escenario."
                continue

            if ctrl["btn_pause"].handle(ev):
                if st.running:
                    # Pausar: congelar el timer
                    st.running = False;  st.paused = True
                    ctrl["btn_pause"].on = True
                    if st.t0_ns > 0:
                        st.acc_ns += time.perf_counter_ns() - int(st.t0_ns)
                    st.msg = "Pausado. Pulsa Pausa de nuevo para reanudar."
                elif st.paused:
                    # Reanudar
                    st.paused = False;  st.running = True
                    ctrl["btn_pause"].on = False
                    st.t0_ns = float(time.perf_counter_ns())
                    st.msg = "Reproduciendo..."
                # Si no está ni corriendo ni pausado, el botón no hace nada
                continue

            if ctrl["btn_step"].handle(ev):
                if st.sol and st.sol.events:
                    # Detener reproducción automática
                    st.running = False;  st.paused = False
                    ctrl["btn_pause"].on = False
                    # Iniciar timer si es el primer paso
                    if st.ev_idx == 0:
                        st.acc_ns = 0
                        st.t0_ns  = float(time.perf_counter_ns())
                    advance(st, 1)
                    tot = len(st.sol.events)
                    st.msg = f"Paso {st.ev_idx}/{tot}"
                else:
                    st.msg = "Carga primero un escenario."
                continue

            if ctrl["btn_rst"].handle(ev):
                st.ev_idx  = 0;  st.done = False
                st.running = False;  st.paused = False
                ctrl["btn_pause"].on = False
                st.anim_ms = 0.;  st.acc_ns = 0;  st.t0_ns = 0.
                if st.asurf:
                    st.asurf.fill((0, 0, 0, 0))
                st.msg = "Animacion reiniciada. Pulsa Reproducir."
                continue

            if ctrl["btn_png"].handle(ev):
                fn = f"captura_{int(time.time())}.png"
                pygame.image.save(screen, fn)
                st.msg = f"PNG guardado: {fn}"
                continue

        # Actualizar filtro de etapa
        sv = ctrl["stage"].val
        st.vis = -1 if sv == "ambas" else int(sv)

        # ── AVANCE AUTOMÁTICO ─────────────────────────────────────────
        if st.running and not st.paused and not st.done:
            d = ctrl["delay"].ival
            if d > 0:
                pygame.time.delay(d)
            advance(st, ctrl["speed"].ival)

        # ── RENDER ───────────────────────────────────────────────────
        screen.fill(BG)

        # Fondo del mapa
        pygame.draw.rect(screen, MAPBG,  (MAP_X0, MAP_Y0, MAP_W, MAP_H), border_radius=4)
        pygame.draw.rect(screen, BORDER, (MAP_X0, MAP_Y0, MAP_W, MAP_H), 1, border_radius=4)

        # Mapa base (aristas coloreadas + nodos especiales)
        if st.msurf:
            screen.blit(st.msurf, (0, 0))

        # Capa de animación (exploración — se acumula frame a frame)
        if st.asurf:
            screen.blit(st.asurf, (0, 0))

        # Ruta final — SOLO cuando la animación llegó al último evento
        if st.psurf and st.done:
            screen.blit(st.psurf, (0, 0))

        # Cartel SIN SOLUCION
        if st.sol and not st.sol.found:
            msg = flg.render("SIN SOLUCION", True, BAD)
            mx_ = MAP_X0 + (MAP_W - msg.get_width()) // 2
            my_ = MAP_Y0 + (MAP_H - msg.get_height()) // 2
            bg  = pygame.Surface((msg.get_width()+24, msg.get_height()+12), pygame.SRCALPHA)
            bg.fill((25, 5, 5, 220))
            screen.blit(bg,  (mx_-12, my_-6))
            screen.blit(msg, (mx_,    my_))

        # Barra de progreso de animación (debajo del mapa)
        if st.sol and st.sol.events:
            tot = len(st.sol.events)
            bw  = int(MAP_W * st.ev_idx / max(1, tot))
            pygame.draw.rect(screen, BORDER, (MAP_X0, MAP_Y0+MAP_H+1, MAP_W, 5))
            pygame.draw.rect(screen, ACCENT, (MAP_X0, MAP_Y0+MAP_H+1, bw,   5))

        # Paneles laterales
        draw_left(screen, ctrl, st, fsm, fmd)
        draw_panel(screen, st, fsm, fmd)

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run_app()
