"""core/model.py – Contratos de datos del proyecto ambulancia-astar.

Fuente de verdad: contrato.md §§ 1.2, 1.3, 1.4.
Unidades: distancias en metros, velocidades en m/s, tiempos en segundos.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any

# ---------------------------------------------------------------------------
# Constantes globales (§ 1.2)
# ---------------------------------------------------------------------------

VMAX: float = 60_000 / 3600  # 60 km/h → 16.6667 m/s
SPEED_AVENUE: float = VMAX         # avenidas
SPEED_STREET: float = 30_000 / 3600  # calles: 30 km/h → 8.3333 m/s
GRID_SEP: float = 100.0            # separación de cuadrícula en metros
COST_TOL: float = 1e-6             # tolerancia para comparar costos flotantes


# ---------------------------------------------------------------------------
# Codificación de estado (§ 1.3)
# ---------------------------------------------------------------------------

def encode_state(n: int, p: int) -> int:
    """Codifica (nodo n, etapa p) como entero s = 2*n + p."""
    return 2 * n + p


def decode_state(s: int) -> tuple[int, int]:
    """Decodifica entero s en (nodo n, etapa p).  n = s >> 1,  p = s & 1."""
    return s >> 1, s & 1


# ---------------------------------------------------------------------------
# Edge (§ 1.3)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Edge:
    """Arista dirigida del grafo de transporte.

    Attributes
    ----------
    id:     índice único 0..|A|-1
    src:    nodo origen
    dst:    nodo destino
    length: longitud en metros
    speed:  velocidad libre en m/s
    t0:     tiempo libre = length / speed  (segundos)
    avenue: True si la arista pertenece a una avenida
    """

    id: int
    src: int
    dst: int
    length: float   # m
    speed: float    # m/s
    t0: float       # s  = length / speed
    avenue: bool


# ---------------------------------------------------------------------------
# Graph (§ 1.3)
# ---------------------------------------------------------------------------

class Graph:
    """Grafo dirigido de transporte urbano.

    Attributes
    ----------
    n:    número de nodos (0..n-1)
    xs:   coordenada x de cada nodo en metros
    ys:   coordenada y de cada nodo en metros
    edges: lista de aristas indexadas por Edge.id
    adj:  adj[v]  = lista de Edge.id salientes desde v
    radj: radj[v] = lista de Edge.id entrantes a v
    """

    def __init__(
        self,
        n: int,
        xs: list[float],
        ys: list[float],
        edges: list[Edge],
        adj: list[list[int]],
        radj: list[list[int]],
    ) -> None:
        self.n = n
        self.xs = xs
        self.ys = ys
        self.edges = edges
        self.adj = adj
        self.radj = radj


# ---------------------------------------------------------------------------
# Scenario (§ 1.3)
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    """Instancia del problema: grafo + condiciones de tráfico.

    Attributes
    ----------
    graph:     grafo base
    m:         multiplicador de tráfico por Edge.id (>= 1.0)
    closed:    conjunto de ids de aristas cerradas
    seed:      semilla usada para generar el escenario
    level:     "facil" | "medio" | "dificil"
    hospitals: lista de nodos hospital
    """

    graph: Graph
    m: list[float]
    closed: set[int]
    seed: int
    level: str          # "facil" | "medio" | "dificil"
    hospitals: list[int]

    def to_json(self) -> str:
        """Serializa el escenario a JSON (§ 1.3)."""
        data: dict[str, Any] = {
            "seed": self.seed,
            "level": self.level,
            "hospitals": self.hospitals,
            "m": self.m,
            "closed": sorted(self.closed),
            "graph": {
                "n": self.graph.n,
                "xs": self.graph.xs,
                "ys": self.graph.ys,
                "edges": [
                    {
                        "id": e.id,
                        "src": e.src,
                        "dst": e.dst,
                        "length": e.length,
                        "speed": e.speed,
                        "t0": e.t0,
                        "avenue": e.avenue,
                    }
                    for e in self.graph.edges
                ],
                "adj": self.graph.adj,
                "radj": self.graph.radj,
            },
        }
        return json.dumps(data)

    @classmethod
    def from_json(cls, text: str) -> "Scenario":
        """Deserializa un escenario desde JSON (§ 1.3)."""
        data = json.loads(text)
        gd = data["graph"]
        edges = [
            Edge(
                id=e["id"],
                src=e["src"],
                dst=e["dst"],
                length=e["length"],
                speed=e["speed"],
                t0=e["t0"],
                avenue=e["avenue"],
            )
            for e in gd["edges"]
        ]
        graph = Graph(
            n=gd["n"],
            xs=gd["xs"],
            ys=gd["ys"],
            edges=edges,
            adj=gd["adj"],
            radj=gd["radj"],
        )
        return cls(
            graph=graph,
            m=data["m"],
            closed=set(data["closed"]),
            seed=data["seed"],
            level=data["level"],
            hospitals=data["hospitals"],
        )


# ---------------------------------------------------------------------------
# Query (§ 1.3)
# ---------------------------------------------------------------------------

@dataclass
class Query:
    """Una consulta de despacho de ambulancia.

    Attributes
    ----------
    base:    nodo base de la ambulancia (v0)
    patient: nodo del paciente (u)
    id:      índice 0..29 dentro del nivel
    """

    base: int
    patient: int
    id: int

    def to_json(self) -> str:
        """Serializa la consulta a JSON (§ 1.3)."""
        return json.dumps({"base": self.base, "patient": self.patient, "id": self.id})

    @classmethod
    def from_json(cls, text: str) -> "Query":
        """Deserializa una consulta desde JSON (§ 1.3)."""
        data = json.loads(text)
        return cls(base=data["base"], patient=data["patient"], id=data["id"])


# ---------------------------------------------------------------------------
# Solution (§ 1.4)
# ---------------------------------------------------------------------------

@dataclass
class Solution:
    """Resultado devuelto por cualquier algoritmo de búsqueda (§ 1.4).

    Attributes
    ----------
    found:        True si se encontró camino a un hospital con paciente
    path_states:  estados s desde s0 hasta la meta (vacío si not found)
    path_edges:   ids de aristas recorridas (vacío si not found)
    cost:         costo real en el escenario (suma m*t0); inf si not found
    steps:        len(path_edges)
    expanded:     estados movidos a cerrados y expandidos
    generated:    estados insertados en la frontera
    discarded:    eventos descartados (descartado_cerrado + descartado_sin_mejora)
    time_ms:      tiempo de búsqueda en ms, medido con record_events=False
    b_star:       factor de ramificación efectivo; None si not found o no calculado
    events:       lista de eventos para la GUI; None si record_events=False
    stage_split:  índice en path_states donde p pasa de 0 a 1; None si not found
    """

    found: bool
    path_states: list[int]
    path_edges: list[int]
    cost: float
    steps: int
    expanded: int
    generated: int
    discarded: int
    time_ms: float
    b_star: float | None
    events: list | None
    stage_split: int | None


# ---------------------------------------------------------------------------
# Preprocess (§ 1.8)
# ---------------------------------------------------------------------------

@dataclass
class Preprocess:
    """Resultado del preproceso de landmarks (§ 1.8).

    Attributes
    ----------
    landmarks: lista de nodos landmark
    d_from:    d_from[i][n] = d0(landmark_i → n)  sobre grafo directo con t0
    d_to:      d_to[i][n]   = d0(n → landmark_i)  sobre grafo invertido con t0
    D0:        D0[n] = min_H d0(n → H)  sin tráfico ni cierres
    time_ms:   tiempo del preproceso en ms, medido aparte
    strategy:  estrategia de selección usada
    """

    landmarks: list[int]
    d_from: list[list[float]]
    d_to: list[list[float]]
    D0: list[float]
    time_ms: float
    strategy: str
