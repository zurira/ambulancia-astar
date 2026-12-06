"""core/landmarks.py – Preproceso de landmarks y Dijkstra base.

Fuente de verdad: contrato.md § 1.8.

Todo usa el MAPA BASE: sin tráfico (m=1), sin cierres. Las tres variantes de
Dijkstra (directo, invertido, multifuente) comparten una función interna.
"""

from __future__ import annotations

from core.model import Graph, Preprocess


def dijkstra(
    graph: Graph,
    sources: list[int],
    reverse: bool = False,
) -> list[float]:
    """Dijkstra de fuente(s) única o múltiple sobre el grafo base con t0 (§ 1.8).

    Parámetros
    ----------
    graph : Graph
        Grafo base. Se usa t0 de cada arista (sin multiplicadores).
    sources : list[int]
        Nodos fuente, todos a distancia 0 al inicio (multifuente si len > 1).
    reverse : bool
        Si True, usa el grafo invertido (radj) para calcular d_to (§ 1.8).

    Devuelve
    --------
    list[float]
        dist[v] = distancia mínima desde las fuentes hasta v
        (o desde v hasta las fuentes en modo reverse).
    Implementación con heapq (§ Agente 2).
    """
    raise NotImplementedError


def select_landmarks(
    graph: Graph,
    k: int,
    strategy: str,
    seed: int,
) -> list[int]:
    """Selecciona k landmarks según la estrategia indicada (§ 1.8).

    Parámetros
    ----------
    graph : Graph
        Grafo base con coordenadas.
    k : int
        Número de landmarks. k=0 significa "solo D0" (hALT = 0, § 1.8).
    strategy : str
        Una de:
        - "aleatoria" : random.Random(seed).sample sobre todos los nodos.
        - "lejano"    : primer nodo aleatorio; cada nuevo maximiza la
                        distancia euclidiana mínima a los ya elegidos.
        - "sectores"  : centro de masa → k sectores angulares iguales →
                        nodo más alejado del centro en cada sector.
                        Sector vacío: mejor nodo global restante.
    seed : int
        Semilla. Convención: 3000 (SEED_LANDMARKS, § 1.12).

    Devuelve
    --------
    list[int]
        Lista de nodos landmark de longitud k (o vacía si k=0).
    """
    raise NotImplementedError


def preprocess(
    graph: Graph,
    hospitals: list[int],
    k: int,
    strategy: str,
    seed: int,
) -> Preprocess:
    """Ejecuta el preproceso completo y devuelve un objeto Preprocess (§ 1.8).

    Parámetros
    ----------
    graph : Graph
        Grafo base. NUNCA usa m ni closed.
    hospitals : list[int]
        Nodos hospital para el cálculo de D0.
    k : int
        Número de landmarks (0 = solo D0).
    strategy : str
        Estrategia de selección: "aleatoria", "lejano" o "sectores".
    seed : int
        Semilla para la selección (SEED_LANDMARKS = 3000).

    Proceso
    -------
    1. Seleccionar landmarks con select_landmarks(graph, k, strategy, seed).
    2. Para cada landmark l_i:
       - d_from[i] = dijkstra(graph, [l_i], reverse=False)
       - d_to[i]   = dijkstra(graph, [l_i], reverse=True)
    3. D0 = dijkstra(graph, hospitals, reverse=True)  (multifuente invertido)
    4. Medir Preprocess.time_ms con time.perf_counter_ns().

    Devuelve
    --------
    Preprocess
        Con landmarks, d_from, d_to, D0, time_ms y strategy.
    """
    raise NotImplementedError
