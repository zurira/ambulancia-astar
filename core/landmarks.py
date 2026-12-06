"""core/landmarks.py – Preproceso de landmarks y Dijkstra base.

Fuente de verdad: contrato.md § 1.8.

Todo usa el MAPA BASE: sin tráfico (m=1), sin cierres. Las tres variantes de
Dijkstra (directo, invertido, multifuente) comparten una función interna.
"""

from __future__ import annotations

import heapq
import math
import random
import time

from core.model import Graph, Preprocess


# ---------------------------------------------------------------------------
# Dijkstra compartido  (§ 1.8)
# ---------------------------------------------------------------------------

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
        radj[v] contiene ids de aristas *entrantes* a v; recorriéndolas al
        revés (src en lugar de dst) se obtiene el grafo transpuesto.

    Devuelve
    --------
    list[float]
        dist[v] = distancia mínima desde las fuentes hasta v
        (o desde v hasta las fuentes en modo reverse).
    """
    n = graph.n
    dist = [math.inf] * n
    heap: list[tuple[float, int]] = []

    for s in sources:
        dist[s] = 0.0
        heapq.heappush(heap, (0.0, s))

    edges = graph.edges

    if reverse:
        # Recorrer radj: radj[v] = edge ids cuyo dst == v.
        # Para el grafo transpuesto, el "vecino" de v por una arista entrante
        # es edge.src, con el mismo t0.
        adj = graph.radj
        def neighbor(eid: int, _v: int) -> tuple[int, float]:
            e = edges[eid]
            return e.src, e.t0
    else:
        adj = graph.adj
        def neighbor(eid: int, _v: int) -> tuple[int, float]:
            e = edges[eid]
            return e.dst, e.t0

    while heap:
        d, v = heapq.heappop(heap)
        if d > dist[v]:
            continue
        for eid in adj[v]:
            w, t0 = neighbor(eid, v)
            nd = d + t0
            if nd < dist[w]:
                dist[w] = nd
                heapq.heappush(heap, (nd, w))

    return dist


# ---------------------------------------------------------------------------
# select_landmarks  (§ 1.8)
# ---------------------------------------------------------------------------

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
        Número de landmarks. k=0 significa "solo D0" (hALT = 0).
    strategy : str
        "aleatoria", "lejano" o "sectores".
    seed : int
        Semilla (SEED_LANDMARKS = 3000, § 1.12).

    Devuelve
    --------
    list[int]
        Lista de nodos landmark de longitud k (vacía si k=0).
    """
    if k == 0:
        return []

    n = graph.n
    rng = random.Random(seed)
    all_nodes = list(range(n))

    if strategy == "aleatoria":
        return rng.sample(all_nodes, k)

    elif strategy == "lejano":
        # Primer nodo: aleatorio con semilla
        first = rng.randint(0, n - 1)
        chosen = [first]
        xs = graph.xs
        ys = graph.ys

        # min_dist[v] = distancia euclidiana mínima a cualquier landmark elegido
        min_dist = [0.0] * n
        for v in range(n):
            dx = xs[v] - xs[first]
            dy = ys[v] - ys[first]
            min_dist[v] = math.hypot(dx, dy)

        for _ in range(k - 1):
            # Elegir el nodo que maximiza su distancia mínima a los ya elegidos
            best_v = max(range(n), key=lambda v: min_dist[v])
            chosen.append(best_v)
            # Actualizar min_dist con el nuevo landmark
            bx, by = xs[best_v], ys[best_v]
            for v in range(n):
                dx = xs[v] - bx
                dy = ys[v] - by
                d = math.hypot(dx, dy)
                if d < min_dist[v]:
                    min_dist[v] = d

        return chosen

    elif strategy == "sectores":
        xs = graph.xs
        ys = graph.ys

        # Centro de masa
        cx = sum(xs) / n
        cy = sum(ys) / n

        # Ángulo de cada nodo respecto al centro
        angles = [math.atan2(ys[v] - cy, xs[v] - cx) for v in range(n)]

        # Distancias al centro
        dists = [math.hypot(xs[v] - cx, ys[v] - cy) for v in range(n)]

        # Dividir en k sectores angulares iguales: [-π, π) → k partes
        sector_width = 2 * math.pi / k
        # sector de cada nodo: 0..k-1
        def sector_of(v: int) -> int:
            # mapear ángulo a [0, 2π)
            a = angles[v] + math.pi  # [0, 2π)
            return int(a / sector_width) % k

        # Agrupar nodos por sector
        sectors: list[list[int]] = [[] for _ in range(k)]
        for v in range(n):
            sectors[sector_of(v)].append(v)

        chosen: list[int] = []
        # Nodos ya elegidos (para fallback global)
        used: set[int] = set()

        # Para el fallback: lista global ordenada por distancia descendente
        global_sorted = sorted(range(n), key=lambda v: dists[v], reverse=True)

        for s in range(k):
            if sectors[s]:
                # El nodo más alejado del centro en este sector
                best = max(sectors[s], key=lambda v: dists[v])
                chosen.append(best)
                used.add(best)
            else:
                # Sector vacío: mejor nodo global no usado
                fallback = None
                for v in global_sorted:
                    if v not in used:
                        fallback = v
                        break
                if fallback is None:
                    fallback = global_sorted[0]  # último recurso
                chosen.append(fallback)
                used.add(fallback)

        return chosen

    else:
        raise ValueError(
            f"Estrategia desconocida: {strategy!r}. "
            "Opciones: 'aleatoria', 'lejano', 'sectores'."
        )


# ---------------------------------------------------------------------------
# preprocess  (§ 1.8)
# ---------------------------------------------------------------------------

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
        "aleatoria", "lejano" o "sectores".
    seed : int
        Semilla (SEED_LANDMARKS = 3000).

    Proceso
    -------
    1. Seleccionar landmarks con select_landmarks(graph, k, strategy, seed).
    2. Para cada landmark l_i:
       - d_from[i] = dijkstra(graph, [l_i], reverse=False)   d0(l_i → v)
       - d_to[i]   = dijkstra(graph, [l_i], reverse=True)    d0(v → l_i)
    3. D0 = dijkstra(graph, hospitals, reverse=True)   min_H d0(v → H)
    4. Medir Preprocess.time_ms con time.perf_counter_ns().
    """
    t0_ns = time.perf_counter_ns()

    lms = select_landmarks(graph, k, strategy, seed)

    d_from: list[list[float]] = []
    d_to: list[list[float]] = []

    for lm in lms:
        d_from.append(dijkstra(graph, [lm], reverse=False))
        d_to.append(dijkstra(graph, [lm], reverse=True))

    # D0[v] = distancia base mínima de v a cualquier hospital
    # Dijkstra multifuente invertido desde los hospitales:
    # en el grafo transpuesto, d(hosp → v) en el transpuesto = d(v → hosp) en el original
    D0 = dijkstra(graph, hospitals, reverse=True)

    t1_ns = time.perf_counter_ns()
    time_ms = (t1_ns - t0_ns) / 1_000_000.0

    return Preprocess(
        landmarks=lms,
        d_from=d_from,
        d_to=d_to,
        D0=D0,
        time_ms=time_ms,
        strategy=strategy,
    )
