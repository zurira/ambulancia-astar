"""core/generator.py – Generador de ciudades sintéticas con semilla.

Fuente de verdad: contrato.md § 1.12.
"""

from __future__ import annotations

import random
from collections import deque

from core.model import (
    GRID_SEP,
    SPEED_AVENUE,
    SPEED_STREET,
    Edge,
    Graph,
    Query,
    Scenario,
)

# ---------------------------------------------------------------------------
# Semillas fijas (§ 1.12)
# ---------------------------------------------------------------------------

SEED_LANDMARKS: int = 3000


def _scenario_seed(level_index: int) -> int:
    return 1000 + level_index


def _query_seed(level_index: int) -> int:
    return 2000 + level_index


# ---------------------------------------------------------------------------
# Parámetros por nivel
# ---------------------------------------------------------------------------

_LEVEL_PARAMS: dict[str, dict] = {
    "facil":   {"rows": 20,  "cols": 20,  "hospitals": 2, "m_lo": 1.0, "m_hi": 1.0, "close_pct": 0.00},
    "medio":   {"rows": 50,  "cols": 50,  "hospitals": 3, "m_lo": 1.0, "m_hi": 1.5, "close_pct": 0.02},
    "dificil": {"rows": 100, "cols": 100, "hospitals": 4, "m_lo": 1.5, "m_hi": 3.0, "close_pct": 0.05},
}

_LEVEL_INDEX: dict[str, int] = {"facil": 0, "medio": 1, "dificil": 2}


# ---------------------------------------------------------------------------
# Connectivity check (R6)
# ---------------------------------------------------------------------------

def _bfs_full(start: int, adj: list[list[int]], n: int) -> int:
    """Returns count of nodes reachable from start."""
    vis = bytearray(n)
    vis[start] = 1
    q = deque([start])
    cnt = 1
    while q:
        v = q.popleft()
        for w in adj[v]:
            if not vis[w]:
                vis[w] = 1
                cnt += 1
                if cnt == n:
                    return n
                q.append(w)
    return cnt


def _is_sc(n: int, fwd: list[list[int]], bwd: list[list[int]]) -> bool:
    return _bfs_full(0, fwd, n) == n and _bfs_full(0, bwd, n) == n


# ---------------------------------------------------------------------------
# generate_scenario
# ---------------------------------------------------------------------------

def generate_scenario(level: str, seed: int) -> Scenario:
    """Genera un escenario sintético (§ 1.12)."""
    if level not in _LEVEL_PARAMS:
        raise ValueError(f"Nivel desconocido: {level!r}.")

    params = _LEVEL_PARAMS[level]
    R: int = params["rows"]
    C: int = params["cols"]
    N: int = R * C
    n_hosp: int = params["hospitals"]
    m_lo: float = params["m_lo"]
    m_hi: float = params["m_hi"]
    close_pct: float = params["close_pct"]

    rng = random.Random(seed)

    # 1. Coordenadas
    xs: list[float] = [float(col * GRID_SEP) for row in range(R) for col in range(C)]
    ys: list[float] = [float((R - 1 - row) * GRID_SEP) for row in range(R) for col in range(C)]

    def _node(r: int, c: int) -> int:
        return r * C + c

    def _is_avenue(r: int, c: int, r2: int, c2: int) -> bool:
        return r % 5 == 0 or r2 % 5 == 0 or c % 5 == 0 or c2 % 5 == 0

    def _spd(r: int, c: int, r2: int, c2: int) -> float:
        return SPEED_AVENUE if _is_avenue(r, c, r2, c2) else SPEED_STREET

    # 2. Build initial bidirectional grid
    # edge_data[(u,v)] = (length, speed, avenue)
    # fwd[v]/bwd[v] = node adjacency lists
    # out_deg/in_deg: degree counters for fast filtering
    edge_data: dict[tuple[int, int], tuple[float, float, bool]] = {}
    fwd: list[list[int]] = [[] for _ in range(N)]
    bwd: list[list[int]] = [[] for _ in range(N)]
    out_deg: list[int] = [0] * N
    in_deg:  list[int] = [0] * N

    def _add(u: int, v: int, length: float, speed: float, avenue: bool) -> None:
        edge_data[(u, v)] = (length, speed, avenue)
        fwd[u].append(v)
        bwd[v].append(u)
        out_deg[u] += 1
        in_deg[v] += 1

    def _remove(u: int, v: int) -> tuple[float, float, bool]:
        data = edge_data.pop((u, v))
        fwd[u].remove(v)
        bwd[v].remove(u)
        out_deg[u] -= 1
        in_deg[v] -= 1
        return data

    for r in range(R):
        for c in range(C):
            v = _node(r, c)
            if c + 1 < C:
                w = _node(r, c + 1)
                length = GRID_SEP * (1.0 + rng.uniform(0.0, 0.2))
                sp = _spd(r, c, r, c + 1)
                av = _is_avenue(r, c, r, c + 1)
                _add(v, w, length, sp, av)
                _add(w, v, length, sp, av)
            if r + 1 < R:
                w = _node(r + 1, c)
                length = GRID_SEP * (1.0 + rng.uniform(0.0, 0.2))
                sp = _spd(r, c, r + 1, c)
                av = _is_avenue(r, c, r + 1, c)
                _add(v, w, length, sp, av)
                _add(w, v, length, sp, av)

    # 3. Remove ~8% of undirected pairs (both directions) — R6
    # Fast-path: skip BFS if all 4 endpoint degrees stay >= 2 after removal.
    # In a dense grid this avoids ~99% of BFS calls while remaining correct:
    # a node with degree >= 2 in both directions is never a cut vertex.
    undirected_pairs = sorted({(min(u, v), max(u, v)) for (u, v) in edge_data})
    rng.shuffle(undirected_pairs)
    target_remove = int(0.08 * len(undirected_pairs))
    removed = 0

    for (u, v) in undirected_pairs:
        if removed >= target_remove:
            break
        has_uv = (u, v) in edge_data
        has_vu = (v, u) in edge_data
        if not has_uv and not has_vu:
            continue

        saved: list[tuple[tuple[int, int], tuple[float, float, bool]]] = []
        if has_uv:
            saved.append(((u, v), _remove(u, v)))
        if has_vu:
            saved.append(((v, u), _remove(v, u)))

        # Fast-path: if all endpoint degrees stay >= 2, skip BFS
        low_degree = (out_deg[u] < 2 or in_deg[u] < 2 or
                      out_deg[v] < 2 or in_deg[v] < 2)
        ok = True
        if low_degree:
            ok = _is_sc(N, fwd, bwd)

        if ok:
            removed += 1
        else:
            for (key, val) in saved:
                a, b = key
                _add(a, b, *val)

    # 4. Convert ~20% of remaining undirected pairs to one-way — R6
    undirected_pairs2 = sorted({
        (min(u, v), max(u, v))
        for (u, v) in edge_data
        if (u, v) in edge_data and (v, u) in edge_data
    })
    rng.shuffle(undirected_pairs2)
    target_oneway = int(0.20 * len(undirected_pairs2))
    converted = 0

    for (u, v) in undirected_pairs2:
        if converted >= target_oneway:
            break
        if (u, v) not in edge_data or (v, u) not in edge_data:
            continue

        if rng.random() < 0.5:
            rem, keep = (u, v), (v, u)
        else:
            rem, keep = (v, u), (u, v)

        a, b = rem
        saved_val = _remove(a, b)

        low_degree = (out_deg[a] < 2 or in_deg[b] < 2)
        ok = True
        if low_degree:
            ok = _is_sc(N, fwd, bwd)

        if ok:
            converted += 1
        else:
            _add(a, b, *saved_val)

    # 5. Build final Edge list (sorted for determinism)
    edge_list: list[Edge] = []
    adj:  list[list[int]] = [[] for _ in range(N)]
    radj: list[list[int]] = [[] for _ in range(N)]

    for eid, ((src, dst), (length, speed, avenue)) in enumerate(sorted(edge_data.items())):
        t0 = length / speed
        e = Edge(id=eid, src=src, dst=dst, length=length,
                 speed=speed, t0=t0, avenue=avenue)
        edge_list.append(e)
        adj[src].append(eid)
        radj[dst].append(eid)

    graph = Graph(n=N, xs=xs, ys=ys, edges=edge_list, adj=adj, radj=radj)

    # 6. Hospitals
    hosp_rng = random.Random(seed + 7)
    hospitals = _place_hospitals(N, R, C, n_hosp, hosp_rng)

    # 7. Traffic multipliers
    num_edges = len(edge_list)
    if m_lo == m_hi:
        m_vals: list[float] = [m_lo] * num_edges
    else:
        m_rng = random.Random(seed + 13)
        m_vals = [m_rng.uniform(m_lo, m_hi) for _ in range(num_edges)]

    # 8. Close edges at random
    closed: set[int] = set()
    if close_pct > 0.0:
        close_rng = random.Random(seed + 17)
        all_ids = list(range(num_edges))
        close_rng.shuffle(all_ids)
        n_close = int(close_pct * num_edges)
        closed = set(all_ids[:n_close])

    return Scenario(
        graph=graph,
        m=m_vals,
        closed=closed,
        seed=seed,
        level=level,
        hospitals=hospitals,
    )


def _place_hospitals(N: int, R: int, C: int, k: int, rng: random.Random) -> list[int]:
    hospitals: list[int] = []
    strip_size = R // k
    for i in range(k):
        r_lo = i * strip_size
        r_hi = (i + 1) * strip_size if i < k - 1 else R
        r = rng.randint(r_lo, r_hi - 1)
        c = rng.randint(0, C - 1)
        hospitals.append(r * C + c)
    return hospitals


# ---------------------------------------------------------------------------
# generate_queries
# ---------------------------------------------------------------------------

def generate_queries(scenario: Scenario, n: int = 30, seed: int = 0) -> list[Query]:
    """Genera n consultas (§ 1.12). Los últimos 2 tienen found=False garantizado."""
    graph = scenario.graph
    N = graph.n
    hosp_set = set(scenario.hospitals)
    rng = random.Random(seed)
    all_nodes = [i for i in range(N) if i not in hosp_set]

    queries: list[Query] = []
    qid = 0

    # (n-2) normal queries
    generated = 0
    attempts = 0
    while generated < n - 2 and attempts < n * 500:
        attempts += 1
        base = rng.choice(all_nodes)
        patient = rng.choice(all_nodes)
        if patient == base:
            continue
        queries.append(Query(base=base, patient=patient, id=qid))
        qid += 1
        generated += 1

    # Last 2: guaranteed no-solution — close all incoming edges to patient
    for _ in range(2):
        patient = rng.choice(all_nodes)
        base = rng.choice(all_nodes)
        while base == patient:
            base = rng.choice(all_nodes)
        for eid in graph.radj[patient]:
            scenario.closed.add(eid)
        queries.append(Query(base=base, patient=patient, id=qid))
        qid += 1

    return queries
