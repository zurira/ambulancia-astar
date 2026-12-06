"""core/search.py – Algoritmos de búsqueda: BFS, UCS, A* euclidiano, A*-LR.

Fuente de verdad: contrato.md §§ 1.4, 1.5, 1.6, 1.9, 1.10.
"""

from __future__ import annotations

import heapq
import math
import time
from collections import deque

from core.heuristics import h_euclid_full, h_lr
from core.metrics import compute_b_star
from core.model import (
    COST_TOL,
    Preprocess,
    Query,
    Scenario,
    Solution,
    decode_state,
    encode_state,
)


# ---------------------------------------------------------------------------
# BFS  (§ 1.6)
# ---------------------------------------------------------------------------

def _bfs(
    scenario: Scenario,
    query: Query,
    record_events: bool,
) -> Solution:
    """BFS: cola FIFO, visitados al generar, meta al extraer."""
    graph = scenario.graph
    u = query.patient
    hosp_set = set(scenario.hospitals)
    closed_edges = scenario.closed
    m = scenario.m

    s0 = encode_state(query.base, 1 if query.base == u else 0)

    # State: s = 2*n + p
    frontier: deque[tuple[int, int, list[int], list[int]]] = deque()
    # (state, parent_state, path_states_so_far, path_edges_so_far)
    # To save memory we store parent dict and reconstruct
    parent_state: dict[int, int | None] = {s0: None}
    parent_edge: dict[int, int | None] = {s0: None}
    generated = 1
    expanded = 0
    discarded = 0
    events: list | None = [] if record_events else None

    if record_events:
        n0, p0 = decode_state(s0)
        events.append(("generado", n0, p0))  # type: ignore[union-attr]

    frontier.append(s0)

    t_start = time.perf_counter_ns()

    found_state: int | None = None

    while frontier:
        s = frontier.popleft()
        n, p = decode_state(s)

        # Meta al extraer
        if p == 1 and n in hosp_set:
            found_state = s
            break

        expanded += 1
        if record_events:
            events.append(("expandido", n, p))  # type: ignore[union-attr]

        for eid in graph.adj[n]:
            if eid in closed_edges:
                continue
            edge = graph.edges[eid]
            n2 = edge.dst
            p2 = 1 if n2 == u else p
            s2 = encode_state(n2, p2)

            if s2 in parent_state:
                discarded += 1
                if record_events:
                    events.append(("descartado_cerrado", n2, p2))  # type: ignore[union-attr]
                continue

            parent_state[s2] = s
            parent_edge[s2] = eid
            generated += 1
            frontier.append(s2)

            if record_events:
                events.append(("generado", n2, p2))  # type: ignore[union-attr]

    t_end = time.perf_counter_ns()
    time_ms = (t_end - t_start) / 1_000_000.0

    if found_state is None:
        return Solution(
            found=False,
            path_states=[],
            path_edges=[],
            cost=math.inf,
            steps=0,
            expanded=expanded,
            generated=generated,
            discarded=discarded,
            time_ms=time_ms,
            b_star=None,
            events=events,
            stage_split=None,
        )

    # Reconstruct path
    path_states: list[int] = []
    path_edges: list[int] = []
    cur = found_state
    while cur is not None:
        path_states.append(cur)
        pe = parent_edge[cur]
        if pe is not None:
            path_edges.append(pe)
        cur = parent_state[cur]  # type: ignore[assignment]
    path_states.reverse()
    path_edges.reverse()

    # Real cost with traffic
    cost = sum(m[eid] * graph.edges[eid].t0 for eid in path_edges)

    # stage_split: index where p first becomes 1
    stage_split: int | None = None
    for i, st in enumerate(path_states):
        if decode_state(st)[1] == 1:
            stage_split = i
            break

    if record_events:
        nf, pf = decode_state(found_state)
        events.append(("meta", nf, pf))  # type: ignore[union-attr]

    steps = len(path_edges)
    b_star = compute_b_star(expanded, steps)

    return Solution(
        found=True,
        path_states=path_states,
        path_edges=path_edges,
        cost=cost,
        steps=steps,
        expanded=expanded,
        generated=generated,
        discarded=discarded,
        time_ms=time_ms,
        b_star=b_star,
        events=events,
        stage_split=stage_split,
    )


# ---------------------------------------------------------------------------
# UCS / A*  common skeleton  (§ 1.6)
# ---------------------------------------------------------------------------

def _heapq_search(
    scenario: Scenario,
    query: Query,
    algo: str,
    pre: Preprocess | None,
    record_events: bool,
) -> Solution:
    """Shared skeleton for UCS, A* euclidean and A*-LR (§ 1.6).

    Frontier entries: (f, h, counter, s)
    Tie-breaking: lesser h first, then insertion order (counter).
    Goal test at extraction.
    No node reopening.
    """
    graph = scenario.graph
    u = query.patient
    hosp_set = set(scenario.hospitals)
    closed_edges = scenario.closed
    m = scenario.m

    # Heuristic selector
    if algo == "ucs":
        def heuristic(n: int, p: int) -> float:
            return 0.0
    elif algo == "astar_euclid":
        def heuristic(n: int, p: int) -> float:
            return h_euclid_full(graph, scenario.hospitals, query, n, p)
    elif algo == "astar_lr":
        assert pre is not None, "pre es obligatorio para astar_lr"
        def heuristic(n: int, p: int) -> float:
            return h_lr(graph, scenario.hospitals, query, pre, n, p)
    else:
        raise ValueError(f"Algoritmo desconocido: {algo!r}")

    s0 = encode_state(query.base, 1 if query.base == u else 0)
    n0, p0 = decode_state(s0)
    h0 = heuristic(n0, p0)

    # g[s] = best known cost to reach s
    g: dict[int, float] = {s0: 0.0}
    cerrados: set[int] = set()
    parent_state: dict[int, int | None] = {s0: None}
    parent_edge: dict[int, int | None] = {s0: None}

    counter = 0
    heap: list[tuple[float, float, int, int]] = []
    heapq.heappush(heap, (h0, h0, counter, s0))
    counter += 1

    generated = 1
    expanded = 0
    discarded = 0
    events: list | None = [] if record_events else None

    if record_events:
        events.append(("generado", n0, p0))  # type: ignore[union-attr]

    t_start = time.perf_counter_ns()

    found_state: int | None = None

    while heap:
        f_val, h_val, _, s = heapq.heappop(heap)

        if s in cerrados:
            discarded += 1
            if record_events:
                ns, ps = decode_state(s)
                events.append(("descartado_cerrado", ns, ps))  # type: ignore[union-attr]
            continue

        # Goal test at extraction
        ns, ps = decode_state(s)
        if ps == 1 and ns in hosp_set:
            found_state = s
            break

        cerrados.add(s)
        expanded += 1

        if record_events:
            events.append(("expandido", ns, ps))  # type: ignore[union-attr]

        g_s = g[s]

        for eid in graph.adj[ns]:
            if eid in closed_edges:
                continue
            edge = graph.edges[eid]
            n2 = edge.dst
            p2 = 1 if n2 == u else ps
            s2 = encode_state(n2, p2)

            if s2 in cerrados:
                discarded += 1
                if record_events:
                    events.append(("descartado_cerrado", n2, p2))  # type: ignore[union-attr]
                continue

            new_g = g_s + m[eid] * edge.t0

            if s2 in g and new_g >= g[s2] - COST_TOL:
                discarded += 1
                if record_events:
                    events.append(("descartado_sin_mejora", n2, p2))  # type: ignore[union-attr]
                continue

            g[s2] = new_g
            parent_state[s2] = s
            parent_edge[s2] = eid
            h2 = heuristic(n2, p2)
            f2 = new_g + h2
            heapq.heappush(heap, (f2, h2, counter, s2))
            counter += 1
            generated += 1

            if record_events:
                events.append(("generado", n2, p2))  # type: ignore[union-attr]

    t_end = time.perf_counter_ns()
    time_ms = (t_end - t_start) / 1_000_000.0

    if found_state is None:
        return Solution(
            found=False,
            path_states=[],
            path_edges=[],
            cost=math.inf,
            steps=0,
            expanded=expanded,
            generated=generated,
            discarded=discarded,
            time_ms=time_ms,
            b_star=None,
            events=events,
            stage_split=None,
        )

    # Reconstruct path
    path_states: list[int] = []
    path_edges: list[int] = []
    cur: int | None = found_state
    while cur is not None:
        path_states.append(cur)
        pe = parent_edge.get(cur)
        if pe is not None:
            path_edges.append(pe)
        cur = parent_state.get(cur)
    path_states.reverse()
    path_edges.reverse()

    cost = g[found_state]

    stage_split: int | None = None
    for i, st in enumerate(path_states):
        if decode_state(st)[1] == 1:
            stage_split = i
            break

    if record_events:
        nf, pf = decode_state(found_state)
        events.append(("meta", nf, pf))  # type: ignore[union-attr]

    steps = len(path_edges)
    b_star = compute_b_star(expanded, steps)

    return Solution(
        found=True,
        path_states=path_states,
        path_edges=path_edges,
        cost=cost,
        steps=steps,
        expanded=expanded,
        generated=generated,
        discarded=discarded,
        time_ms=time_ms,
        b_star=b_star,
        events=events,
        stage_split=stage_split,
    )


# ---------------------------------------------------------------------------
# Public API  (§ 1.4)
# ---------------------------------------------------------------------------

def search(
    algo: str,
    scenario: Scenario,
    query: Query,
    pre: Preprocess | None = None,
    record_events: bool = False,
) -> Solution:
    """Firma común de todos los algoritmos de búsqueda (§ 1.4).

    algo: "bfs" | "ucs" | "astar_euclid" | "astar_lr"
    """
    if algo == "bfs":
        return _bfs(scenario, query, record_events)
    elif algo in ("ucs", "astar_euclid"):
        return _heapq_search(scenario, query, algo, pre, record_events)
    elif algo == "astar_lr":
        if pre is None:
            raise ValueError("pre es obligatorio para astar_lr")
        return _heapq_search(scenario, query, algo, pre, record_events)
    else:
        raise ValueError(f"Algoritmo desconocido: {algo!r}. Opciones: bfs, ucs, astar_euclid, astar_lr")
