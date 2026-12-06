"""tests/test_core.py – Pruebas rápidas del núcleo.

Cubre:
  1. Mapa base fuertemente conexo en los 3 niveles.
  2. UCS y A* euclidiano dan el mismo costo en las 30 consultas de cada nivel.
  3. b_star contra un caso conocido.
  4. Determinismo: misma semilla → mismos expanded y camino.
"""

from __future__ import annotations

import math
from collections import deque

import pytest

from core.generator import (
    _LEVEL_INDEX,
    _query_seed,
    _scenario_seed,
    generate_queries,
    generate_scenario,
)
from core.metrics import compute_b_star
from core.model import COST_TOL, decode_state
from core.search import search


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LEVELS = ["facil", "medio", "dificil"]


def _make(level: str):
    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries = generate_queries(scenario, n=30, seed=_query_seed(idx))
    return scenario, queries


def _bfs_reach(n: int, start: int, adj_nodes: list[list[int]]) -> int:
    """Returns the number of nodes reachable from start via adj_nodes (node lists)."""
    vis = [False] * n
    vis[start] = True
    q = deque([start])
    count = 1
    while q:
        v = q.popleft()
        for w in adj_nodes[v]:
            if not vis[w]:
                vis[w] = True
                count += 1
                q.append(w)
    return count


def _strong_connectivity(scenario) -> bool:
    """Check the base graph is strongly connected."""
    graph = scenario.graph
    N = graph.n

    # Build node-level forward and backward adjacency
    fwd: list[list[int]] = [[] for _ in range(N)]
    bwd: list[list[int]] = [[] for _ in range(N)]
    for e in graph.edges:
        fwd[e.src].append(e.dst)
        bwd[e.dst].append(e.src)

    return (
        _bfs_reach(N, 0, fwd) == N
        and _bfs_reach(N, 0, bwd) == N
    )


# ---------------------------------------------------------------------------
# 1. Mapa base fuertemente conexo
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_strongly_connected(level: str):
    scenario, _ = _make(level)
    assert _strong_connectivity(scenario), (
        f"El grafo base del nivel '{level}' NO es fuertemente conexo."
    )


# ---------------------------------------------------------------------------
# 2. UCS == A* euclidiano en las 30 consultas de cada nivel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_ucs_astar_same_cost(level: str):
    scenario, queries = _make(level)
    mismatches = []
    for q in queries:
        sol_ucs = search("ucs", scenario, q)
        sol_astar = search("astar_euclid", scenario, q)

        # found must agree
        assert sol_ucs.found == sol_astar.found, (
            f"Level={level} q={q.id}: found mismatch "
            f"ucs={sol_ucs.found} astar={sol_astar.found}"
        )

        if sol_ucs.found:
            diff = abs(sol_ucs.cost - sol_astar.cost)
            if diff > COST_TOL:
                mismatches.append(
                    f"q={q.id}: ucs={sol_ucs.cost:.6f} astar={sol_astar.cost:.6f} diff={diff:.2e}"
                )

    assert not mismatches, (
        f"Level={level}: costos difieren en {len(mismatches)} consultas:\n"
        + "\n".join(mismatches)
    )


# ---------------------------------------------------------------------------
# 3. b_star contra caso conocido
# ---------------------------------------------------------------------------

def test_b_star_known_cases():
    # d=1, N=1: 1 + b = 2  → b* = 1.0
    assert abs(compute_b_star(1, 1) - 1.0) < 1e-6

    # d=2, N=2: 1 + b + b^2 = 3  → b^2 + b - 2 = 0 → b = 1.0
    assert abs(compute_b_star(2, 2) - 1.0) < 1e-6

    # d=0: b* = 1.0
    assert compute_b_star(0, 0) == 1.0

    # d=1, N=5: 1 + b = 6 → b = 5.0
    assert abs(compute_b_star(5, 1) - 5.0) < 1e-6

    # d=2, N=12: 1 + b + b^2 = 13 → b = 3.0  (1+3+9=13)
    assert abs(compute_b_star(12, 2) - 3.0) < 1e-6

    # d=3, N=40: 1 + b + b^2 + b^3 = 41
    # b=3: 1+3+9+27=40, b=3.something
    # Try b=3.1: 1+3.1+9.61+29.79=43.5 → too high
    # Numerical: solve 1+b+b^2+b^3=41
    b = compute_b_star(40, 3)
    total = sum(b**i for i in range(4))
    assert abs(total - 41.0) < 1e-6, f"b*={b}, sum={total}"

    # b* must always be >= 1
    for expanded, steps in [(10, 5), (100, 10), (1000, 20)]:
        b = compute_b_star(expanded, steps)
        assert b >= 1.0 - 1e-9, f"b*={b} < 1 for expanded={expanded} steps={steps}"
        # verify polynomial
        total = sum(b**i for i in range(steps + 1))
        assert abs(total - (expanded + 1)) < 1e-5, (
            f"poly({b}, {steps})={total} != {expanded+1}"
        )


# ---------------------------------------------------------------------------
# 4. Determinismo: misma semilla → mismos expanded y camino
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_determinism(level: str):
    idx = _LEVEL_INDEX[level]
    seed_s = _scenario_seed(idx)
    seed_q = _query_seed(idx)

    scenario_a = generate_scenario(level, seed_s)
    queries_a = generate_queries(scenario_a, n=30, seed=seed_q)

    scenario_b = generate_scenario(level, seed_s)
    queries_b = generate_queries(scenario_b, n=30, seed=seed_q)

    for qa, qb in zip(queries_a, queries_b):
        assert qa.base == qb.base and qa.patient == qb.patient, (
            f"Queries differ for level={level} id={qa.id}"
        )

        sol_a = search("ucs", scenario_a, qa)
        sol_b = search("ucs", scenario_b, qb)

        assert sol_a.found == sol_b.found, (
            f"Level={level} q={qa.id}: found not deterministic"
        )
        assert sol_a.expanded == sol_b.expanded, (
            f"Level={level} q={qa.id}: expanded not deterministic "
            f"({sol_a.expanded} vs {sol_b.expanded})"
        )
        assert sol_a.path_states == sol_b.path_states, (
            f"Level={level} q={qa.id}: path_states not deterministic"
        )


# ---------------------------------------------------------------------------
# 5. Consultas sin solución devuelven found=False y no cuelgan
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_no_solution_queries(level: str):
    """Los últimos 2 queries de cada nivel deben tener found=False."""
    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries = generate_queries(scenario, n=30, seed=_query_seed(idx))

    # Last 2 are the forced no-solution queries
    no_sol = queries[-2:]
    assert len(no_sol) == 2

    for q in no_sol:
        for algo in ("bfs", "ucs", "astar_euclid"):
            sol = search(algo, scenario, q)
            assert not sol.found, (
                f"Level={level} algo={algo} q={q.id}: "
                f"expected found=False but got found=True"
            )
            assert sol.cost == math.inf
            assert sol.path_states == []
            assert sol.path_edges == []
            assert sol.b_star is None


# ---------------------------------------------------------------------------
# 6. Two-stage correctness: path passes through patient, ends at hospital with p=1
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
def test_two_stage_path(level: str):
    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries = generate_queries(scenario, n=30, seed=_query_seed(idx))
    hosp_set = set(scenario.hospitals)

    for q in queries:
        sol = search("ucs", scenario, q)
        if not sol.found:
            continue

        # Last state must be (H, 1) for some H in hospitals
        last_n, last_p = decode_state(sol.path_states[-1])
        assert last_p == 1, (
            f"Level={level} q={q.id}: solution ends with p=0 (no patient)"
        )
        assert last_n in hosp_set, (
            f"Level={level} q={q.id}: solution ends at non-hospital node {last_n}"
        )

        # Patient must appear in path
        patient_found = any(
            decode_state(s)[0] == q.patient
            for s in sol.path_states
        )
        assert patient_found, (
            f"Level={level} q={q.id}: patient node {q.patient} not in path"
        )
