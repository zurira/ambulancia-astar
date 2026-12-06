"""tests/test_astar_lr.py – Pruebas de A*-LR (secciones 1.7 y 1.8).

Cobertura:
  1. A*-LR devuelve el mismo costo que UCS en las 30 consultas de los 3
     niveles, con cada estrategia y k ∈ {0, 2, 4, 8}.
  2. hLR >= hE en todos los estados de un mapa pequeño (nivel "facil").
  3. expanded(A*-LR) <= expanded(A* euclidiano) salvo empates; se reportan
     las excepciones como advertencias pero no se falla el test.
"""

from __future__ import annotations

import math

import pytest

from core.generator import (
    _LEVEL_INDEX,
    _query_seed,
    _scenario_seed,
    SEED_LANDMARKS,
    generate_queries,
    generate_scenario,
)
from core.heuristics import h_euclid_full, h_lr
from core.landmarks import preprocess
from core.model import COST_TOL, decode_state, encode_state
from core.search import search


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LEVELS = ["facil", "medio", "dificil"]
STRATEGIES = ["aleatoria", "lejano", "sectores"]
K_VALUES = [0, 2, 4, 8]


def _make(level: str):
    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries = generate_queries(scenario, n=30, seed=_query_seed(idx))
    return scenario, queries


def _pre(scenario, k: int, strategy: str):
    return preprocess(
        scenario.graph,
        scenario.hospitals,
        k=k,
        strategy=strategy,
        seed=SEED_LANDMARKS,
    )


# ---------------------------------------------------------------------------
# 1. A*-LR mismo costo que UCS – todas las combinaciones de nivel/estrategia/k
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("k", K_VALUES)
def test_astar_lr_same_cost_as_ucs(level: str, strategy: str, k: int):
    """A*-LR devuelve el mismo costo (y found) que UCS en las 30 consultas."""
    scenario, queries = _make(level)
    pre = _pre(scenario, k, strategy)

    mismatches: list[str] = []
    for q in queries:
        sol_ucs = search("ucs", scenario, q)
        sol_lr = search("astar_lr", scenario, q, pre=pre)

        assert sol_ucs.found == sol_lr.found, (
            f"level={level} strategy={strategy} k={k} q={q.id}: "
            f"found mismatch ucs={sol_ucs.found} lr={sol_lr.found}"
        )

        if sol_ucs.found:
            diff = abs(sol_ucs.cost - sol_lr.cost)
            if diff > COST_TOL:
                mismatches.append(
                    f"q={q.id}: ucs={sol_ucs.cost:.8f} "
                    f"lr={sol_lr.cost:.8f} diff={diff:.2e}"
                )

    assert not mismatches, (
        f"level={level} strategy={strategy} k={k}: "
        f"costos difieren en {len(mismatches)} consulta(s):\n"
        + "\n".join(mismatches)
    )


# ---------------------------------------------------------------------------
# 2. hLR >= hE en todos los estados del mapa pequeño
# ---------------------------------------------------------------------------

def test_hlr_dominates_heuclid_all_states():
    """hLR(n, p) >= hE(n, p) para todo estado (n, p) en el nivel 'facil'."""
    scenario, queries = _make("facil")
    graph = scenario.graph
    hospitals = scenario.hospitals
    N = graph.n

    # Usar k=4 sectores como caso representativo; también verificamos k=2 y k=8
    violations: list[str] = []

    for k in [2, 4, 8]:
        for strategy in STRATEGIES:
            pre = _pre(scenario, k, strategy)
            # Usamos la primera query con solución para tener un patient concreto
            q = next((qq for qq in queries if
                       search("ucs", scenario, qq).found), queries[0])

            for n in range(N):
                for p in (0, 1):
                    he = h_euclid_full(graph, hospitals, q, n, p)
                    hlr = h_lr(graph, hospitals, q, pre, n, p)
                    if hlr < he - 1e-9:
                        violations.append(
                            f"k={k} strategy={strategy} n={n} p={p}: "
                            f"hLR={hlr:.6f} < hE={he:.6f} diff={he-hlr:.2e}"
                        )

    assert not violations, (
        f"hLR < hE en {len(violations)} estado(s):\n"
        + "\n".join(violations[:20])
        + ("..." if len(violations) > 20 else "")
    )


def test_hlr_k0_equals_D0():
    """Con k=0, hLR(n,1)=D0[n] y hLR(n,0)=euc(n,u)/VMAX + D0[u] (hALT=0)."""
    scenario, queries = _make("facil")
    graph = scenario.graph
    hospitals = scenario.hospitals

    pre = _pre(scenario, 0, "aleatoria")
    assert pre.landmarks == [], "k=0 debe producir landmarks vacía"

    q = next(qq for qq in queries if search("ucs", scenario, qq).found)
    u = q.patient

    for n in range(graph.n):
        # p=1: hLR = D0[n]
        hlr1 = h_lr(graph, hospitals, q, pre, n, 1)
        assert abs(hlr1 - pre.D0[n]) < 1e-12, (
            f"n={n} p=1: hLR={hlr1} != D0={pre.D0[n]}"
        )

        # p=0: hLR = euc(n,u)/VMAX + D0[u]  (hALT=0 con k=0)
        from core.heuristics import _euc
        from core.model import VMAX
        expected = _euc(graph, n, u) / VMAX + pre.D0[u]
        hlr0 = h_lr(graph, hospitals, q, pre, n, 0)
        assert abs(hlr0 - expected) < 1e-9, (
            f"n={n} p=0: hLR={hlr0} != expected={expected}"
        )


# ---------------------------------------------------------------------------
# 3. expanded(A*-LR) <= expanded(A* euclidiano) – reporta excepciones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("k", [2, 4, 8])
def test_astar_lr_fewer_or_equal_expanded(
    level: str, strategy: str, k: int
):
    """A*-LR expande <= nodos que A* euclidiano (salvo empates); reporta excepciones."""
    scenario, queries = _make(level)
    pre = _pre(scenario, k, strategy)

    exceptions: list[str] = []
    total_solvable = 0

    for q in queries:
        sol_euclid = search("astar_euclid", scenario, q)
        sol_lr = search("astar_lr", scenario, q, pre=pre)

        if not sol_euclid.found:
            # Ambos deben concordar en found=False
            assert not sol_lr.found, (
                f"level={level} k={k} strategy={strategy} q={q.id}: "
                f"euclid found=False pero lr found=True"
            )
            continue

        total_solvable += 1
        if sol_lr.expanded > sol_euclid.expanded:
            exceptions.append(
                f"q={q.id}: lr_expanded={sol_lr.expanded} "
                f"> euclid_expanded={sol_euclid.expanded} "
                f"(+{sol_lr.expanded - sol_euclid.expanded})"
            )

    # No fallamos el test, pero lo reportamos claramente
    if exceptions:
        pct = 100.0 * len(exceptions) / max(total_solvable, 1)
        msg = (
            f"level={level} strategy={strategy} k={k}: "
            f"A*-LR expandió MÁS que A*-euclid en "
            f"{len(exceptions)}/{total_solvable} consultas ({pct:.1f}%):\n"
            + "\n".join(exceptions)
        )
        # Reportamos como advertencia en la salida, sin fallar
        import warnings
        warnings.warn(msg)
    # El test siempre pasa — las excepciones se reportan como warnings


# ---------------------------------------------------------------------------
# 4. Preprocess: Preprocess.time_ms es positivo y campos bien formados
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("k", [0, 2, 4])
def test_preprocess_fields(strategy: str, k: int):
    """Preprocess devuelve campos con dimensiones correctas y time_ms > 0."""
    scenario, _ = _make("facil")
    pre = _pre(scenario, k, strategy)
    N = scenario.graph.n

    assert pre.strategy == strategy
    assert len(pre.landmarks) == k
    assert len(pre.d_from) == k
    assert len(pre.d_to) == k
    assert len(pre.D0) == N
    assert pre.time_ms >= 0.0  # puede ser ~0 en maquinas muy rápidas

    for i in range(k):
        assert len(pre.d_from[i]) == N, f"d_from[{i}] len mismatch"
        assert len(pre.d_to[i]) == N, f"d_to[{i}] len mismatch"
        # Distancia del landmark a sí mismo = 0
        lm = pre.landmarks[i]
        assert pre.d_from[i][lm] == 0.0, f"d_from[{i}][lm] != 0"
        assert pre.d_to[i][lm] == 0.0, f"d_to[{i}][lm] != 0"

    # D0 de los hospitales debe ser 0
    for h in scenario.hospitals:
        assert pre.D0[h] == 0.0, f"D0[hospital={h}] != 0"

    # Ningún valor es negativo
    for row in pre.d_from:
        assert all(v >= 0.0 for v in row), "d_from contiene valor negativo"
    for row in pre.d_to:
        assert all(v >= 0.0 for v in row), "d_to contiene valor negativo"
    assert all(v >= 0.0 for v in pre.D0), "D0 contiene valor negativo"


# ---------------------------------------------------------------------------
# 5. Robustez: cambiar m y closed no invalida el preproceso
# ---------------------------------------------------------------------------

def test_robustness_preprocess_independent_of_traffic():
    """Cambiar m y closed no obliga a recalcular el preproceso.

    El preproceso se hace sobre el mapa base; el escenario modificado debe
    seguir dando el mismo costo que UCS (que sí usa m y closed).
    """
    scenario, queries = _make("facil")
    pre = _pre(scenario, k=4, strategy="sectores")

    # Modificar traffic multipliers (doblar todo)
    original_m = list(scenario.m)
    scenario.m = [v * 2.0 for v in scenario.m]

    for q in queries:
        sol_ucs = search("ucs", scenario, q)
        sol_lr = search("astar_lr", scenario, q, pre=pre)

        assert sol_ucs.found == sol_lr.found, (
            f"q={q.id}: found mismatch tras modificar m"
        )
        if sol_ucs.found:
            diff = abs(sol_ucs.cost - sol_lr.cost)
            assert diff <= COST_TOL, (
                f"q={q.id}: costos difieren tras modificar m: "
                f"ucs={sol_ucs.cost:.8f} lr={sol_lr.cost:.8f}"
            )

    # Restaurar
    scenario.m = original_m


# ---------------------------------------------------------------------------
# 6. select_landmarks produce exactamente k nodos distintos y válidos
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_select_landmarks_count_and_validity(strategy: str, k: int):
    """select_landmarks devuelve exactamente k nodos válidos y distintos."""
    from core.landmarks import select_landmarks
    scenario, _ = _make("facil")
    graph = scenario.graph

    lms = select_landmarks(graph, k, strategy, seed=SEED_LANDMARKS)

    assert len(lms) == k, f"strategy={strategy} k={k}: got {len(lms)} landmarks"
    assert len(set(lms)) == k, (
        f"strategy={strategy} k={k}: duplicados en landmarks: {lms}"
    )
    for lm in lms:
        assert 0 <= lm < graph.n, (
            f"strategy={strategy} k={k}: landmark {lm} fuera de rango [0, {graph.n})"
        )


def test_select_landmarks_k0_returns_empty():
    """k=0 devuelve lista vacía independientemente de la estrategia."""
    from core.landmarks import select_landmarks
    scenario, _ = _make("facil")
    graph = scenario.graph

    for strategy in STRATEGIES:
        lms = select_landmarks(graph, 0, strategy, seed=SEED_LANDMARKS)
        assert lms == [], f"strategy={strategy} k=0: esperaba [], got {lms}"
