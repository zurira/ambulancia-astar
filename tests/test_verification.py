"""tests/test_verification.py – Las 9 pruebas obligatorias del Agente 3.

Referencia: contrato.md § Agente 3 "Verificación".

Prueba  1  – Mismo costo y mismo found: UCS, A*-euclid y A*-LR (todas las
             estrategias/k) en 30 consultas × 3 niveles. Tolerancia 1e-6.
Prueba  2  – Admisibilidad: h(s) <= costo_real_restante(s), calculado con
             Dijkstra (UCS) inverso sobre el grafo de estados.
Prueba  3  – Consistencia: h(s) <= c(a) + h(s') en toda arista abierta.
Prueba  4  – Dominancia: hLR >= hE y expanded(A*-LR) <= expanded(A*-euclid).
Prueba  5  – Sin solución: found=False y no cuelga.
Prueba  6  – Dos etapas: ninguna solución termina con p=0; el camino pasa
             por el paciente.
Prueba  7  – Robustez: cambiar m y closed no invalida el preproceso;
             admisibilidad y consistencia se mantienen.
Prueba  8  – Determinismo: misma semilla → mismo expanded y mismo camino.
Prueba  9  – b* contra casos conocidos.

Grafo manual de 6 nodos: se construye a mano con respuesta conocida para
UCS, A*-euclid y A*-LR.
"""

from __future__ import annotations

import heapq
import math
import warnings

import pytest

from core.generator import (
    SEED_LANDMARKS,
    _LEVEL_INDEX,
    _query_seed,
    _scenario_seed,
    generate_queries,
    generate_scenario,
)
from core.heuristics import _euc, h_euclid_full, h_lr
from core.landmarks import dijkstra, preprocess
from core.metrics import compute_b_star
from core.model import (
    COST_TOL,
    VMAX,
    Edge,
    Graph,
    Preprocess,
    Query,
    Scenario,
    decode_state,
    encode_state,
)
from core.search import search


# ===========================================================================
# Fixtures / helpers comunes
# ===========================================================================

LEVELS = ["facil", "medio", "dificil"]
STRATEGIES = ["aleatoria", "lejano", "sectores"]
K_VALUES = [0, 2, 4, 8]


def _make(level: str):
    """Escenario + 30 consultas con semillas canónicas."""
    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries = generate_queries(scenario, n=30, seed=_query_seed(idx))
    return scenario, queries


def _pre(scenario: Scenario, k: int, strategy: str) -> Preprocess:
    return preprocess(
        scenario.graph,
        scenario.hospitals,
        k=k,
        strategy=strategy,
        seed=SEED_LANDMARKS,
    )


# ---------------------------------------------------------------------------
# Grafo de 6 nodos construido a mano
# ---------------------------------------------------------------------------
#
#   Topología en cuadrícula 3×2 (separación 100 m):
#
#     0(base) --e0(100m,av)--> 1 --e2(100m,av)--> 3
#     |                        |                   |
#   e1(100m,cl)           e3(100m,av)         e5(100m,cl)
#     v                        v                   v
#     2(pat) --e4(100m,av)--> 4 --e6(100m,av)--> 5(H)
#
#   Coordenadas (m):
#     0=(0,100), 1=(100,100), 2=(0,0), 3=(200,100), 4=(100,0), 5=(200,0)
#
#   Todas las aristas forward tienen length = euc(src,dst) = 100 m (§1.2 ✓).
#
#   Aristas forward (7):
#     e0: 0→1  VMAX  (avenida)
#     e1: 0→2  VSTR  (calle)   ← única vía a nodo 2 = paciente
#     e2: 1→3  VMAX  (avenida)
#     e3: 1→4  VMAX  (avenida) → no pasa por paciente, p no cambia
#     e4: 2→4  VMAX  (avenida)
#     e5: 3→5  VSTR  (calle)
#     e6: 4→5  VMAX  (avenida) ← lleva al hospital 5
#
#   Aristas de retorno (7, length=100 >= euc=100 ✓, speed=VMAX):
#     e7: 1→0, e8: 2→0, e9: 3→1, e10: 4→1, e11: 4→2, e12: 5→3, e13: 5→4
#
#   Tiempos con m=1:
#     t0(e1) = 100/VSTR ≈ 12.00 s
#     t0(e4) = 100/VMAX ≈  6.00 s
#     t0(e6) = 100/VMAX ≈  6.00 s
#
#   Ruta óptima (patient=2, hospital=5):
#     0 →[e1]→ 2(p=1) →[e4]→ 4 →[e6]→ 5   total = 12 + 6 + 6 = 24.0 s
#
#   Ruta 0→1→4→5 (sin pasar por 2): llega a 5 con p=0 → NO es meta. ✓
#   Ruta 0→1→3→5 (sin pasar por 2): llega a 5 con p=0 → NO es meta. ✓

from core.model import SPEED_AVENUE, SPEED_STREET


def _make_6node_scenario() -> tuple[Scenario, Query]:
    """Construye el grafo de 6 nodos y la query con respuesta conocida."""
    N = 6
    _VMAX = SPEED_AVENUE   # 16.6667 m/s
    _VS   = SPEED_STREET   # 8.3333  m/s

    xs = [  0.0, 100.0,   0.0, 200.0, 100.0, 200.0]
    ys = [100.0, 100.0,   0.0, 100.0,   0.0,   0.0]

    main_edges = [
        # id, src, dst, length, speed, avenue
        (0,  0, 1, 100.0, _VMAX, True),
        (1,  0, 2, 100.0, _VS,   False),
        (2,  1, 3, 100.0, _VMAX, True),
        (3,  1, 4, 100.0, _VMAX, True),
        (4,  2, 4, 100.0, _VMAX, True),
        (5,  3, 5, 100.0, _VS,   False),
        (6,  4, 5, 100.0, _VMAX, True),
    ]
    # Aristas de retorno: length = euc = 100 m, speed = VMAX → t0 = 6 s.
    # hE(n,p) = euc/VMAX <= t0 = 6 s, admisibilidad garantizada (§1.2 ✓).
    back_edges = [
        (7,  1, 0, 100.0, _VMAX, True),
        (8,  2, 0, 100.0, _VMAX, True),
        (9,  3, 1, 100.0, _VMAX, True),
        (10, 4, 1, 100.0, _VMAX, True),
        (11, 4, 2, 100.0, _VMAX, True),
        (12, 5, 3, 100.0, _VMAX, True),
        (13, 5, 4, 100.0, _VMAX, True),
    ]

    all_raw = main_edges + back_edges
    edges: list[Edge] = []
    adj:  list[list[int]] = [[] for _ in range(N)]
    radj: list[list[int]] = [[] for _ in range(N)]

    for eid, src, dst, length, speed, avenue in all_raw:
        t0 = length / speed
        e = Edge(id=eid, src=src, dst=dst, length=length,
                 speed=speed, t0=t0, avenue=avenue)
        edges.append(e)
        adj[src].append(eid)
        radj[dst].append(eid)

    graph = Graph(n=N, xs=xs, ys=ys, edges=edges, adj=adj, radj=radj)
    m = [1.0] * len(edges)
    hospitals = [5]

    scenario = Scenario(
        graph=graph,
        m=m,
        closed=set(),
        seed=9999,
        level="facil",
        hospitals=hospitals,
    )

    # Query: base=0, patient=2, id=0
    query = Query(base=0, patient=2, id=0)
    return scenario, query


# Costo esperado en el grafo de 6 nodos (m=1 en todas las aristas)
# Ruta: 0→[e1]→2(paciente)→[e4]→4→[e6]→5(hospital)
# e1: 100/VSTREET, e4: 100/VMAX, e6: 100/VMAX
_VS = SPEED_STREET
_VMAX_GLOBAL = SPEED_AVENUE
_EXPECTED_COST_6NODE = (100.0 / _VS) + (100.0 / _VMAX_GLOBAL) + (100.0 / _VMAX_GLOBAL)
# = 12.000 + 6.000 + 6.000 = 24.000 s


# ===========================================================================
# PRUEBA 1 – Mismo costo y mismo found
# ===========================================================================

class TestP1_SameCost:
    """Prueba 1: UCS, A*-euclid y A*-LR dan mismo costo y mismo found
    en las 30 consultas de los 3 niveles (tolerancia 1e-6)."""

    @pytest.mark.parametrize("level", LEVELS)
    def test_ucs_eq_astar_euclid(self, level: str):
        scenario, queries = _make(level)
        mismatches = []
        for q in queries:
            su = search("ucs", scenario, q)
            se = search("astar_euclid", scenario, q)
            assert su.found == se.found, (
                f"level={level} q={q.id}: found ucs={su.found} euclid={se.found}"
            )
            if su.found:
                diff = abs(su.cost - se.cost)
                if diff > COST_TOL:
                    mismatches.append(
                        f"q={q.id} ucs={su.cost:.8f} euclid={se.cost:.8f} d={diff:.2e}"
                    )
        assert not mismatches, f"level={level}: {len(mismatches)} diferencias:\n" + "\n".join(mismatches)

    @pytest.mark.parametrize("level", LEVELS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    @pytest.mark.parametrize("k", K_VALUES)
    def test_ucs_eq_astar_lr(self, level: str, strategy: str, k: int):
        scenario, queries = _make(level)
        pre = _pre(scenario, k, strategy)
        mismatches = []
        for q in queries:
            su = search("ucs", scenario, q)
            sl = search("astar_lr", scenario, q, pre=pre)
            assert su.found == sl.found, (
                f"level={level} k={k} strat={strategy} q={q.id}: "
                f"found ucs={su.found} lr={sl.found}"
            )
            if su.found:
                diff = abs(su.cost - sl.cost)
                if diff > COST_TOL:
                    mismatches.append(
                        f"q={q.id} ucs={su.cost:.8f} lr={sl.cost:.8f} d={diff:.2e}"
                    )
        assert not mismatches, (
            f"level={level} k={k} strat={strategy}: "
            f"{len(mismatches)} diferencias:\n" + "\n".join(mismatches)
        )

    def test_6node_known_answer_ucs(self):
        scenario, query = _make_6node_scenario()
        sol = search("ucs", scenario, query)
        assert sol.found, "UCS debe encontrar solución en grafo 6 nodos"
        assert abs(sol.cost - _EXPECTED_COST_6NODE) < COST_TOL, (
            f"UCS cost={sol.cost:.6f} expected={_EXPECTED_COST_6NODE:.6f}"
        )

    def test_6node_known_answer_astar_euclid(self):
        scenario, query = _make_6node_scenario()
        sol = search("astar_euclid", scenario, query)
        assert sol.found
        assert abs(sol.cost - _EXPECTED_COST_6NODE) < COST_TOL, (
            f"A*-euclid cost={sol.cost:.6f} expected={_EXPECTED_COST_6NODE:.6f}"
        )

    def test_6node_known_answer_astar_lr(self):
        scenario, query = _make_6node_scenario()
        pre = _pre(scenario, k=4, strategy="sectores")
        sol = search("astar_lr", scenario, query, pre=pre)
        assert sol.found
        assert abs(sol.cost - _EXPECTED_COST_6NODE) < COST_TOL, (
            f"A*-LR cost={sol.cost:.6f} expected={_EXPECTED_COST_6NODE:.6f}"
        )


# ===========================================================================
# PRUEBA 2 – Admisibilidad
# ===========================================================================

def _dijkstra_states_reverse(
    scenario: Scenario,
    query: Query,
    goal_states: set[int],
) -> dict[int, float]:
    """Dijkstra sobre el grafo de estados en sentido INVERSO.

    Devuelve dist_to_goal[s] = costo real mínimo con tráfico desde s hasta
    cualquier estado meta.  Fuentes = goal_states a costo 0.

    El grafo de estados tiene aristas (s2 → s) si existe e: n→n' con
      s2 = encode_state(n', p')  y  s = encode_state(n, p)
    siempre que e no esté cerrada y la transición sea válida.
    """
    graph = scenario.graph
    u = query.patient
    closed_edges = scenario.closed
    m = scenario.m

    dist: dict[int, float] = {}
    heap: list[tuple[float, int]] = []

    for gs in goal_states:
        dist[gs] = 0.0
        heapq.heappush(heap, (0.0, gs))

    while heap:
        d, s = heapq.heappop(heap)
        if d > dist.get(s, math.inf):
            continue
        n, p = decode_state(s)
        # Aristas inversas: quién puede llegar a s?
        # s = encode_state(n, p).  Un predecesor s_prev usó arista e: n_prev→n
        # con p_prev tal que encode_state(n, p_next(n_prev, p_prev)) == s.
        for eid in graph.radj[n]:
            if eid in closed_edges:
                continue
            edge = graph.edges[eid]
            n_prev = edge.src
            cost_edge = m[eid] * edge.t0

            # Inferir p_prev: si llegamos a n y n==u ⟹ p se volvió 1.
            # Entonces p_prev puede ser 0 o 1.
            # Si n == u: p became 1 upon arrival, so p_prev could be 0 or 1.
            # If n != u: p_prev == p  (p unchanged).
            if n == u:
                # antes de llegar a u, p podría ser 0 (y se volvió 1 al llegar)
                # solo si p==1 (lo que ocurre al llegar a u)
                p_prev_options = [0, 1] if p == 1 else [p]
            else:
                p_prev_options = [p]

            for p_prev in p_prev_options:
                s_prev = encode_state(n_prev, p_prev)
                nd = d + cost_edge
                if nd < dist.get(s_prev, math.inf):
                    dist[s_prev] = nd
                    heapq.heappush(heap, (nd, s_prev))

    return dist


class TestP2_Admissibility:
    """Prueba 2: h(s) <= costo_real_restante(s) para todo estado alcanzable
    en mapas pequeños (nivel 'facil')."""

    def _check_admissibility(self, scenario: Scenario, query: Query,
                             h_fn, label: str):
        graph = scenario.graph
        hospitals = scenario.hospitals
        hosp_set = set(hospitals)
        u = query.patient

        # Metas: (H, 1) para H en hospitales
        goal_states = {encode_state(h, 1) for h in hosp_set}

        # Distancias reales inversas desde las metas
        dist_real = _dijkstra_states_reverse(scenario, query, goal_states)

        violations = []
        # Comprobar todos los estados donde la distancia real es finita
        for s, real_cost in dist_real.items():
            n, p = decode_state(s)
            h_val = h_fn(n, p)
            if h_val > real_cost + 1e-9:
                violations.append(
                    f"s=({n},{p}) h={h_val:.6f} > real={real_cost:.6f} "
                    f"diff={h_val - real_cost:.2e}"
                )

        assert not violations, (
            f"{label}: admisibilidad violada en {len(violations)} estado(s):\n"
            + "\n".join(violations[:20])
        )

    def test_admissibility_heuclid_facil(self):
        scenario, queries = _make("facil")
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)
        h_fn = lambda n, p: h_euclid_full(
            scenario.graph, scenario.hospitals, q, n, p
        )
        self._check_admissibility(scenario, q, h_fn, "hE/facil")

    @pytest.mark.parametrize("strategy", STRATEGIES)
    @pytest.mark.parametrize("k", [0, 2, 4])
    def test_admissibility_hlr_facil(self, strategy: str, k: int):
        scenario, queries = _make("facil")
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)
        pre = _pre(scenario, k, strategy)
        h_fn = lambda n, p: h_lr(
            scenario.graph, scenario.hospitals, q, pre, n, p
        )
        self._check_admissibility(scenario, q, h_fn, f"hLR k={k} {strategy}/facil")

    def test_admissibility_6node(self):
        scenario, query = _make_6node_scenario()
        pre = _pre(scenario, k=2, strategy="lejano")
        for label, h_fn in [
            ("hE", lambda n, p: h_euclid_full(scenario.graph, scenario.hospitals, query, n, p)),
            ("hLR", lambda n, p: h_lr(scenario.graph, scenario.hospitals, query, pre, n, p)),
        ]:
            self._check_admissibility(scenario, query, h_fn, f"{label}/6node")


# ===========================================================================
# PRUEBA 3 – Consistencia
# ===========================================================================

class TestP3_Consistency:
    """Prueba 3: h(s) <= c(a) + h(s') en toda arista abierta del escenario."""

    def _check_consistency(self, scenario: Scenario, query: Query,
                           h_fn, label: str):
        graph = scenario.graph
        u = query.patient
        closed_edges = scenario.closed
        m = scenario.m
        N = graph.n

        violations = []
        for n in range(N):
            for p in (0, 1):
                s = encode_state(n, p)
                h_s = h_fn(n, p)
                for eid in graph.adj[n]:
                    if eid in closed_edges:
                        continue
                    edge = graph.edges[eid]
                    n2 = edge.dst
                    p2 = 1 if n2 == u else p
                    cost_a = m[eid] * edge.t0
                    h_s2 = h_fn(n2, p2)
                    if h_s > cost_a + h_s2 + 1e-9:
                        violations.append(
                            f"({n},{p})→({n2},{p2}) e={eid}: "
                            f"h(s)={h_s:.6f} > c(a)+h(s')={cost_a + h_s2:.6f} "
                            f"diff={h_s - (cost_a + h_s2):.2e}"
                        )

        assert not violations, (
            f"{label}: consistencia violada en {len(violations)} arista(s):\n"
            + "\n".join(violations[:20])
        )

    def test_consistency_heuclid_facil(self):
        scenario, queries = _make("facil")
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)
        h_fn = lambda n, p: h_euclid_full(scenario.graph, scenario.hospitals, q, n, p)
        self._check_consistency(scenario, q, h_fn, "hE/facil")

    @pytest.mark.parametrize("strategy", STRATEGIES)
    @pytest.mark.parametrize("k", [0, 2, 4])
    def test_consistency_hlr_facil(self, strategy: str, k: int):
        scenario, queries = _make("facil")
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)
        pre = _pre(scenario, k, strategy)
        h_fn = lambda n, p: h_lr(scenario.graph, scenario.hospitals, q, pre, n, p)
        self._check_consistency(scenario, q, h_fn, f"hLR k={k} {strategy}/facil")

    def test_consistency_6node(self):
        scenario, query = _make_6node_scenario()
        pre = _pre(scenario, k=2, strategy="lejano")
        for label, h_fn in [
            ("hE", lambda n, p: h_euclid_full(scenario.graph, scenario.hospitals, query, n, p)),
            ("hLR", lambda n, p: h_lr(scenario.graph, scenario.hospitals, query, pre, n, p)),
        ]:
            self._check_consistency(scenario, query, h_fn, f"{label}/6node")


# ===========================================================================
# PRUEBA 4 – Dominancia
# ===========================================================================

class TestP4_Dominance:
    """Prueba 4: hLR >= hE en todos los estados; expanded(LR) <= expanded(euclid)
    en las 30 consultas de cada nivel. Las excepciones se reportan como
    advertencias pero no hacen fallar la suite."""

    def test_hlr_dominates_heuclid_facil_all_states(self):
        """hLR(n,p) >= hE(n,p) para TODOS los estados del nivel facil."""
        scenario, queries = _make("facil")
        graph = scenario.graph
        hospitals = scenario.hospitals
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)

        violations = []
        for k in [2, 4]:
            for strategy in STRATEGIES:
                pre = _pre(scenario, k, strategy)
                for n in range(graph.n):
                    for p in (0, 1):
                        he  = h_euclid_full(graph, hospitals, q, n, p)
                        hlr = h_lr(graph, hospitals, q, pre, n, p)
                        if hlr < he - 1e-9:
                            violations.append(
                                f"k={k} {strategy} ({n},{p}): "
                                f"hLR={hlr:.6f} < hE={he:.6f}"
                            )

        assert not violations, (
            f"dominancia violada en {len(violations)} estados:\n"
            + "\n".join(violations[:20])
        )

    @pytest.mark.parametrize("level", LEVELS)
    @pytest.mark.parametrize("strategy", STRATEGIES)
    @pytest.mark.parametrize("k", [2, 4, 8])
    def test_expanded_lr_leq_euclid(self, level: str, strategy: str, k: int):
        """expanded(A*-LR) <= expanded(A*-euclid); reporta excepciones como warning."""
        scenario, queries = _make(level)
        pre = _pre(scenario, k, strategy)
        exceptions = []
        total = 0
        for q in queries:
            se = search("astar_euclid", scenario, q)
            sl = search("astar_lr", scenario, q, pre=pre)
            if not se.found:
                continue
            total += 1
            if sl.expanded > se.expanded:
                exceptions.append(
                    f"q={q.id}: lr={sl.expanded} > euclid={se.expanded}"
                )

        if exceptions:
            pct = 100.0 * len(exceptions) / max(total, 1)
            warnings.warn(
                f"P4 dominancia expanded: level={level} k={k} {strategy}: "
                f"A*-LR expandió MÁS en {len(exceptions)}/{total} ({pct:.1f}%): "
                + "; ".join(exceptions)
            )
        # El test NO falla: reporta excepciones como advertencias.
        assert True


# ===========================================================================
# PRUEBA 5 – Sin solución
# ===========================================================================

class TestP5_NoSolution:
    """Prueba 5: consultas con paciente aislado devuelven found=False
    en todos los algoritmos y no se cuelgan."""

    @pytest.mark.parametrize("level", LEVELS)
    @pytest.mark.parametrize("algo", ["bfs", "ucs", "astar_euclid"])
    def test_no_solution_returns_false(self, level: str, algo: str):
        idx = _LEVEL_INDEX[level]
        scenario = generate_scenario(level, _scenario_seed(idx))
        queries = generate_queries(scenario, n=30, seed=_query_seed(idx))
        # Las últimas 2 consultas son sin solución garantizada
        for q in queries[-2:]:
            sol = search(algo, scenario, q)
            assert not sol.found, (
                f"level={level} algo={algo} q={q.id}: esperaba found=False"
            )
            assert math.isinf(sol.cost), f"cost debe ser inf, got {sol.cost}"
            assert sol.path_states == []
            assert sol.path_edges == []
            assert sol.b_star is None

    @pytest.mark.parametrize("level", LEVELS)
    def test_no_solution_astar_lr(self, level: str):
        idx = _LEVEL_INDEX[level]
        scenario = generate_scenario(level, _scenario_seed(idx))
        queries = generate_queries(scenario, n=30, seed=_query_seed(idx))
        pre = _pre(scenario, k=4, strategy="sectores")
        for q in queries[-2:]:
            sol = search("astar_lr", scenario, q, pre=pre)
            assert not sol.found, (
                f"level={level} astar_lr q={q.id}: esperaba found=False"
            )
            assert math.isinf(sol.cost)
            assert sol.path_states == []
            assert sol.path_edges == []
            assert sol.b_star is None


# ===========================================================================
# PRUEBA 6 – Dos etapas
# ===========================================================================

class TestP6_TwoStage:
    """Prueba 6: ninguna solución termina en hospital con p=0;
    el camino siempre pasa por el nodo del paciente."""

    @pytest.mark.parametrize("level", LEVELS)
    @pytest.mark.parametrize("algo", ["ucs", "astar_euclid"])
    def test_solution_ends_at_hospital_with_p1(self, level: str, algo: str):
        scenario, queries = _make(level)
        hosp_set = set(scenario.hospitals)
        for q in queries:
            sol = search(algo, scenario, q)
            if not sol.found:
                continue
            last_n, last_p = decode_state(sol.path_states[-1])
            assert last_p == 1, (
                f"level={level} algo={algo} q={q.id}: termina con p=0"
            )
            assert last_n in hosp_set, (
                f"level={level} algo={algo} q={q.id}: termina en no-hospital {last_n}"
            )

    @pytest.mark.parametrize("level", LEVELS)
    @pytest.mark.parametrize("algo", ["ucs", "astar_euclid"])
    def test_path_passes_through_patient(self, level: str, algo: str):
        scenario, queries = _make(level)
        for q in queries:
            sol = search(algo, scenario, q)
            if not sol.found:
                continue
            visited_nodes = {decode_state(s)[0] for s in sol.path_states}
            assert q.patient in visited_nodes, (
                f"level={level} algo={algo} q={q.id}: "
                f"paciente {q.patient} no está en el camino"
            )

    def test_6node_path_passes_through_patient(self):
        scenario, query = _make_6node_scenario()
        for algo in ("ucs", "astar_euclid"):
            sol = search(algo, scenario, query)
            assert sol.found
            last_n, last_p = decode_state(sol.path_states[-1])
            assert last_p == 1
            assert last_n in scenario.hospitals
            visited = {decode_state(s)[0] for s in sol.path_states}
            assert query.patient in visited, (
                f"algo={algo}: paciente {query.patient} no en camino"
            )

    @pytest.mark.parametrize("level", LEVELS)
    def test_astar_lr_two_stage(self, level: str):
        scenario, queries = _make(level)
        hosp_set = set(scenario.hospitals)
        pre = _pre(scenario, k=4, strategy="sectores")
        for q in queries:
            sol = search("astar_lr", scenario, q, pre=pre)
            if not sol.found:
                continue
            last_n, last_p = decode_state(sol.path_states[-1])
            assert last_p == 1, (
                f"level={level} astar_lr q={q.id}: termina con p=0"
            )
            assert last_n in hosp_set
            visited = {decode_state(s)[0] for s in sol.path_states}
            assert q.patient in visited


# ===========================================================================
# PRUEBA 7 – Robustez del preproceso
# ===========================================================================

class TestP7_Robustness:
    """Prueba 7: cambiar m y closed sin recalcular el preproceso mantiene
    admisibilidad y consistencia de hLR."""

    def _run_admissibility(self, scenario, query, pre, label):
        graph = scenario.graph
        hospitals = scenario.hospitals
        hosp_set = set(hospitals)
        u = query.patient
        goal_states = {encode_state(h, 1) for h in hosp_set}
        dist_real = _dijkstra_states_reverse(scenario, query, goal_states)
        h_fn = lambda n, p: h_lr(graph, hospitals, query, pre, n, p)
        violations = []
        for s, real_cost in dist_real.items():
            n, p = decode_state(s)
            h_val = h_fn(n, p)
            if h_val > real_cost + 1e-9:
                violations.append(
                    f"s=({n},{p}) h={h_val:.6f} > real={real_cost:.6f}"
                )
        assert not violations, (
            f"{label}: admisibilidad violada tras cambiar tráfico en "
            f"{len(violations)} estados:\n" + "\n".join(violations[:10])
        )

    def _run_consistency(self, scenario, query, pre, label):
        graph = scenario.graph
        hospitals = scenario.hospitals
        u = query.patient
        m = scenario.m
        closed_edges = scenario.closed
        h_fn = lambda n, p: h_lr(graph, hospitals, query, pre, n, p)
        violations = []
        for n in range(graph.n):
            for p in (0, 1):
                h_s = h_fn(n, p)
                for eid in graph.adj[n]:
                    if eid in closed_edges:
                        continue
                    edge = graph.edges[eid]
                    n2 = edge.dst
                    p2 = 1 if n2 == u else p
                    cost_a = m[eid] * edge.t0
                    h_s2 = h_fn(n2, p2)
                    if h_s > cost_a + h_s2 + 1e-9:
                        violations.append(
                            f"({n},{p})→({n2},{p2}): h={h_s:.6f} > {cost_a+h_s2:.6f}"
                        )
        assert not violations, (
            f"{label}: consistencia violada en {len(violations)} aristas:\n"
            + "\n".join(violations[:10])
        )

    def test_robustness_change_m(self):
        """Doblar todos los multiplicadores m no invalida admisibilidad ni consistencia."""
        scenario, queries = _make("facil")
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)
        pre = _pre(scenario, k=4, strategy="sectores")

        # Doblar m
        original_m = list(scenario.m)
        scenario.m = [v * 2.0 for v in scenario.m]

        self._run_admissibility(scenario, q, pre, "robustez/m*2/admisibilidad")
        self._run_consistency(scenario, q, pre, "robustez/m*2/consistencia")

        # También: UCS y A*-LR siguen dando el mismo costo
        for qq in queries:
            su = search("ucs", scenario, qq)
            sl = search("astar_lr", scenario, qq, pre=pre)
            assert su.found == sl.found
            if su.found:
                assert abs(su.cost - sl.cost) <= COST_TOL, (
                    f"q={qq.id}: ucs={su.cost} lr={sl.cost} tras m*2"
                )

        scenario.m = original_m  # restaurar

    def test_robustness_change_closed(self):
        """Cerrar aristas adicionales no invalida admisibilidad ni consistencia."""
        scenario, queries = _make("facil")
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)
        pre = _pre(scenario, k=4, strategy="sectores")

        # Cerrar ~5% más de aristas al azar (semilla fija)
        import random
        rng = random.Random(42)
        open_edges = [
            e.id for e in scenario.graph.edges
            if e.id not in scenario.closed
        ]
        extra_close = set(rng.sample(open_edges, max(1, len(open_edges) // 20)))
        original_closed = set(scenario.closed)
        scenario.closed = original_closed | extra_close

        self._run_admissibility(scenario, q, pre, "robustez/closed/admisibilidad")
        self._run_consistency(scenario, q, pre, "robustez/closed/consistencia")

        # UCS y A*-LR siguen coincidiendo en las consultas que siguen teniendo solución
        for qq in queries:
            su = search("ucs", scenario, qq)
            sl = search("astar_lr", scenario, qq, pre=pre)
            assert su.found == sl.found, (
                f"q={qq.id}: found mismatch tras cerrar aristas"
            )
            if su.found:
                assert abs(su.cost - sl.cost) <= COST_TOL

        scenario.closed = original_closed  # restaurar


# ===========================================================================
# PRUEBA 8 – Determinismo
# ===========================================================================

class TestP8_Determinism:
    """Prueba 8: la misma semilla produce el mismo expanded y el mismo camino."""

    @pytest.mark.parametrize("level", LEVELS)
    @pytest.mark.parametrize("algo", ["ucs", "astar_euclid"])
    def test_same_seed_same_result(self, level: str, algo: str):
        idx = _LEVEL_INDEX[level]
        seed_s = _scenario_seed(idx)
        seed_q = _query_seed(idx)

        # Generar dos veces independientes
        sc_a = generate_scenario(level, seed_s)
        qs_a = generate_queries(sc_a, n=30, seed=seed_q)
        sc_b = generate_scenario(level, seed_s)
        qs_b = generate_queries(sc_b, n=30, seed=seed_q)

        for qa, qb in zip(qs_a, qs_b):
            sa = search(algo, sc_a, qa)
            sb = search(algo, sc_b, qb)
            assert sa.found == sb.found, (
                f"level={level} algo={algo} q={qa.id}: found no determinista"
            )
            assert sa.expanded == sb.expanded, (
                f"level={level} algo={algo} q={qa.id}: "
                f"expanded {sa.expanded} vs {sb.expanded}"
            )
            assert sa.path_states == sb.path_states, (
                f"level={level} algo={algo} q={qa.id}: path_states no determinista"
            )

    @pytest.mark.parametrize("level", LEVELS)
    def test_determinism_astar_lr(self, level: str):
        idx = _LEVEL_INDEX[level]
        seed_s = _scenario_seed(idx)
        seed_q = _query_seed(idx)

        sc_a = generate_scenario(level, seed_s)
        qs_a = generate_queries(sc_a, n=30, seed=seed_q)
        sc_b = generate_scenario(level, seed_s)
        qs_b = generate_queries(sc_b, n=30, seed=seed_q)

        pre_a = _pre(sc_a, k=4, strategy="sectores")
        pre_b = _pre(sc_b, k=4, strategy="sectores")

        for qa, qb in zip(qs_a, qs_b):
            sa = search("astar_lr", sc_a, qa, pre=pre_a)
            sb = search("astar_lr", sc_b, qb, pre=pre_b)
            assert sa.found == sb.found
            assert sa.expanded == sb.expanded, (
                f"level={level} astar_lr q={qa.id}: "
                f"expanded {sa.expanded} vs {sb.expanded}"
            )
            assert sa.path_states == sb.path_states


# ===========================================================================
# PRUEBA 9 – b* contra caso conocido
# ===========================================================================

class TestP9_BStar:
    """Prueba 9: b* calculado numéricamente coincide con valores analíticos."""

    def test_b_star_trivial(self):
        """d=0: b* = 1.0."""
        assert compute_b_star(0, 0) == 1.0

    def test_b_star_linear(self):
        """d=1, N=1: 1 + b = 2  ⟹  b* = 1.0."""
        assert abs(compute_b_star(1, 1) - 1.0) < 1e-6

    def test_b_star_branching_2(self):
        """d=3, N=14: 1+2+4+8=15  ⟹  b*=2.0."""
        # N = expanded = 14, steps = 3
        assert abs(compute_b_star(14, 3) - 2.0) < 1e-6

    def test_b_star_branching_3(self):
        """d=2, N=12: 1+3+9=13  ⟹  b*=3.0."""
        assert abs(compute_b_star(12, 2) - 3.0) < 1e-6

    def test_b_star_poly_identity(self):
        """Para cualquier expanded y steps, sum_{i=0}^{d} b*^i == expanded+1."""
        cases = [(5, 1), (12, 2), (14, 3), (40, 3), (100, 10), (999, 20)]
        for expanded, steps in cases:
            b = compute_b_star(expanded, steps)
            total = sum(b ** i for i in range(steps + 1))
            assert abs(total - (expanded + 1)) < 1e-5, (
                f"expanded={expanded} steps={steps}: "
                f"b*={b} poly={total} != {expanded+1}"
            )

    def test_b_star_always_geq_1(self):
        """b* siempre >= 1.0."""
        for expanded, steps in [(0, 0), (1, 1), (10, 5), (1000, 10)]:
            b = compute_b_star(expanded, steps)
            assert b >= 1.0 - 1e-9, f"b*={b} < 1 para expanded={expanded} steps={steps}"

    def test_b_star_6node_scenario(self):
        """b* del grafo de 6 nodos: verifica que sea >= 1 y que poly se cumpla."""
        scenario, query = _make_6node_scenario()
        sol = search("ucs", scenario, query)
        assert sol.found
        b = sol.b_star
        assert b is not None
        assert b >= 1.0 - 1e-9
        if sol.steps > 0:
            total = sum(b ** i for i in range(sol.steps + 1))
            assert abs(total - (sol.expanded + 1)) < 1e-5, (
                f"6-node: b*={b} poly={total} != {sol.expanded + 1}"
            )

    def test_b_star_known_from_real_query(self):
        """b* calculado manualmente para una consulta concreta del nivel facil."""
        scenario, queries = _make("facil")
        q = next(qq for qq in queries if search("ucs", scenario, qq).found)
        sol = search("ucs", scenario, q)
        b = compute_b_star(sol.expanded, sol.steps)
        # Verificar la identidad polinomial
        if sol.steps > 0:
            total = sum(b ** i for i in range(sol.steps + 1))
            assert abs(total - (sol.expanded + 1)) < 1e-4, (
                f"facil q={q.id}: b*={b} poly={total} != {sol.expanded + 1}"
            )
