"""tests/test_smoke.py – Pruebas de humo: solo verifican que los módulos
importan correctamente y que los dataclass del contrato existen con los
campos y tipos esperados.

No prueban lógica (todos los módulos lanzan NotImplementedError).
Sirven como punto de control de la Fase 0 del contrato (§ Agente 0).
"""

from __future__ import annotations

import math
from dataclasses import fields


# ---------------------------------------------------------------------------
# Importaciones del núcleo
# ---------------------------------------------------------------------------

from core.model import (
    VMAX,
    COST_TOL,
    GRID_SEP,
    SPEED_AVENUE,
    SPEED_STREET,
    Edge,
    Graph,
    Preprocess,
    Query,
    Scenario,
    Solution,
    decode_state,
    encode_state,
)
from core import generator, search, heuristics, landmarks, metrics
from gui import app
from experiments import run_experiments


# ---------------------------------------------------------------------------
# Constantes (§ 1.2)
# ---------------------------------------------------------------------------

def test_vmax_value():
    """VMAX = 60 km/h = 16.6667 m/s con tolerancia 1e-4."""
    assert abs(VMAX - 60_000 / 3600) < 1e-4


def test_cost_tol():
    assert COST_TOL == 1e-6


def test_speed_avenue_equals_vmax():
    assert SPEED_AVENUE == VMAX


def test_speed_street():
    assert abs(SPEED_STREET - 30_000 / 3600) < 1e-4


def test_grid_sep():
    assert GRID_SEP == 100.0


# ---------------------------------------------------------------------------
# Codificación de estado (§ 1.3)
# ---------------------------------------------------------------------------

def test_encode_decode_roundtrip():
    for n in range(10):
        for p in (0, 1):
            s = encode_state(n, p)
            assert decode_state(s) == (n, p)


def test_encode_formula():
    assert encode_state(3, 0) == 6
    assert encode_state(3, 1) == 7
    assert encode_state(0, 0) == 0
    assert encode_state(0, 1) == 1


def test_decode_formula():
    assert decode_state(6) == (3, 0)
    assert decode_state(7) == (3, 1)


# ---------------------------------------------------------------------------
# Edge (§ 1.3)
# ---------------------------------------------------------------------------

def test_edge_fields():
    expected = {"id", "src", "dst", "length", "speed", "t0", "avenue"}
    actual = {f.name for f in fields(Edge)}
    assert actual == expected


def test_edge_frozen():
    e = Edge(id=0, src=0, dst=1, length=100.0, speed=VMAX, t0=100.0 / VMAX, avenue=True)
    try:
        e.id = 1  # type: ignore[misc]
        assert False, "Edge debe ser frozen"
    except Exception:
        pass


def test_edge_instantiation():
    e = Edge(id=0, src=0, dst=1, length=100.0, speed=SPEED_STREET,
             t0=100.0 / SPEED_STREET, avenue=False)
    assert e.src == 0
    assert e.dst == 1
    assert e.avenue is False
    assert math.isclose(e.t0, e.length / e.speed)


# ---------------------------------------------------------------------------
# Graph (§ 1.3)
# ---------------------------------------------------------------------------

def test_graph_attributes():
    g = Graph(n=2, xs=[0.0, 100.0], ys=[0.0, 0.0], edges=[], adj=[[], []], radj=[[], []])
    assert g.n == 2
    assert len(g.xs) == 2
    assert len(g.ys) == 2
    assert isinstance(g.adj, list)
    assert isinstance(g.radj, list)


# ---------------------------------------------------------------------------
# Scenario (§ 1.3)
# ---------------------------------------------------------------------------

def test_scenario_fields():
    expected = {"graph", "m", "closed", "hospitals", "seed", "level"}
    actual = {f.name for f in fields(Scenario)}
    assert actual == expected


def test_scenario_has_json_methods():
    assert hasattr(Scenario, "to_json")
    assert hasattr(Scenario, "from_json")


# ---------------------------------------------------------------------------
# Query (§ 1.3)
# ---------------------------------------------------------------------------

def test_query_fields():
    expected = {"base", "patient", "id"}
    actual = {f.name for f in fields(Query)}
    assert actual == expected


def test_query_has_json_methods():
    assert hasattr(Query, "to_json")
    assert hasattr(Query, "from_json")


def test_query_json_roundtrip():
    q = Query(base=5, patient=12, id=3)
    q2 = Query.from_json(q.to_json())
    assert q2.base == q.base
    assert q2.patient == q.patient
    assert q2.id == q.id


# ---------------------------------------------------------------------------
# Solution (§ 1.4)
# ---------------------------------------------------------------------------

def test_solution_fields():
    expected = {
        "found", "path_states", "path_edges", "cost", "steps",
        "expanded", "generated", "discarded", "time_ms",
        "b_star", "events", "stage_split",
    }
    actual = {f.name for f in fields(Solution)}
    assert actual == expected


# ---------------------------------------------------------------------------
# Preprocess (§ 1.8)
# ---------------------------------------------------------------------------

def test_preprocess_fields():
    expected = {"landmarks", "d_from", "d_to", "D0", "time_ms", "strategy"}
    actual = {f.name for f in fields(Preprocess)}
    assert actual == expected


# ---------------------------------------------------------------------------
# Firmas de funciones públicas (§§ 1.4, 1.7, 1.8, 1.11, 1.12)
# ---------------------------------------------------------------------------

def test_search_callable():
    assert callable(search.search)


def test_generator_callables():
    assert callable(generator.generate_scenario)
    assert callable(generator.generate_queries)


def test_heuristics_callables():
    assert callable(heuristics.h_euclid)
    assert callable(heuristics.h_euclid_full)
    assert callable(heuristics.h_alt)
    assert callable(heuristics.h_lr)


def test_landmarks_callables():
    assert callable(landmarks.dijkstra)
    assert callable(landmarks.select_landmarks)
    assert callable(landmarks.preprocess)


def test_metrics_callables():
    assert callable(metrics.compute_b_star)
    assert callable(metrics.amortization)
    assert callable(metrics.bfs_cost_gap)
    assert callable(metrics.mean_and_std)


def test_gui_callables():
    assert callable(app.run_app)
    assert callable(app.build_map_surface)
    assert callable(app.animate_events)
    assert callable(app.draw_solution_path)
    assert callable(app.render_metrics_panel)
    assert callable(app.pick_closest_edge)


def test_experiments_callables():
    assert callable(run_experiments.run_comparison)
    assert callable(run_experiments.run_landmark_variants)
    assert callable(run_experiments.run_scaling)
    assert callable(run_experiments.run_amortization)
    assert callable(run_experiments.write_summary)
    assert callable(run_experiments.main)
