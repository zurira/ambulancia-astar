"""core/metrics.py – Métricas derivadas: b*, amortización, brecha de costo.

Fuente de verdad: contrato.md § 1.11.
"""

from __future__ import annotations

from core.model import Solution


def compute_b_star(expanded: int, steps: int) -> float:
    """Factor de ramificación efectivo b* (§ 1.11).

    Resuelve numéricamente N + 1 = 1 + b + b^2 + ... + b^d
    con bisección en [1, N+1], donde N = expanded y d = steps.

    Casos especiales
    ----------------
    - Si d == 0: devuelve 1.0.
    - Tolerancia de bisección: 1e-9.

    Parámetros
    ----------
    expanded : int
        Número de estados expandidos (Solution.expanded).
    steps : int
        Profundidad de la solución (Solution.steps).

    Devuelve
    --------
    float
        b* >= 1.0.
    """
    raise NotImplementedError


def amortization(
    t_pre_ms: float,
    t_rival_ms: float,
    t_lr_ms: float,
) -> float | str:
    """Calcula Q = T_pre / (t_rival - t_LR) (§ 1.11).

    Parámetros
    ----------
    t_pre_ms : float
        Tiempo total del preproceso en ms (Preprocess.time_ms).
    t_rival_ms : float
        Tiempo medio por consulta del algoritmo rival (ms).
    t_lr_ms : float
        Tiempo medio por consulta de A*-LR (ms).

    Devuelve
    --------
    float
        Número de consultas Q necesarias para amortizar el preproceso.
    str
        "no se amortiza" si t_LR >= t_rival.
    """
    raise NotImplementedError


def bfs_cost_gap(cost_bfs: float, cost_ucs: float) -> float:
    """Brecha de costo de BFS respecto a UCS (§ 1.11).

    Fórmula: (cost_bfs - cost_ucs) / cost_ucs * 100  (porcentaje).

    Parámetros
    ----------
    cost_bfs : float
        Costo real del camino encontrado por BFS.
    cost_ucs : float
        Costo óptimo encontrado por UCS.

    Devuelve
    --------
    float
        Brecha en porcentaje.
    """
    raise NotImplementedError


def mean_and_std(values: list[float]) -> tuple[float, float]:
    """Media y desviación estándar muestral de una lista de valores (§ 1.11).

    Usa statistics.mean y statistics.stdev (desviación muestral, § 1.11).

    Parámetros
    ----------
    values : list[float]
        Lista de al menos 2 valores.

    Devuelve
    --------
    tuple[float, float]
        (media, desviación estándar muestral).
    """
    raise NotImplementedError
