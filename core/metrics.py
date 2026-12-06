"""core/metrics.py – Métricas derivadas: b*, amortización, brecha de costo.

Fuente de verdad: contrato.md § 1.11.
"""

from __future__ import annotations

import math
import statistics

from core.model import Solution


def compute_b_star(expanded: int, steps: int) -> float:
    """Factor de ramificación efectivo b* (§ 1.11).

    Resuelve numéricamente N + 1 = 1 + b + b^2 + ... + b^d
    con bisección en [1, N+1], donde N = expanded y d = steps.

    Casos especiales
    ----------------
    - Si d == 0: devuelve 1.0.
    - Tolerancia de bisección: 1e-9.
    """
    if steps == 0:
        return 1.0

    target = expanded + 1  # N + 1

    def poly(b: float) -> float:
        # 1 + b + b^2 + ... + b^d, overflow-safe via log check
        if abs(b - 1.0) < 1e-12:
            return float(steps + 1)
        log_b = math.log(b)
        if (steps + 1) * log_b > 700:   # near float max ~1e308
            return math.inf
        return (b ** (steps + 1) - 1.0) / (b - 1.0)

    # b = 1 → poly = d+1; if target <= d+1 then b* <= 1, clamp to 1
    if target <= steps + 1:
        return 1.0

    lo, hi = 1.0, float(target)
    for _ in range(200):
        mid = (lo + hi) * 0.5
        if poly(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break

    return (lo + hi) * 0.5


def amortization(
    t_pre_ms: float,
    t_rival_ms: float,
    t_lr_ms: float,
) -> float | str:
    """Calcula Q = T_pre / (t_rival - t_LR) (§ 1.11).

    Devuelve "no se amortiza" si t_LR >= t_rival.
    """
    if t_lr_ms >= t_rival_ms:
        return "no se amortiza"
    return t_pre_ms / (t_rival_ms - t_lr_ms)


def bfs_cost_gap(cost_bfs: float, cost_ucs: float) -> float:
    """Brecha de costo de BFS respecto a UCS (§ 1.11).

    (cost_bfs - cost_ucs) / cost_ucs * 100  (porcentaje).
    """
    return (cost_bfs - cost_ucs) / cost_ucs * 100.0


def mean_and_std(values: list[float]) -> tuple[float, float]:
    """Media y desviación estándar muestral (§ 1.11).

    Usa statistics.mean y statistics.stdev (desviación muestral).
    """
    return statistics.mean(values), statistics.stdev(values)
