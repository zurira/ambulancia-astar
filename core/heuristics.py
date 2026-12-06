"""core/heuristics.py – Heurísticas h_euclid y h_LR.

Fuente de verdad: contrato.md § 1.7.

Notación
--------
- euc(a, b)  : distancia euclidiana en metros entre los nodos a y b.
- VMAX       : 16.6667 m/s  (60 km/h, § 1.2).
- hE(n, p)   : heurística euclidiana admisible.
- hALT(n, t) : estimación ALT (landmark) de d0(n, t); nunca negativa.
- hLR(n, p)  : heurística landmark combinada con la etapa p.
- D0(n)      : distancia base mínima de n a cualquier hospital (sin tráfico
               ni cierres), almacenada en Preprocess.D0.
"""

from __future__ import annotations

import math

from core.model import VMAX, Graph, Query, Preprocess


# ---------------------------------------------------------------------------
# Utilidad interna
# ---------------------------------------------------------------------------

def _euc(graph: Graph, a: int, b: int) -> float:
    """Distancia euclidiana en metros entre los nodos a y b."""
    dx = graph.xs[a] - graph.xs[b]
    dy = graph.ys[a] - graph.ys[b]
    return math.hypot(dx, dy)


# ---------------------------------------------------------------------------
# h_euclid  (§ 1.7)
# ---------------------------------------------------------------------------

def h_euclid(graph: Graph, query: Query, n: int, p: int) -> float:
    """Heurística euclidiana – requiere hospitales desde el escenario.

    Delegado a h_euclid_full; los hospitales se inyectan externamente.
    Esta firma se mantiene por coherencia de contrato.
    """
    raise NotImplementedError(
        "Usar h_euclid_full(graph, hospitals, query, n, p) directamente."
    )


def h_euclid_full(
    graph: Graph,
    hospitals: list[int],
    query: Query,
    n: int,
    p: int,
) -> float:
    """Heurística euclidiana admisible (§ 1.7).

    hE(n, 0) = ( euc(n, u) + min_H euc(u, H) ) / VMAX
    hE(n, 1) = min_H euc(n, H) / VMAX
    """
    u = query.patient
    if p == 1:
        min_h = min(_euc(graph, n, h) for h in hospitals)
        return min_h / VMAX
    else:
        min_h = min(_euc(graph, u, h) for h in hospitals)
        return (_euc(graph, n, u) + min_h) / VMAX


# ---------------------------------------------------------------------------
# h_alt  (§ 1.7)
# ---------------------------------------------------------------------------

def h_alt(
    graph: Graph,
    pre: Preprocess,
    n: int,
    t: int,
) -> float:
    """Estimación ALT de d0(n → t) usando los landmarks preprocesados (§ 1.7).

    hALT(n, t) = max sobre l en L de max(
        d_from[l][t] - d_from[l][n],
        d_to[l][n]   - d_to[l][t],
    )
    Siempre >= 0.
    """
    best = 0.0
    for i in range(len(pre.landmarks)):
        df = pre.d_from[i]
        dt = pre.d_to[i]
        val = max(df[t] - df[n], dt[n] - dt[t])
        if val > best:
            best = val
    return best


# ---------------------------------------------------------------------------
# h_lr  (§ 1.7)
# ---------------------------------------------------------------------------

def h_lr(
    graph: Graph,
    hospitals: list[int],
    query: Query,
    pre: Preprocess,
    n: int,
    p: int,
) -> float:
    """Heurística LR combinada (landmark + relajación euclidiana) (§ 1.7).

    hLR(n, 0) = max( hALT(n, u), euc(n, u)/VMAX ) + D0(u)
    hLR(n, 1) = D0(n)
    """
    u = query.patient
    if p == 1:
        return pre.D0[n]
    else:
        alt = h_alt(graph, pre, n, u)
        euc_nu = _euc(graph, n, u) / VMAX
        return max(alt, euc_nu) + pre.D0[u]
