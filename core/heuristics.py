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

from core.model import Graph, Query, Preprocess


def h_euclid(graph: Graph, query: Query, n: int, p: int) -> float:
    """Heurística euclidiana admisible (§ 1.7).

    Parámetros
    ----------
    graph : Graph
        Grafo con coordenadas en metros.
    query : Query
        Consulta con nodo paciente (u) y hospitales accesibles por Scenario.
    n : int
        Nodo actual.
    p : int
        Etapa actual (0 = sin paciente, 1 = con paciente).

    Fórmula
    -------
    hE(n, 0) = ( euc(n, u) + min_H euc(u, H) ) / VMAX
    hE(n, 1) = min_H euc(n, H) / VMAX

    Notas
    -----
    - Recibe la lista de hospitales del escenario externamente (el llamador
      debe pasar los datos necesarios; esta firma acepta hospitales vía
      parámetro adicional en la implementación real si se prefiere).
    - hospitals : list[int]  se pasará como parámetro extra al implementar;
      aquí se deja como referencia del contrato.
    """
    raise NotImplementedError


def h_euclid_full(
    graph: Graph,
    hospitals: list[int],
    query: Query,
    n: int,
    p: int,
) -> float:
    """Versión completa de h_euclid con lista de hospitales explícita (§ 1.7).

    hE(n, 0) = ( euc(n, u) + min_H euc(u, H) ) / VMAX
    hE(n, 1) = min_H euc(n, H) / VMAX
    """
    raise NotImplementedError


def h_alt(
    graph: Graph,
    pre: Preprocess,
    n: int,
    t: int,
) -> float:
    """Estimación ALT de d0(n → t) usando los landmarks preprocesados (§ 1.7).

    Fórmula
    -------
    hALT(n, t) = max sobre l en L de max(
        d_from[l][t] - d_from[l][n],   # triángulo desde l
        d_to[l][n]   - d_to[l][t],     # triángulo hacia l
    )
    Siempre >= 0: se toma max(0, resultado).

    Parámetros
    ----------
    graph : Graph
        Grafo base (no usado directamente; incluido para coherencia de firma).
    pre : Preprocess
        Preproceso con d_from, d_to y landmarks.
    n : int
        Nodo origen.
    t : int
        Nodo destino estimado.
    """
    raise NotImplementedError


def h_lr(
    graph: Graph,
    hospitals: list[int],
    query: Query,
    pre: Preprocess,
    n: int,
    p: int,
) -> float:
    """Heurística LR combinada (landmark + relajación euclidiana) (§ 1.7).

    Fórmula
    -------
    hLR(n, 0) = max( hALT(n, u), euc(n, u)/VMAX ) + D0(u)
    hLR(n, 1) = D0(n)

    Donde D0(n) = pre.D0[n] = min_H d0(n → H) sin tráfico ni cierres.

    Parámetros
    ----------
    graph : Graph
        Grafo base con coordenadas.
    hospitals : list[int]
        Nodos hospital del escenario.
    query : Query
        Consulta con nodo paciente (u).
    pre : Preprocess
        Preproceso con d_from, d_to, D0 y landmarks.
    n : int
        Nodo actual.
    p : int
        Etapa actual (0 o 1).
    """
    raise NotImplementedError
