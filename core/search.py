"""core/search.py – Algoritmos de búsqueda: BFS, UCS, A* euclidiano, A*-LR.

Fuente de verdad: contrato.md §§ 1.4, 1.5, 1.6, 1.9, 1.10.
"""

from __future__ import annotations

from core.model import Scenario, Query, Solution, Preprocess


def search(
    algo: str,
    scenario: Scenario,
    query: Query,
    pre: "Preprocess | None" = None,
    record_events: bool = False,
) -> Solution:
    """Firma común de todos los algoritmos de búsqueda (§ 1.4).

    Parámetros
    ----------
    algo : str
        Uno de "bfs", "ucs", "astar_euclid", "astar_lr".
    scenario : Scenario
        Escenario con grafo, multiplicadores de tráfico y aristas cerradas.
    query : Query
        Consulta con nodo base, nodo paciente e índice.
    pre : Preprocess | None
        Obligatorio solo para "astar_lr".
    record_events : bool
        Si True, popula Solution.events con la lista cronológica de eventos
        (§ 1.9). Si False, no se genera ningún evento y no se pagan
        comprobaciones extra (§ 1.10).

    Devuelve
    --------
    Solution
        - found=False → path_* vacías, cost=inf, steps=0, b_star=None;
          expanded, generated, discarded y time_ms sí se reportan.
        - time_ms medido SOLO alrededor de la búsqueda con record_events=False
          (§ 1.10).

    Problema de dos etapas (§ 1.5)
    --------------------------------
    - s0 = encode_state(v0, 1 if v0 == u else 0).
    - Transición: p' = 1 si n' == u, si no p' = p.
    - Meta: estado (H, 1) para H en hospitales. Llegar a un hospital con p=0
      NO es meta.
    - Prueba de meta al extraer de la frontera (no al generar).

    Esqueleto común (§ 1.6)
    -------------------------
    - BFS: cola FIFO (collections.deque), visitados marcados al generar.
    - UCS / A* euclidiano / A*-LR: heapq con entradas (f, h, contador, s).
      Desempate: menor h primero, luego orden de inserción (contador creciente).
    - Sin reapertura de cerrados (heurística consistente).
    - Aristas con id in scenario.closed no se expanden.
    """
    raise NotImplementedError
