"""core/generator.py – Generador de ciudades sintéticas con semilla.

Fuente de verdad: contrato.md § 1.12.
"""

from __future__ import annotations

from core.model import Scenario, Query


# ---------------------------------------------------------------------------
# Semillas fijas (§ 1.12)
# ---------------------------------------------------------------------------

def _scenario_seed(level_index: int) -> int:
    """Devuelve la semilla del escenario para el índice de nivel dado.

    seed_escenario = 1000 + índice_nivel  (§ 1.12)
    """
    return 1000 + level_index


def _query_seed(level_index: int) -> int:
    """Devuelve la semilla de consultas para el índice de nivel dado.

    seed_consultas = 2000 + índice_nivel  (§ 1.12)
    """
    return 2000 + level_index


SEED_LANDMARKS: int = 3000  # semilla fija para landmarks (§ 1.12)


# ---------------------------------------------------------------------------
# API pública (§ 1.12)
# ---------------------------------------------------------------------------

def generate_scenario(level: str, seed: int) -> Scenario:
    """Genera un escenario sintético según el nivel y la semilla.

    Parámetros
    ----------
    level : "facil" | "medio" | "dificil"
        Define el tamaño del mapa, número de hospitales, tráfico y cierres:
        - facil:    20×20 (400 nodos),  2 hospitales, m=1,          0 % cierres
        - medio:    50×50 (2 500 nodos), 3 hospitales, m~U[1,1.5],  2 % cierres
        - dificil: 100×100 (10 000 nodos), 4 hospitales, m~U[1.5,3], 5 % cierres
    seed : int
        Semilla para reproducibilidad. Convención: 1000 + índice_nivel.

    Proceso (§ 1.12):
    1. Cuadrícula con aristas bidireccionales.
       Una de cada 5 filas/columnas es avenida (60 km/h); resto calles (30 km/h).
    2. Eliminar ~8 % de aristas y convertir ~20 % a sentido único, verificando
       fuerte conexidad tras cada cambio (R6); revertir si se rompe.
    3. Colocar hospitales de forma dispersa.
    4. Asignar m[a] según el nivel; cerrar porcentaje de aristas al azar.
    5. length = distancia_euclidiana * (1 + U(0, 0.2)) → siempre length >= euc (R5).

    Notas
    -----
    - t0(a) = length(a) / speed(a)   (§ 1.2)
    - Garantiza fuerte conexidad del grafo base (R6).
    """
    raise NotImplementedError


def generate_queries(scenario: Scenario, n: int = 30, seed: int = 0) -> list[Query]:
    """Genera n consultas para el escenario dado.

    Parámetros
    ----------
    scenario : Scenario
        Escenario sobre el que se generan las consultas.
    n : int
        Número de consultas (por defecto 30).
    seed : int
        Semilla. Convención: 2000 + índice_nivel.

    Reglas (§ 1.12):
    - base y patient aleatorios, distintos entre sí y de los hospitales.
    - Al menos 2 consultas por nivel donde los cierres aíslen al paciente
      (found=False). Si el azar no las produce en niveles medio y difícil,
      se construyen cerrando todas las aristas entrantes del paciente.
    """
    raise NotImplementedError
