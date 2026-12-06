"""experiments/run_experiments.py – Suite de experimentos del proyecto.

Fuente de verdad: contrato.md §§ 1.10, 1.11, 1.13, 1.14, Agente 4.

Uso
---
    python -m experiments.run_experiments [--nivel NIVEL] [--experimento EXP]
                                          [--procesos N]

    --nivel        facil | medio | dificil | todos   (default: todos)
    --experimento  comparacion | variantes | escalamiento | amortizacion |
                   resumen | humo | todos            (default: todos)
    --procesos     número de procesos worker         (default: cpu_count)

Convenciones de medición (§ 1.10)
-----------------------------------
- Reloj: time.perf_counter_ns().
- Por consulta: 1 corrida de calentamiento + 5 medidas; se reporta el promedio.
- time_ms siempre con record_events=False.
- expanded, generated y cost son deterministas (no se promedian).
- Preproceso medido aparte (Preprocess.time_ms).

Salidas (§ 1.13)
-----------------
- experiments/results/raw.csv        → una fila por (nivel, consulta, algoritmo)
- experiments/results/preprocess.csv → una fila por (nivel, variante)
- experiments/results/resumen.md     → números redondeados para el documento
- experiments/results/escalamiento.png → Figura 2
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing
import os
import pathlib
import statistics
import sys
import time
from typing import Any

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RESULTS_DIR = pathlib.Path(__file__).parent / "results"
RAW_CSV = RESULTS_DIR / "raw.csv"
PREPROCESS_CSV = RESULTS_DIR / "preprocess.csv"
SCALING_PNG = RESULTS_DIR / "escalamiento.png"
RESUMEN_MD = RESULTS_DIR / "resumen.md"

# Columnas CSV (§ 1.13)
RAW_FIELDS = [
    "level", "query_id", "algo", "variant",
    "found", "cost", "steps", "expanded", "generated",
    "time_ms_mean", "time_ms_runs", "b_star",
]
PRE_FIELDS = ["level", "variant", "time_ms", "landmarks"]

# Semillas (§ 1.12)
SEED_LANDMARKS = 3000
_LEVEL_INDEX = {"facil": 0, "medio": 1, "dificil": 2}

# Variante default A*-LR (§ 1.14)
DEFAULT_VARIANT = "sectores_4"

# Mediciones por consulta (§ 1.10)
N_WARMUP = 1
N_RUNS = 5

# ---------------------------------------------------------------------------
# Helpers de CSV incremental
# ---------------------------------------------------------------------------


def _ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _init_csv(path: pathlib.Path, fields: list[str]) -> None:
    """Escribe la cabecera solo si el archivo no existe o está vacío."""
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()


def _append_row(path: pathlib.Path, fields: list[str], row: dict) -> None:
    """Añade una fila al CSV sin truncar el archivo."""
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)


# ---------------------------------------------------------------------------
# Barra de progreso simple
# ---------------------------------------------------------------------------


def _progress(current: int, total: int, prefix: str = "") -> None:
    pct = 100 * current // total
    bar = "#" * (pct // 5) + "-" * (20 - pct // 5)
    sys.stderr.write(f"\r{prefix} [{bar}] {current}/{total} ({pct}%)")
    sys.stderr.flush()
    if current >= total:
        sys.stderr.write("\n")
        sys.stderr.flush()


# ---------------------------------------------------------------------------
# Worker: medir una (query, algo, variant) — se ejecuta en subprocess
# ---------------------------------------------------------------------------


def _worker_task(args: tuple) -> dict:
    """Ejecuta 1 warmup + N_RUNS medidas para una consulta y un algoritmo.

    Se importa dentro del proceso worker para evitar problemas en Windows
    con 'spawn'. Devuelve un dict con todas las columnas de raw.csv.
    """
    (level, query_id, algo, variant, k, strategy, scenario_seed,
     query_base, query_patient) = args

    # Importaciones locales al worker (spawn-safe)
    from core.generator import generate_scenario, _LEVEL_INDEX, _query_seed
    from core.landmarks import preprocess as lm_preprocess
    from core.model import Query
    from core.search import search as core_search
    from core.metrics import compute_b_star

    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, scenario_seed)
    query = Query(base=query_base, patient=query_patient, id=query_id)

    # Preproceso (si necesario) — no se mide aquí, se hace en run_comparison
    pre = None
    if algo == "astar_lr":
        pre = lm_preprocess(scenario.graph, scenario.hospitals,
                            k=k, strategy=strategy, seed=SEED_LANDMARKS)

    # Warmup
    _ = core_search(algo, scenario, query, pre=pre, record_events=False)

    # 5 medidas
    times: list[float] = []
    sol = None
    for _ in range(N_RUNS):
        t0 = time.perf_counter_ns()
        sol = core_search(algo, scenario, query, pre=pre, record_events=False)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1_000_000.0)

    assert sol is not None
    time_mean = statistics.mean(times)
    time_runs_str = ";".join(f"{t:.6f}" for t in times)

    b_star_val = sol.b_star if sol.found else None

    return {
        "level": level,
        "query_id": query_id,
        "algo": algo,
        "variant": variant,
        "found": sol.found,
        "cost": sol.cost if sol.found else "inf",
        "steps": sol.steps,
        "expanded": sol.expanded,
        "generated": sol.generated,
        "time_ms_mean": f"{time_mean:.6f}",
        "time_ms_runs": time_runs_str,
        "b_star": f"{b_star_val:.6f}" if b_star_val is not None else "",
    }


# ---------------------------------------------------------------------------
# Generador ad-hoc para escalamiento (tamaños arbitrarios)
# ---------------------------------------------------------------------------


def _generate_scaling_scenario(rows: int, cols: int, seed: int):
    """Genera un escenario sintético con el tamaño (rows×cols) indicado.

    Reutiliza generate_scenario adaptando _LEVEL_PARAMS en tiempo de ejecución.
    Se define aquí para evitar modificar core/generator.py.
    """
    import random
    from core.generator import generate_scenario as _gen
    from core.model import (
        GRID_SEP, SPEED_AVENUE, SPEED_STREET,
        Edge, Graph, Scenario,
    )
    import math
    from collections import deque

    # Reutilizar el generador existente para los tamaños canónicos
    _CANONICAL = {(20, 20): "facil", (50, 50): "medio", (100, 100): "dificil"}
    if (rows, cols) in _CANONICAL:
        level = _CANONICAL[(rows, cols)]
        idx = {"facil": 0, "medio": 1, "dificil": 2}[level]
        from core.generator import _scenario_seed
        return _gen(level, _scenario_seed(idx))

    # Para tamaños no canónicos (200×200) construir directamente
    # con parámetros similares al nivel difícil
    N = rows * cols
    rng = random.Random(seed)

    xs = [float(col * GRID_SEP) for row in range(rows) for col in range(cols)]
    ys = [float((rows - 1 - row) * GRID_SEP)
          for row in range(rows) for col in range(cols)]

    def node(r, c): return r * cols + c
    def is_av(r, c, r2, c2): return (r % 5 == 0 or r2 % 5 == 0 or
                                      c % 5 == 0 or c2 % 5 == 0)

    edge_data: dict[tuple[int, int], tuple[float, float, bool]] = {}
    fwd: list[list[int]] = [[] for _ in range(N)]
    bwd: list[list[int]] = [[] for _ in range(N)]

    def add(u, v, length, speed, avenue):
        edge_data[(u, v)] = (length, speed, avenue)
        fwd[u].append(v)
        bwd[v].append(u)

    for r in range(rows):
        for c in range(cols):
            v = node(r, c)
            if c + 1 < cols:
                w = node(r, c + 1)
                length = GRID_SEP * (1.0 + rng.uniform(0.0, 0.2))
                sp = SPEED_AVENUE if is_av(r, c, r, c + 1) else SPEED_STREET
                av = is_av(r, c, r, c + 1)
                add(v, w, length, sp, av); add(w, v, length, sp, av)
            if r + 1 < rows:
                w = node(r + 1, c)
                length = GRID_SEP * (1.0 + rng.uniform(0.0, 0.2))
                sp = SPEED_AVENUE if is_av(r, c, r + 1, c) else SPEED_STREET
                av = is_av(r, c, r + 1, c)
                add(v, w, length, sp, av); add(w, v, length, sp, av)

    def bfs_reach(start, adj_n):
        vis = bytearray(N); vis[start] = 1
        q = deque([start]); cnt = 1
        while q:
            v = q.popleft()
            for w in adj_n[v]:
                if not vis[w]: vis[w] = 1; cnt += 1; q.append(w)
        return cnt

    def is_sc():
        return bfs_reach(0, fwd) == N and bfs_reach(0, bwd) == N

    def rem(u, v):
        d = edge_data.pop((u, v))
        fwd[u].remove(v); bwd[v].remove(u)
        return d

    # Remove ~8%
    pairs = sorted({(min(a, b), max(a, b)) for a, b in edge_data})
    rng.shuffle(pairs)
    removed = 0
    target = int(0.08 * len(pairs))
    for u, v in pairs:
        if removed >= target: break
        has_uv = (u, v) in edge_data; has_vu = (v, u) in edge_data
        if not has_uv and not has_vu: continue
        saved = []
        if has_uv: saved.append(((u, v), rem(u, v)))
        if has_vu: saved.append(((v, u), rem(v, u)))
        if is_sc():
            removed += 1
        else:
            for (a, b), val in saved: add(a, b, *val)

    # Convert ~20% to one-way
    pairs2 = sorted({(min(a, b), max(a, b))
                     for a, b in edge_data
                     if (a, b) in edge_data and (b, a) in edge_data})
    rng.shuffle(pairs2)
    converted = 0
    target2 = int(0.20 * len(pairs2))
    for u, v in pairs2:
        if converted >= target2: break
        if (u, v) not in edge_data or (v, u) not in edge_data: continue
        a, b = (u, v) if rng.random() < 0.5 else (v, u)
        saved_val = rem(a, b)
        if is_sc():
            converted += 1
        else:
            add(a, b, *saved_val)

    edge_list = []
    adj_l: list[list[int]] = [[] for _ in range(N)]
    radj_l: list[list[int]] = [[] for _ in range(N)]
    for eid, ((src, dst), (length, speed, avenue)) in enumerate(sorted(edge_data.items())):
        t0 = length / speed
        e = Edge(id=eid, src=src, dst=dst, length=length,
                 speed=speed, t0=t0, avenue=avenue)
        edge_list.append(e)
        adj_l[src].append(eid)
        radj_l[dst].append(eid)

    graph = Graph(n=N, xs=xs, ys=ys, edges=edge_list, adj=adj_l, radj=radj_l)

    # Hospitals — 4 dispersos
    hosp_rng = random.Random(seed + 7)
    n_hosp = 4
    hospitals = []
    strip = rows // n_hosp
    for i in range(n_hosp):
        r_lo = i * strip; r_hi = (i + 1) * strip if i < n_hosp - 1 else rows
        r = hosp_rng.randint(r_lo, r_hi - 1)
        c = hosp_rng.randint(0, cols - 1)
        hospitals.append(r * cols + c)

    num_edges = len(edge_list)
    m_rng = random.Random(seed + 13)
    m_vals = [m_rng.uniform(1.5, 3.0) for _ in range(num_edges)]
    close_rng = random.Random(seed + 17)
    all_ids = list(range(num_edges)); close_rng.shuffle(all_ids)
    closed = set(all_ids[:int(0.05 * num_edges)])

    return Scenario(graph=graph, m=m_vals, closed=closed,
                    seed=seed, level=f"{rows}x{cols}", hospitals=hospitals)


def _generate_scaling_queries(scenario, n_queries: int, seed: int):
    """Genera n_queries consultas para un escenario de escalamiento."""
    import random
    from core.model import Query
    hosp_set = set(scenario.hospitals)
    all_nodes = [i for i in range(scenario.graph.n) if i not in hosp_set]
    rng = random.Random(seed)
    queries = []
    generated = 0
    attempts = 0
    while generated < n_queries and attempts < n_queries * 200:
        attempts += 1
        base = rng.choice(all_nodes)
        patient = rng.choice(all_nodes)
        if patient == base:
            continue
        queries.append(Query(base=base, patient=patient, id=generated))
        generated += 1
    return queries


# ---------------------------------------------------------------------------
# Función auxiliar: preprocesar todas las variantes de un nivel
# ---------------------------------------------------------------------------


def _preprocess_variants(scenario, variants: list[tuple[str, int, str]]) -> dict[str, Any]:
    """Ejecuta el preproceso para cada (variant_name, k, strategy).

    Devuelve un dict variant_name → Preprocess.
    """
    from core.landmarks import preprocess as lm_preprocess
    result = {}
    for name, k, strategy in variants:
        pre = lm_preprocess(scenario.graph, scenario.hospitals,
                            k=k, strategy=strategy, seed=SEED_LANDMARKS)
        result[name] = pre
    return result


# ---------------------------------------------------------------------------
# Experimento A: Tabla II – comparación
# ---------------------------------------------------------------------------


def run_comparison(
    levels: list[str] | None = None,
    n_procesos: int | None = None,
) -> None:
    """Tabla II: BFS, UCS, A* euclidiano y A*-LR (§ Agente 4, § 1.10)."""
    from core.generator import (
        generate_scenario, generate_queries,
        _scenario_seed, _query_seed,
    )

    if levels is None:
        levels = ["facil", "medio", "dificil"]

    _ensure_results_dir()
    _init_csv(RAW_CSV, RAW_FIELDS)
    _init_csv(PREPROCESS_CSV, PRE_FIELDS)

    pool_size = n_procesos or multiprocessing.cpu_count()

    for level in levels:
        idx = _LEVEL_INDEX[level]
        scenario = generate_scenario(level, _scenario_seed(idx))
        queries = generate_queries(scenario, n=30, seed=_query_seed(idx))

        # Preproceso A*-LR (sectores, k=4) — medido aparte
        from core.landmarks import preprocess as lm_preprocess
        pre = lm_preprocess(scenario.graph, scenario.hospitals,
                            k=4, strategy="sectores", seed=SEED_LANDMARKS)
        _append_row(PREPROCESS_CSV, PRE_FIELDS, {
            "level": level,
            "variant": DEFAULT_VARIANT,
            "time_ms": f"{pre.time_ms:.4f}",
            "landmarks": len(pre.landmarks),
        })

        algos = [
            ("bfs",          "",              0,  ""),
            ("ucs",          "",              0,  ""),
            ("astar_euclid", "",              0,  ""),
            ("astar_lr",     DEFAULT_VARIANT, 4,  "sectores"),
        ]

        total_tasks = len(queries) * len(algos)
        done = 0
        prefix = f"[comparacion/{level}]"
        _progress(0, total_tasks, prefix)

        for algo, variant, k, strategy in algos:
            tasks = [
                (level, q.id, algo, variant, k, strategy,
                 _scenario_seed(idx), q.base, q.patient)
                for q in queries
            ]
            with multiprocessing.Pool(pool_size) as pool:
                for row in pool.imap(_worker_task, tasks):
                    _append_row(RAW_CSV, RAW_FIELDS, row)
                    done += 1
                    _progress(done, total_tasks, prefix)

        _progress(total_tasks, total_tasks, prefix)

    print(f"[comparacion] CSV guardado en {RAW_CSV}")


# ---------------------------------------------------------------------------
# Experimento B: Tabla III – variantes de landmarks
# ---------------------------------------------------------------------------


def run_landmark_variants(
    level: str = "dificil",
    n_procesos: int | None = None,
) -> None:
    """Tabla III: variantes de landmarks en el nivel difícil (§ 1.14)."""
    from core.generator import (
        generate_scenario, generate_queries,
        _scenario_seed, _query_seed,
    )

    _ensure_results_dir()
    _init_csv(RAW_CSV, RAW_FIELDS)
    _init_csv(PREPROCESS_CSV, PRE_FIELDS)

    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries = generate_queries(scenario, n=30, seed=_query_seed(idx))

    # Variantes (§ 1.14)
    variants: list[tuple[str, int, str]] = [
        ("solo_D0",    0, "aleatoria"),   # k=0 → hALT=0; strategy ignored
        ("aleatoria_4", 4, "aleatoria"),
        ("lejano_4",    4, "lejano"),
        ("sectores_2",  2, "sectores"),
        ("sectores_4",  4, "sectores"),
        ("sectores_8",  8, "sectores"),
    ]

    pool_size = n_procesos or multiprocessing.cpu_count()
    total_tasks = len(queries) * len(variants)
    done = 0
    prefix = f"[variantes/{level}]"
    _progress(0, total_tasks, prefix)

    from core.landmarks import preprocess as lm_preprocess

    for vname, k, strategy in variants:
        # Preproceso
        pre = lm_preprocess(scenario.graph, scenario.hospitals,
                             k=k, strategy=strategy, seed=SEED_LANDMARKS)
        _append_row(PREPROCESS_CSV, PRE_FIELDS, {
            "level": level,
            "variant": vname,
            "time_ms": f"{pre.time_ms:.4f}",
            "landmarks": len(pre.landmarks),
        })

        tasks = [
            (level, q.id, "astar_lr", vname, k, strategy,
             _scenario_seed(idx), q.base, q.patient)
            for q in queries
        ]
        with multiprocessing.Pool(pool_size) as pool:
            for row in pool.imap(_worker_task, tasks):
                _append_row(RAW_CSV, RAW_FIELDS, row)
                done += 1
                _progress(done, total_tasks, prefix)

    _progress(total_tasks, total_tasks, prefix)
    print(f"[variantes] CSV guardado en {RAW_CSV}")


# ---------------------------------------------------------------------------
# Experimento C: Figura 2 – escalamiento
# ---------------------------------------------------------------------------


def run_scaling(
    sizes: list[tuple[int, int]] | None = None,
    n_procesos: int | None = None,
) -> None:
    """Figura 2: expanded vs tamaño de mapa, escala log, barras de error (§ 1.14)."""
    import random

    if sizes is None:
        sizes = [(20, 20), (50, 50), (100, 100), (200, 200)]

    _ensure_results_dir()

    pool_size = n_procesos or multiprocessing.cpu_count()

    # (rows, cols) → {algo: [expanded per query]}
    results: dict[tuple[int, int], dict[str, list[float]]] = {}

    algos = ["bfs", "ucs", "astar_euclid", "astar_lr"]

    for (rows, cols) in sizes:
        label = f"{rows}x{cols}"
        n_queries = 10 if rows * cols >= 40_000 else 30
        seed = 1000 + rows + cols  # determinista por tamaño
        scenario = _generate_scaling_scenario(rows, cols, seed)
        queries = _generate_scaling_queries(scenario, n_queries, seed=2000 + rows + cols)

        from core.landmarks import preprocess as lm_preprocess
        pre = lm_preprocess(scenario.graph, scenario.hospitals,
                             k=4, strategy="sectores", seed=SEED_LANDMARKS)

        results[(rows, cols)] = {a: [] for a in algos}
        total_tasks = n_queries * len(algos)
        done = 0
        prefix = f"[escalamiento/{label}]"
        _progress(0, total_tasks, prefix)

        for algo in algos:
            k = 4 if algo == "astar_lr" else 0
            strategy = "sectores" if algo == "astar_lr" else ""
            variant = "sectores_4" if algo == "astar_lr" else ""
            tasks = [
                (label, q.id, algo, variant, k, strategy,
                 seed, q.base, q.patient)
                for q in queries
            ]
            # For scaling we only need expanded — run serially to avoid
            # issues with custom scenario generator not being importable
            # from subprocess; use a local approach.
            from core.search import search as core_search
            for q in queries:
                sol = core_search(algo, scenario, q,
                                  pre=pre if algo == "astar_lr" else None,
                                  record_events=False)
                results[(rows, cols)][algo].append(float(sol.expanded))
                done += 1
                _progress(done, total_tasks, prefix)

        _progress(total_tasks, total_tasks, prefix)

    # Build figure
    _plot_scaling(sizes, results)
    print(f"[escalamiento] Figura guardada en {SCALING_PNG}")


def _plot_scaling(
    sizes: list[tuple[int, int]],
    results: dict[tuple[int, int], dict[str, list[float]]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    algos = ["bfs", "ucs", "astar_euclid", "astar_lr"]
    labels_algo = {
        "bfs": "BFS",
        "ucs": "UCS",
        "astar_euclid": "A* eucl.",
        "astar_lr": "A*-LR (sect. k=4)",
    }
    colors = {"bfs": "#e41a1c", "ucs": "#377eb8",
               "astar_euclid": "#4daf4a", "astar_lr": "#984ea3"}
    markers = {"bfs": "o", "ucs": "s", "astar_euclid": "^", "astar_lr": "D"}

    x_labels = [f"{r}×{c}" for r, c in sizes]
    x = np.arange(len(sizes))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_yscale("log")

    for algo in algos:
        means = []
        stds = []
        for sz in sizes:
            vals = results[sz][algo]
            if len(vals) > 1:
                means.append(statistics.mean(vals))
                stds.append(statistics.stdev(vals))
            elif vals:
                means.append(vals[0])
                stds.append(0.0)
            else:
                means.append(float("nan"))
                stds.append(0.0)

        ax.errorbar(
            x, means,
            yerr=stds,
            label=labels_algo[algo],
            color=colors[algo],
            marker=markers[algo],
            capsize=4,
            linewidth=1.5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Tamaño de la cuadrícula")
    ax.set_ylabel("Nodos expandidos (log)")
    ax.set_title("Figura 2 – Escalamiento: nodos expandidos vs tamaño de mapa")
    ax.legend()
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(SCALING_PNG, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experimento D: amortización
# ---------------------------------------------------------------------------


def run_amortization() -> None:
    """Calcula Q = T_pre / (t_rival - t_LR) para cada nivel (§ 1.11)."""
    from core.metrics import amortization

    if not RAW_CSV.exists():
        print("[amortizacion] raw.csv no existe. Corre comparacion primero.")
        return
    if not PREPROCESS_CSV.exists():
        print("[amortizacion] preprocess.csv no existe. Corre comparacion primero.")
        return

    rows = _read_csv(RAW_CSV)
    pre_rows = _read_csv(PREPROCESS_CSV)

    # Tiempo de preproceso por (level, variant) — tomar el primero de cada nivel
    pre_map: dict[tuple[str, str], float] = {}
    for r in pre_rows:
        key = (r["level"], r["variant"])
        if key not in pre_map:
            pre_map[key] = float(r["time_ms"])

    levels = ["facil", "medio", "dificil"]
    rival_algos = ["ucs", "astar_euclid"]  # comparar LR contra cada uno

    lines = ["## Amortización Q\n",
             "| Nivel | Rival | T_pre (ms) | t_rival (ms) | t_LR (ms) | Q |\n",
             "|-------|-------|-----------|-------------|-----------|---|\n"]

    for level in levels:
        level_rows = [r for r in rows if r["level"] == level and r["found"] == "True"]
        t_lr_vals = [float(r["time_ms_mean"]) for r in level_rows
                     if r["algo"] == "astar_lr" and r["variant"] == DEFAULT_VARIANT]
        t_pre = pre_map.get((level, DEFAULT_VARIANT), 0.0)

        if not t_lr_vals:
            continue
        t_lr = statistics.mean(t_lr_vals)

        for rival in rival_algos:
            t_rival_vals = [float(r["time_ms_mean"]) for r in level_rows
                            if r["algo"] == rival]
            if not t_rival_vals:
                continue
            t_rival = statistics.mean(t_rival_vals)
            q = amortization(t_pre, t_rival, t_lr)
            q_str = f"{q:.1f}" if isinstance(q, float) else str(q)
            lines.append(
                f"| {level} | {rival} | {t_pre:.2f} | {t_rival:.4f} |"
                f" {t_lr:.4f} | {q_str} |\n"
            )

    _ensure_results_dir()
    # Append to resumen.md if it exists, else create
    mode = "a" if RESUMEN_MD.exists() else "w"
    with open(RESUMEN_MD, mode, encoding="utf-8") as f:
        f.writelines(lines)
        f.write("\n")

    print("[amortizacion] Q guardado en resumen.md")


# ---------------------------------------------------------------------------
# Experimento E: brecha de costo de BFS
# ---------------------------------------------------------------------------


def _bfs_cost_gap_section() -> list[str]:
    """Genera la sección de brecha de costo de BFS para resumen.md."""
    from core.metrics import bfs_cost_gap

    if not RAW_CSV.exists():
        return []

    rows = _read_csv(RAW_CSV)
    levels = ["facil", "medio", "dificil"]

    lines = ["## Brecha de costo BFS\n",
             "| Nivel | Media brecha (%) | ± Desv. |\n",
             "|-------|-----------------|----------|\n"]

    for level in levels:
        bfs_rows = {r["query_id"]: r for r in rows
                    if r["level"] == level and r["algo"] == "bfs" and r["found"] == "True"}
        ucs_rows = {r["query_id"]: r for r in rows
                    if r["level"] == level and r["algo"] == "ucs" and r["found"] == "True"}

        gaps = []
        for qid in bfs_rows:
            if qid in ucs_rows:
                cb = float(bfs_rows[qid]["cost"])
                cu = float(ucs_rows[qid]["cost"])
                if cu > 0:
                    gaps.append(bfs_cost_gap(cb, cu))

        if gaps:
            m = statistics.mean(gaps)
            s = statistics.stdev(gaps) if len(gaps) > 1 else 0.0
            lines.append(f"| {level} | {m:.2f} | ±{s:.2f} |\n")

    return lines


# ---------------------------------------------------------------------------
# Generación de resumen.md
# ---------------------------------------------------------------------------


def write_summary(output_path: pathlib.Path | None = None) -> None:
    """Genera resumen.md con tablas II y III y todos los números (§ Agente 4)."""
    if not RAW_CSV.exists():
        print("[resumen] raw.csv no existe.")
        return

    out_path = output_path or RESUMEN_MD
    _ensure_results_dir()

    rows = _read_csv(RAW_CSV)
    pre_rows = _read_csv(PREPROCESS_CSV) if PREPROCESS_CSV.exists() else []

    lines: list[str] = []
    lines.append("# Resumen de Experimentos\n\n")
    lines.append(
        "_Generado automáticamente por run_experiments.py. "
        "No editar manualmente._\n\n"
    )

    # --- Tabla II ---
    lines.append("## Tabla II – Comparación de algoritmos\n\n")
    lines.append(
        "| Nivel | Algoritmo | Variante | "
        "Expandidos (media±desv) | Generados (media±desv) | "
        "Tiempo ms (media±desv) | b* (media±desv) | "
        "Consultas con solución |\n"
    )
    lines.append("|" + "---|" * 8 + "\n")

    algos_ii = [
        ("bfs", ""),
        ("ucs", ""),
        ("astar_euclid", ""),
        ("astar_lr", DEFAULT_VARIANT),
    ]
    levels_order = ["facil", "medio", "dificil"]

    for level in levels_order:
        for algo, variant in algos_ii:
            subset = [r for r in rows
                      if r["level"] == level
                      and r["algo"] == algo
                      and r["variant"] == variant]
            if not subset:
                continue
            found_rows = [r for r in subset if r["found"] == "True"]
            n_found = len(found_rows)

            def _stat(key):
                vals = [float(r[key]) for r in subset if r[key] not in ("", "inf")]
                if not vals:
                    return "—"
                m = statistics.mean(vals)
                s = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return f"{m:.2f}±{s:.2f}"

            exp_s = _stat("expanded")
            gen_s = _stat("generated")
            t_s = _stat("time_ms_mean")
            b_s = _stat("b_star")

            variant_disp = variant if variant else "—"
            algo_disp = {"bfs": "BFS", "ucs": "UCS",
                         "astar_euclid": "A* eucl.",
                         "astar_lr": "A*-LR"}.get(algo, algo)
            lines.append(
                f"| {level} | {algo_disp} | {variant_disp} | "
                f"{exp_s} | {gen_s} | {t_s} | {b_s} | {n_found}/{len(subset)} |\n"
            )

    lines.append("\n")

    # --- Tabla III ---
    lines.append("## Tabla III – Variantes de landmarks (nivel dificil)\n\n")
    lines.append(
        "| Variante | T_pre (ms) | Expandidos (media±desv) | "
        "Tiempo ms (media±desv) | b* (media±desv) |\n"
    )
    lines.append("|" + "---|" * 5 + "\n")

    variant_names = [
        "solo_D0", "aleatoria_4", "lejano_4",
        "sectores_2", "sectores_4", "sectores_8",
    ]
    pre_map = {r["variant"]: float(r["time_ms"])
               for r in pre_rows if r["level"] == "dificil"}

    for vname in variant_names:
        subset = [r for r in rows
                  if r["level"] == "dificil"
                  and r["algo"] == "astar_lr"
                  and r["variant"] == vname]
        if not subset:
            continue

        def _stat_v(key):
            vals = [float(r[key]) for r in subset if r[key] not in ("", "inf")]
            if not vals:
                return "—"
            m = statistics.mean(vals)
            s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return f"{m:.2f}±{s:.2f}"

        t_pre = pre_map.get(vname, float("nan"))
        t_pre_s = f"{t_pre:.2f}" if not math.isnan(t_pre) else "—"
        lines.append(
            f"| {vname} | {t_pre_s} | "
            f"{_stat_v('expanded')} | {_stat_v('time_ms_mean')} | "
            f"{_stat_v('b_star')} |\n"
        )

    lines.append("\n")

    # --- Brecha de costo BFS ---
    lines.extend(_bfs_cost_gap_section())
    lines.append("\n")

    with open(out_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(f"[resumen] Guardado en {out_path}")


# ---------------------------------------------------------------------------
# Lectura de CSV
# ---------------------------------------------------------------------------


def _read_csv(path: pathlib.Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Experimento de humo
# ---------------------------------------------------------------------------


def run_smoke(n_queries: int = 3, n_procesos: int | None = None) -> None:
    """Corrida rápida de humo: nivel fácil, n_queries consultas (default 3)."""
    from core.generator import (
        generate_scenario, generate_queries,
        _scenario_seed, _query_seed,
    )
    from core.landmarks import preprocess as lm_preprocess
    from core.search import search as core_search
    from core.metrics import compute_b_star

    level = "facil"
    idx = _LEVEL_INDEX[level]
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries = generate_queries(scenario, n=30, seed=_query_seed(idx))[:n_queries]

    pre = lm_preprocess(scenario.graph, scenario.hospitals,
                         k=4, strategy="sectores", seed=SEED_LANDMARKS)

    print(f"\n{'='*60}")
    print(f"SMOKE TEST — nivel={level}, consultas={n_queries}")
    print(f"Nodos: {scenario.graph.n}  Aristas: {len(scenario.graph.edges)}")
    print(f"Hospitales: {scenario.hospitals}")
    print(f"Preproceso A*-LR sectores_4: {pre.time_ms:.2f} ms")
    print(f"{'='*60}")
    header = f"{'Algo':<14} {'Q':<4} {'Found':<6} {'Cost':>10} {'Steps':>6} {'Exp':>7} {'Gen':>7} {'ms':>8} {'b*':>6}"
    print(header)
    print("-" * len(header))

    algos: list[tuple[str, str]] = [
        ("bfs", ""),
        ("ucs", ""),
        ("astar_euclid", ""),
        ("astar_lr", DEFAULT_VARIANT),
    ]

    all_rows: list[dict] = []
    for q in queries:
        for algo, variant in algos:
            # warmup
            core_search(algo, scenario, q,
                        pre=pre if algo == "astar_lr" else None,
                        record_events=False)
            # 5 medidas
            times: list[float] = []
            sol = None
            for _ in range(N_RUNS):
                t0 = time.perf_counter_ns()
                sol = core_search(algo, scenario, q,
                                  pre=pre if algo == "astar_lr" else None,
                                  record_events=False)
                t1 = time.perf_counter_ns()
                times.append((t1 - t0) / 1_000_000.0)

            assert sol is not None
            tmean = statistics.mean(times)
            b = f"{sol.b_star:.3f}" if sol.b_star is not None else "—"
            cost_s = f"{sol.cost:.2f}" if sol.found else "inf"
            algo_disp = {"bfs": "BFS", "ucs": "UCS",
                         "astar_euclid": "A*-euclid",
                         "astar_lr": "A*-LR"}.get(algo, algo)
            print(
                f"{algo_disp:<14} {q.id:<4} {str(sol.found):<6} "
                f"{cost_s:>10} {sol.steps:>6} {sol.expanded:>7} "
                f"{sol.generated:>7} {tmean:>8.4f} {b:>6}"
            )
            all_rows.append({
                "level": level, "query_id": q.id,
                "algo": algo, "variant": variant,
                "found": sol.found, "cost": cost_s,
                "steps": sol.steps, "expanded": sol.expanded,
                "generated": sol.generated,
                "time_ms_mean": f"{tmean:.6f}",
                "time_ms_runs": ";".join(f"{t:.6f}" for t in times),
                "b_star": f"{sol.b_star:.6f}" if sol.b_star is not None else "",
            })

    print(f"{'='*60}\n")

    # Guardar también en CSV para no perder datos
    _ensure_results_dir()
    _init_csv(RAW_CSV, RAW_FIELDS)
    for row in all_rows:
        _append_row(RAW_CSV, RAW_FIELDS, row)
    print(f"[humo] {len(all_rows)} filas guardadas en {RAW_CSV}")


# ---------------------------------------------------------------------------
# CLI principal
# ---------------------------------------------------------------------------


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Experimentos del proyecto ambulancia-astar",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--nivel",
        default="todos",
        choices=["facil", "medio", "dificil", "todos"],
        help="Nivel(es) a usar (default: todos)",
    )
    parser.add_argument(
        "--experimento",
        default="todos",
        choices=[
            "comparacion", "variantes", "escalamiento",
            "amortizacion", "resumen", "humo", "todos",
        ],
        help="Experimento a ejecutar (default: todos)",
    )
    parser.add_argument(
        "--procesos",
        type=int,
        default=None,
        help="Número de procesos worker (default: cpu_count)",
    )
    parser.add_argument(
        "--consultas",
        type=int,
        default=3,
        help="Número de consultas para el experimento de humo (default: 3)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = _parse_args(argv)

    levels = (
        ["facil", "medio", "dificil"]
        if args.nivel == "todos"
        else [args.nivel]
    )

    exp = args.experimento
    n_proc = args.procesos

    if exp in ("humo", "todos"):
        # Smoke always runs with facil + --consultas queries
        run_smoke(n_queries=args.consultas, n_procesos=n_proc)
        if exp == "humo":
            return

    if exp in ("comparacion", "todos"):
        run_comparison(levels=levels, n_procesos=n_proc)

    if exp in ("variantes", "todos"):
        v_level = "dificil" if "dificil" in levels else levels[-1]
        run_landmark_variants(level=v_level, n_procesos=n_proc)

    if exp in ("escalamiento", "todos"):
        run_scaling(n_procesos=n_proc)

    if exp in ("amortizacion", "todos"):
        run_amortization()

    if exp in ("resumen", "todos"):
        write_summary()

    print("\n[main] Todos los experimentos completados.")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
