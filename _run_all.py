"""_run_all.py – Lanza todos los experimentos de forma completamente serial (sin Pool).
Sin multiprocessing para evitar problemas en Windows con spawn.
"""
import csv
import math
import pathlib
import statistics
import time

RESULTS = pathlib.Path("experiments/results")
RAW_CSV = RESULTS / "raw.csv"
PRE_CSV = RESULTS / "preprocess.csv"
RESUMEN = RESULTS / "resumen.md"

RAW_FIELDS = [
    "level", "query_id", "algo", "variant",
    "found", "cost", "steps", "expanded", "generated",
    "time_ms_mean", "time_ms_runs", "b_star",
]
PRE_FIELDS = ["level", "variant", "time_ms", "landmarks"]
SEED_LANDMARKS = 3000
N_RUNS = 5
DEFAULT_VARIANT = "sectores_4"


def ensure():
    RESULTS.mkdir(parents=True, exist_ok=True)


def init_csv(path, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()


def append_row(path, fields, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def measure(algo, scenario, query, pre):
    from core.search import search as core_search
    # warmup
    core_search(algo, scenario, query, pre=pre, record_events=False)
    times = []
    sol = None
    for _ in range(N_RUNS):
        t0 = time.perf_counter_ns()
        sol = core_search(algo, scenario, query, pre=pre, record_events=False)
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1_000_000.0)
    t_mean = statistics.mean(times)
    t_runs = ";".join(f"{t:.6f}" for t in times)
    return sol, t_mean, t_runs


def run_comparison():
    from core.generator import generate_scenario, generate_queries, _scenario_seed, _query_seed
    from core.landmarks import preprocess as lm_pre

    LEVEL_INDEX = {"facil": 0, "medio": 1, "dificil": 2}
    algos = [
        ("bfs",          "",              0,  ""),
        ("ucs",          "",              0,  ""),
        ("astar_euclid", "",              0,  ""),
        ("astar_lr",     DEFAULT_VARIANT, 4,  "sectores"),
    ]

    for level in ["facil", "medio", "dificil"]:
        idx = LEVEL_INDEX[level]
        scenario = generate_scenario(level, _scenario_seed(idx))
        queries  = generate_queries(scenario, n=30, seed=_query_seed(idx))

        pre = lm_pre(scenario.graph, scenario.hospitals,
                     k=4, strategy="sectores", seed=SEED_LANDMARKS)
        append_row(PRE_CSV, PRE_FIELDS, {
            "level": level, "variant": DEFAULT_VARIANT,
            "time_ms": f"{pre.time_ms:.4f}", "landmarks": len(pre.landmarks),
        })

        total = len(queries) * len(algos)
        done = 0
        print(f"  [{level}] {total} tareas", flush=True)
        for algo, variant, k, strategy in algos:
            cur_pre = pre if algo == "astar_lr" else None
            for q in queries:
                sol, t_mean, t_runs = measure(algo, scenario, q, cur_pre)
                row = {
                    "level": level, "query_id": q.id, "algo": algo, "variant": variant,
                    "found": sol.found,
                    "cost": f"{sol.cost:.6f}" if sol.found else "inf",
                    "steps": sol.steps, "expanded": sol.expanded, "generated": sol.generated,
                    "time_ms_mean": f"{t_mean:.6f}", "time_ms_runs": t_runs,
                    "b_star": f"{sol.b_star:.6f}" if sol.b_star is not None else "",
                }
                append_row(RAW_CSV, RAW_FIELDS, row)
                done += 1
                if done % 10 == 0 or done == total:
                    pct = 100 * done // total
                    print(f"    {done}/{total} ({pct}%)", flush=True)


def run_landmark_variants():
    from core.generator import generate_scenario, generate_queries, _scenario_seed, _query_seed
    from core.landmarks import preprocess as lm_pre

    level = "dificil"
    idx = 2
    scenario = generate_scenario(level, _scenario_seed(idx))
    queries  = generate_queries(scenario, n=30, seed=_query_seed(idx))

    variants = [
        ("solo_D0",     0, "aleatoria"),
        ("aleatoria_4", 4, "aleatoria"),
        ("lejano_4",    4, "lejano"),
        ("sectores_2",  2, "sectores"),
        ("sectores_4",  4, "sectores"),
        ("sectores_8",  8, "sectores"),
    ]

    total = len(queries) * len(variants)
    done = 0
    print(f"  [variantes/dificil] {total} tareas", flush=True)

    for vname, k, strategy in variants:
        pre = lm_pre(scenario.graph, scenario.hospitals,
                     k=k, strategy=strategy, seed=SEED_LANDMARKS)
        append_row(PRE_CSV, PRE_FIELDS, {
            "level": level, "variant": vname,
            "time_ms": f"{pre.time_ms:.4f}", "landmarks": len(pre.landmarks),
        })
        for q in queries:
            sol, t_mean, t_runs = measure("astar_lr", scenario, q, pre)
            row = {
                "level": level, "query_id": q.id, "algo": "astar_lr", "variant": vname,
                "found": sol.found,
                "cost": f"{sol.cost:.6f}" if sol.found else "inf",
                "steps": sol.steps, "expanded": sol.expanded, "generated": sol.generated,
                "time_ms_mean": f"{t_mean:.6f}", "time_ms_runs": t_runs,
                "b_star": f"{sol.b_star:.6f}" if sol.b_star is not None else "",
            }
            append_row(RAW_CSV, RAW_FIELDS, row)
            done += 1
            if done % 20 == 0 or done == total:
                pct = 100 * done // total
                print(f"    {done}/{total} ({pct}%)", flush=True)


def run_amortization_and_summary():
    from core.metrics import amortization

    rows     = read_csv(RAW_CSV)
    pre_rows = read_csv(PRE_CSV)
    pre_map  = {(r["level"], r["variant"]): float(r["time_ms"]) for r in pre_rows}

    levels       = ["facil", "medio", "dificil"]
    rival_algos  = ["ucs", "astar_euclid"]

    lines = []
    lines.append("# Resumen de Experimentos\n\n")
    lines.append("_Generado por _run_all.py._\n\n")

    # Tabla II
    algos_ii = [
        ("bfs", ""), ("ucs", ""), ("astar_euclid", ""), ("astar_lr", DEFAULT_VARIANT),
    ]
    algo_label = {"bfs": "BFS", "ucs": "UCS", "astar_euclid": "A*-euclid", "astar_lr": "A*-LR"}

    lines.append("## Tabla II – Comparación de algoritmos\n\n")
    lines.append("| Nivel | Algoritmo | Variante | Expandidos media±desv | Generados media±desv | Tiempo ms media±desv | b* media±desv | Consultas con solución |\n")
    lines.append("|" + "---|" * 8 + "\n")

    for level in levels:
        for algo, variant in algos_ii:
            sub = [r for r in rows if r["level"] == level and r["algo"] == algo and r["variant"] == variant]
            seen = set(); dedup = []
            for r in sub:
                if r["query_id"] not in seen:
                    seen.add(r["query_id"]); dedup.append(r)
            sub = dedup
            if not sub:
                continue
            found_rows = [r for r in sub if r["found"] == "True"]
            n_found = len(found_rows)

            def _stat(key, cast=float):
                vals = [cast(r[key]) for r in sub if r[key] not in ("", "inf")]
                if not vals: return "—"
                m = statistics.mean(vals)
                s = statistics.stdev(vals) if len(vals) > 1 else 0.0
                return f"{m:.2f}±{s:.2f}"

            lines.append(
                f"| {level} | {algo_label.get(algo,algo)} | {variant or '—'} | "
                f"{_stat('expanded',int)} | {_stat('generated',int)} | "
                f"{_stat('time_ms_mean')} | {_stat('b_star')} | "
                f"{n_found}/{len(sub)} |\n"
            )

    lines.append("\n")

    # Tabla III
    variant_names = ["solo_D0", "aleatoria_4", "lejano_4", "sectores_2", "sectores_4", "sectores_8"]
    pre_dificil = {r["variant"]: float(r["time_ms"]) for r in pre_rows if r["level"] == "dificil"}

    lines.append("## Tabla III – Variantes de landmarks (nivel dificil)\n\n")
    lines.append("| Variante | T_pre ms | Expandidos media±desv | Tiempo ms media±desv | b* media±desv |\n")
    lines.append("|" + "---|" * 5 + "\n")

    for vname in variant_names:
        sub = [r for r in rows if r["level"] == "dificil" and r["algo"] == "astar_lr" and r["variant"] == vname]
        seen = set(); dedup = []
        for r in sub:
            if r["query_id"] not in seen:
                seen.add(r["query_id"]); dedup.append(r)
        sub = dedup
        if not sub: continue

        def _stat_v(key, cast=float):
            vals = [cast(r[key]) for r in sub if r[key] not in ("", "inf")]
            if not vals: return "—"
            m = statistics.mean(vals); s = statistics.stdev(vals) if len(vals) > 1 else 0.0
            return f"{m:.2f}±{s:.2f}"

        t_pre = pre_dificil.get(vname, math.nan)
        t_pre_s = f"{t_pre:.2f}" if not math.isnan(t_pre) else "—"
        lines.append(
            f"| {vname} | {t_pre_s} | {_stat_v('expanded',int)} | "
            f"{_stat_v('time_ms_mean')} | {_stat_v('b_star')} |\n"
        )

    lines.append("\n")

    # Brecha BFS
    lines.append("## Brecha de costo BFS\n\n")
    lines.append("| Nivel | Brecha media (%) | ± Desv |\n")
    lines.append("|---|---|---|\n")
    for level in levels:
        bfs_d = {}; ucs_d = {}
        for r in rows:
            if r["level"] != level or r["found"] != "True": continue
            qid = r["query_id"]
            if r["algo"] == "bfs" and qid not in bfs_d: bfs_d[qid] = float(r["cost"])
            if r["algo"] == "ucs" and qid not in ucs_d: ucs_d[qid] = float(r["cost"])
        gaps = [(bfs_d[q] - ucs_d[q]) / ucs_d[q] * 100 for q in bfs_d if q in ucs_d and ucs_d[q] > 0]
        if gaps:
            m = statistics.mean(gaps); s = statistics.stdev(gaps) if len(gaps) > 1 else 0.0
            lines.append(f"| {level} | {m:.2f} | ±{s:.2f} |\n")

    lines.append("\n")

    # Reducción de expandidos
    lines.append("## Reducción de nodos expandidos (vs UCS)\n\n")
    lines.append("| Nivel | Algoritmo | Reducción media (%) | ± Desv | Excepciones |\n")
    lines.append("|---|---|---|---|---|\n")
    for level in levels:
        ucs_e = {}; ae_e = {}; lr_e = {}
        for r in rows:
            if r["level"] != level: continue
            qid = r["query_id"]
            if r["algo"] == "ucs" and qid not in ucs_e: ucs_e[qid] = int(r["expanded"])
            if r["algo"] == "astar_euclid" and qid not in ae_e: ae_e[qid] = int(r["expanded"])
            if r["algo"] == "astar_lr" and r["variant"] == DEFAULT_VARIANT and qid not in lr_e:
                lr_e[qid] = int(r["expanded"])
        for name, exp_d in [("A*-euclid", ae_e), ("A*-LR", lr_e)]:
            common = set(ucs_e) & set(exp_d)
            pcts = [(ucs_e[q] - exp_d[q]) / ucs_e[q] * 100 for q in common if ucs_e[q] > 0]
            excs = [q for q in common if exp_d[q] > ucs_e[q]]
            m = statistics.mean(pcts) if pcts else float("nan")
            s = statistics.stdev(pcts) if len(pcts) > 1 else 0.0
            m_s = f"{m:.1f}" if not math.isnan(m) else "—"
            lines.append(f"| {level} | {name} | {m_s} | ±{s:.1f} | {len(excs)} |\n")

    lines.append("\n")

    # Amortización
    lines.append("## Amortización Q\n\n")
    lines.append("| Nivel | Rival | T_pre (ms) | t_rival (ms) | t_LR (ms) | Q |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for level in levels:
        level_found = [r for r in rows if r["level"] == level and r["found"] == "True"]
        t_lr_all = []
        seen_lr = set()
        for r in level_found:
            if r["algo"] == "astar_lr" and r["variant"] == DEFAULT_VARIANT and r["query_id"] not in seen_lr:
                t_lr_all.append(float(r["time_ms_mean"])); seen_lr.add(r["query_id"])
        if not t_lr_all: continue
        t_lr = statistics.mean(t_lr_all)
        t_pre = pre_map.get((level, DEFAULT_VARIANT), math.nan)
        for rival in rival_algos:
            t_rival_all = []
            seen_r = set()
            for r in level_found:
                if r["algo"] == rival and r["query_id"] not in seen_r:
                    t_rival_all.append(float(r["time_ms_mean"])); seen_r.add(r["query_id"])
            if not t_rival_all: continue
            t_rival = statistics.mean(t_rival_all)
            if t_lr >= t_rival:
                q_str = "no se amortiza"
            elif math.isnan(t_pre):
                q_str = "T_pre desconocido"
            else:
                q_str = f"{t_pre / (t_rival - t_lr):.1f}"
            t_pre_s = f"{t_pre:.4f}" if not math.isnan(t_pre) else "—"
            lines.append(
                f"| {level} | {rival} | {t_pre_s} | {t_rival:.4f} | {t_lr:.4f} | {q_str} |\n"
            )

    lines.append("\n")

    # Mismo costo
    lines.append("## Verificación: mismo costo que UCS\n\n")
    for level in levels:
        ucs_cost = {}
        for r in rows:
            if r["level"] == level and r["algo"] == "ucs" and r["found"] == "True" and r["query_id"] not in ucs_cost:
                ucs_cost[r["query_id"]] = float(r["cost"])
        diffs = []
        for r in rows:
            if r["level"] != level or r["algo"] in ("ucs", "bfs") or r["found"] != "True": continue
            if r["query_id"] in ucs_cost:
                diff = abs(float(r["cost"]) - ucs_cost[r["query_id"]])
                if diff > 1e-4:
                    diffs.append(f"{r['algo']}(v={r['variant']}) Q{r['query_id']} diff={diff:.6f}")
        ok = "SÍ" if not diffs else "NO: " + "; ".join(diffs)
        lines.append(f"- {level}: {ok}\n")

    lines.append("\n")

    with open(RESUMEN, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"Resumen guardado en {RESUMEN}")


if __name__ == "__main__":
    import sys as _sys
    # Redirigir stdout y stderr a un archivo de log
    _log = open("_run_all.log", "w", encoding="utf-8", buffering=1)
    _sys.stdout = _log
    _sys.stderr = _log

    ensure()
    # Limpiar CSVs previos
    for p in [RAW_CSV, PRE_CSV, RESUMEN]:
        if p.exists():
            p.unlink()
            print(f"Borrado: {p}", flush=True)
    init_csv(RAW_CSV, RAW_FIELDS)
    init_csv(PRE_CSV, PRE_FIELDS)
    print("CSVs inicializados.", flush=True)

    print("\n[1/3] Comparacion (3 niveles x 30 consultas x 4 algoritmos)...", flush=True)
    run_comparison()

    print("\n[2/3] Variantes de landmarks (nivel dificil)...", flush=True)
    run_landmark_variants()

    print("\n[3/3] Resumen + amortizacion...", flush=True)
    run_amortization_and_summary()

    print("\nTodos los experimentos completados.", flush=True)
    _log.close()
