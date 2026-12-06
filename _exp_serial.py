"""Experimento serial completo — sin multiprocessing, escribe log a archivo."""
import csv, math, pathlib, statistics, sys, time, traceback

BASE    = pathlib.Path(r"c:\Users\Zradd\Desktop\ambulancia-astar")
RESULTS = BASE / "experiments" / "results"
LOG     = BASE / "_exp_serial.log"
RAW     = RESULTS / "raw.csv"
PRE     = RESULTS / "preprocess.csv"
RESUMEN = RESULTS / "resumen.md"

sys.path.insert(0, str(BASE))
RESULTS.mkdir(parents=True, exist_ok=True)

RAW_FIELDS = ["level","query_id","algo","variant","found","cost","steps",
              "expanded","generated","time_ms_mean","time_ms_runs","b_star"]
PRE_FIELDS = ["level","variant","time_ms","landmarks"]

def log(msg):
    with open(LOG, "a", encoding="utf-8", buffering=1) as f:
        f.write(msg + "\n")
    print(msg, flush=True)

def init_csv(path, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

def append_row(path, fields, row):
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writerow(row)

def measure(algo, scenario, query, pre, n_runs=5):
    from core.search import search as _search
    _search(algo, scenario, query, pre=pre, record_events=False)  # warmup
    times = []
    sol = None
    for _ in range(n_runs):
        t0 = time.perf_counter_ns()
        sol = _search(algo, scenario, query, pre=pre, record_events=False)
        times.append((time.perf_counter_ns() - t0) / 1e6)
    t_mean = statistics.mean(times)
    t_runs = ";".join(f"{t:.6f}" for t in times)
    return sol, t_mean, t_runs

def main():
    open(LOG, "w").close()   # reset log
    log("=== Experimento serial ambulancia-astar ===")

    from core.generator import generate_scenario, generate_queries, _scenario_seed, _query_seed
    from core.landmarks import preprocess as lm_pre
    from core.metrics import compute_b_star

    SEED_LM = 3000
    LEVELS  = ["facil", "medio", "dificil"]
    LEVEL_INDEX = {"facil":0, "medio":1, "dificil":2}

    init_csv(RAW, RAW_FIELDS)
    init_csv(PRE, PRE_FIELDS)

    # ── Tabla II: comparación BFS / UCS / A*-euclid / A*-LR ──────────
    log("\n--- Tabla II: comparacion de algoritmos ---")
    algos = [
        ("bfs",          "",              0,  ""),
        ("ucs",          "",              0,  ""),
        ("astar_euclid", "",              0,  ""),
        ("astar_lr",     "sectores_4",    4,  "sectores"),
    ]

    for level in LEVELS:
        idx = LEVEL_INDEX[level]
        log(f"\n[{level}] generando escenario...")
        scenario = generate_scenario(level, _scenario_seed(idx))
        queries  = generate_queries(scenario, n=30, seed=_query_seed(idx))
        log(f"[{level}] nodos={scenario.graph.n} aristas={len(scenario.graph.edges)} consultas={len(queries)}")

        # Preproceso A*-LR
        log(f"[{level}] preprocesando landmarks (sectores, k=4)...")
        pre = lm_pre(scenario.graph, scenario.hospitals, k=4, strategy="sectores", seed=SEED_LM)
        log(f"[{level}] T_pre={pre.time_ms:.4f} ms")
        append_row(PRE, PRE_FIELDS, {
            "level": level, "variant": "sectores_4",
            "time_ms": f"{pre.time_ms:.4f}", "landmarks": len(pre.landmarks)
        })

        for algo, variant, k, strategy in algos:
            cur_pre = pre if algo == "astar_lr" else None
            done = 0
            for q in queries:
                sol, t_mean, t_runs = measure(algo, scenario, q, cur_pre)
                row = {
                    "level": level, "query_id": q.id,
                    "algo": algo, "variant": variant,
                    "found": sol.found,
                    "cost": f"{sol.cost:.6f}" if sol.found else "inf",
                    "steps": sol.steps, "expanded": sol.expanded, "generated": sol.generated,
                    "time_ms_mean": f"{t_mean:.6f}", "time_ms_runs": t_runs,
                    "b_star": f"{sol.b_star:.6f}" if sol.b_star is not None else "",
                }
                append_row(RAW, RAW_FIELDS, row)
                done += 1
                if done % 5 == 0 or done == len(queries):
                    log(f"  [{level}] {algo:<14} {done}/{len(queries)} consultas")

    # ── Tabla III: variantes de landmarks (nivel difícil) ─────────────
    log("\n--- Tabla III: variantes de landmarks (dificil) ---")
    variants = [
        ("solo_D0",     0, "aleatoria"),
        ("aleatoria_4", 4, "aleatoria"),
        ("lejano_4",    4, "lejano"),
        ("sectores_2",  2, "sectores"),
        ("sectores_4",  4, "sectores"),
        ("sectores_8",  8, "sectores"),
    ]
    idx = LEVEL_INDEX["dificil"]
    scenario_d = generate_scenario("dificil", _scenario_seed(idx))
    queries_d  = generate_queries(scenario_d, n=30, seed=_query_seed(idx))

    for vname, k, strategy in variants:
        log(f"  [variante {vname}] preprocesando...")
        pre_v = lm_pre(scenario_d.graph, scenario_d.hospitals, k=k, strategy=strategy, seed=SEED_LM)
        log(f"  [variante {vname}] T_pre={pre_v.time_ms:.4f} ms")
        append_row(PRE, PRE_FIELDS, {
            "level": "dificil", "variant": vname,
            "time_ms": f"{pre_v.time_ms:.4f}", "landmarks": len(pre_v.landmarks)
        })
        done = 0
        for q in queries_d:
            sol, t_mean, t_runs = measure("astar_lr", scenario_d, q, pre_v)
            row = {
                "level": "dificil", "query_id": q.id,
                "algo": "astar_lr", "variant": vname,
                "found": sol.found,
                "cost": f"{sol.cost:.6f}" if sol.found else "inf",
                "steps": sol.steps, "expanded": sol.expanded, "generated": sol.generated,
                "time_ms_mean": f"{t_mean:.6f}", "time_ms_runs": t_runs,
                "b_star": f"{sol.b_star:.6f}" if sol.b_star is not None else "",
            }
            append_row(RAW, RAW_FIELDS, row)
            done += 1
            if done % 10 == 0 or done == len(queries_d):
                log(f"    {vname} {done}/{len(queries_d)}")

    log("\n=== Experimento terminado. Generando resumen... ===")
    write_resumen()
    log("=== LISTO ===")

def write_resumen():
    rows_all = []
    with open(RAW, newline="", encoding="utf-8") as f:
        rows_all = list(csv.DictReader(f))
    pre_rows = []
    with open(PRE, newline="", encoding="utf-8") as f:
        pre_rows = list(csv.DictReader(f))

    LEVELS = ["facil", "medio", "dificil"]
    DEFAULT = "sectores_4"

    def stat(vals):
        if not vals: return "—", "—"
        m = statistics.mean(vals)
        s = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return m, s

    # Deduplicar por (level, query_id, algo, variant) → quedar con la primera
    seen = set(); rows = []
    for r in rows_all:
        key = (r["level"], r["query_id"], r["algo"], r["variant"])
        if key not in seen:
            seen.add(key); rows.append(r)

    lines = ["# Resumen de Experimentos\n\n"]

    # ── Tabla II ──────────────────────────────────────────────────────
    lines.append("## Tabla II — Comparación de algoritmos\n\n")
    lines.append("| Nivel | Algoritmo | Variante | Expandidos media±desv | "
                 "Generados media±desv | Tiempo ms media±desv | b* media±desv | n/found |\n")
    lines.append("|" + "---|"*8 + "\n")
    algo_label = {"bfs":"BFS","ucs":"UCS","astar_euclid":"A*-euclid","astar_lr":"A*-LR"}
    for level in LEVELS:
        for algo, variant in [("bfs",""),("ucs",""),("astar_euclid",""),("astar_lr",DEFAULT)]:
            sub = [r for r in rows if r["level"]==level and r["algo"]==algo and r["variant"]==variant]
            if not sub: continue
            found = [r for r in sub if r["found"]=="True"]
            def _s(key, cast=float):
                vals=[cast(r[key]) for r in sub if r[key] not in ("","inf")]
                m,s=stat(vals); return f"{m:.2f}±{s:.2f}" if m!="—" else "—"
            lines.append(f"| {level} | {algo_label.get(algo,algo)} | {variant or '—'} | "
                         f"{_s('expanded',int)} | {_s('generated',int)} | "
                         f"{_s('time_ms_mean')} | {_s('b_star')} | {len(found)}/{len(sub)} |\n")
    lines.append("\n")

    # ── Tabla III ─────────────────────────────────────────────────────
    lines.append("## Tabla III — Variantes de landmarks (nivel difícil)\n\n")
    lines.append("| Variante | T_pre ms | Expandidos media±desv | Tiempo ms media±desv | b* media±desv |\n")
    lines.append("|"+"---|"*5+"\n")
    pre_map = {r["variant"]: float(r["time_ms"]) for r in pre_rows if r["level"]=="dificil"}
    for vname in ["solo_D0","aleatoria_4","lejano_4","sectores_2","sectores_4","sectores_8"]:
        sub=[r for r in rows if r["level"]=="dificil" and r["algo"]=="astar_lr" and r["variant"]==vname]
        if not sub: continue
        def _sv(key, cast=float):
            vals=[cast(r[key]) for r in sub if r[key] not in ("","inf")]
            m,s=stat(vals); return f"{m:.2f}±{s:.2f}" if m!="—" else "—"
        t_pre=pre_map.get(vname,math.nan)
        t_pre_s=f"{t_pre:.2f}" if not math.isnan(t_pre) else "—"
        lines.append(f"| {vname} | {t_pre_s} | {_sv('expanded',int)} | {_sv('time_ms_mean')} | {_sv('b_star')} |\n")
    lines.append("\n")

    # ── Brecha BFS ────────────────────────────────────────────────────
    lines.append("## Brecha de costo BFS vs UCS\n\n")
    lines.append("| Nivel | Brecha media (%) | ± Desv | n |\n")
    lines.append("|---|---|---|---|\n")
    for level in LEVELS:
        bfs_d={r["query_id"]:float(r["cost"]) for r in rows if r["level"]==level and r["algo"]=="bfs" and r["found"]=="True"}
        ucs_d={r["query_id"]:float(r["cost"]) for r in rows if r["level"]==level and r["algo"]=="ucs" and r["found"]=="True"}
        gaps=[(bfs_d[q]-ucs_d[q])/ucs_d[q]*100 for q in bfs_d if q in ucs_d and ucs_d[q]>0]
        if gaps:
            m,s=stat(gaps)
            lines.append(f"| {level} | {m:.2f} | ±{s:.2f} | {len(gaps)} |\n")
    lines.append("\n")

    # ── Reducción de expandidos ───────────────────────────────────────
    lines.append("## Reducción de nodos expandidos (vs UCS)\n\n")
    lines.append("| Nivel | Algoritmo | Reducción media (%) | ± Desv | Excepciones |\n")
    lines.append("|---|---|---|---|---|\n")
    for level in LEVELS:
        ucs_e={r["query_id"]:int(r["expanded"]) for r in rows if r["level"]==level and r["algo"]=="ucs"}
        for aname, variant in [("astar_euclid",""),("astar_lr",DEFAULT)]:
            ae_e={r["query_id"]:int(r["expanded"]) for r in rows if r["level"]==level and r["algo"]==aname and r["variant"]==variant}
            common=set(ucs_e)&set(ae_e)
            pcts=[(ucs_e[q]-ae_e[q])/ucs_e[q]*100 for q in common if ucs_e[q]>0]
            excs=[q for q in common if ae_e[q]>ucs_e[q]]
            m,s=stat(pcts)
            m_s=f"{m:.1f}" if m!="—" else "—"
            lines.append(f"| {level} | {algo_label.get(aname,aname)} | {m_s} | ±{s if s!='—' else 0:.1f} | {len(excs)} |\n")
    lines.append("\n")

    # ── Amortización Q ────────────────────────────────────────────────
    lines.append("## Amortización Q\n\n")
    lines.append("| Nivel | Rival | T_pre (ms) | t_rival (ms) | t_LR (ms) | Q |\n")
    lines.append("|---|---|---|---|---|---|\n")
    pre_map2={(r["level"],r["variant"]):float(r["time_ms"]) for r in pre_rows}
    for level in LEVELS:
        found_rows=[r for r in rows if r["level"]==level and r["found"]=="True"]
        lr_times=[float(r["time_ms_mean"]) for r in found_rows if r["algo"]=="astar_lr" and r["variant"]==DEFAULT]
        if not lr_times: continue
        t_lr=statistics.mean(lr_times)
        t_pre=pre_map2.get((level,DEFAULT),math.nan)
        for rival in ["ucs","astar_euclid"]:
            rv_times=[float(r["time_ms_mean"]) for r in found_rows if r["algo"]==rival]
            if not rv_times: continue
            t_rival=statistics.mean(rv_times)
            if t_lr>=t_rival: q_str=f"no se amortiza (t_LR={t_lr:.4f} >= t_rival={t_rival:.4f})"
            elif math.isnan(t_pre): q_str="T_pre desconocido"
            else: q_str=f"{t_pre/(t_rival-t_lr):.1f} consultas"
            t_pre_s=f"{t_pre:.4f}" if not math.isnan(t_pre) else "—"
            lines.append(f"| {level} | {rival} | {t_pre_s} | {t_rival:.4f} | {t_lr:.4f} | {q_str} |\n")
    lines.append("\n")

    # ── Verificación mismo costo ──────────────────────────────────────
    lines.append("## Verificación: mismo costo que UCS\n\n")
    for level in LEVELS:
        ucs_cost={r["query_id"]:float(r["cost"]) for r in rows if r["level"]==level and r["algo"]=="ucs" and r["found"]=="True"}
        diffs=[]
        for r in rows:
            if r["level"]!=level or r["algo"] in ("ucs","bfs") or r["found"]!="True": continue
            if r["query_id"] in ucs_cost:
                d=abs(float(r["cost"])-ucs_cost[r["query_id"]])
                if d>1e-4: diffs.append(f"{r['algo']}(v={r['variant']}) Q{r['query_id']} diff={d:.6f}")
        ok="SÍ" if not diffs else "NO: "+("; ".join(diffs))
        lines.append(f"- {level}: {ok}\n")
    lines.append("\n")

    with open(RESUMEN, "w", encoding="utf-8") as f:
        f.writelines(lines)
    log(f"resumen.md escrito en {RESUMEN}")

if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("EXCEPCION FATAL:")
        log(traceback.format_exc())
