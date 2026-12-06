import sys, pathlib, traceback

BASE = pathlib.Path(r"c:\Users\Zradd\Desktop\ambulancia-astar")
LOG  = BASE / "_probe2.log"

with open(LOG, "w", encoding="utf-8", buffering=1) as log:
    log.write("START\n"); log.flush()
    try:
        sys.path.insert(0, str(BASE))
        log.write(f"sys.path[0]={sys.path[0]}\n"); log.flush()

        from core.generator import generate_scenario, _scenario_seed, _query_seed, generate_queries
        log.write("import generator OK\n"); log.flush()

        from core.landmarks import preprocess as lm_pre
        log.write("import landmarks OK\n"); log.flush()

        from core.search import search as core_search
        log.write("import search OK\n"); log.flush()

        import time, statistics
        log.write("generating facil...\n"); log.flush()
        t0 = time.perf_counter()
        scenario = generate_scenario("facil", _scenario_seed(0))
        t1 = time.perf_counter()
        log.write(f"scenario ok: n={scenario.graph.n} edges={len(scenario.graph.edges)} in {t1-t0:.3f}s\n"); log.flush()

        queries = generate_queries(scenario, n=30, seed=_query_seed(0))
        log.write(f"queries: {len(queries)}\n"); log.flush()

        t0 = time.perf_counter()
        pre = lm_pre(scenario.graph, scenario.hospitals, k=4, strategy="sectores", seed=3000)
        t1 = time.perf_counter()
        log.write(f"preprocess: {pre.time_ms:.2f}ms in {t1-t0:.3f}s\n"); log.flush()

        q = queries[0]
        sol_ucs = core_search("ucs", scenario, q, record_events=False)
        log.write(f"ucs Q0: found={sol_ucs.found} cost={sol_ucs.cost:.4f} exp={sol_ucs.expanded}\n"); log.flush()

        sol_lr = core_search("astar_lr", scenario, q, pre=pre, record_events=False)
        log.write(f"astar_lr Q0: found={sol_lr.found} cost={sol_lr.cost:.4f} exp={sol_lr.expanded}\n"); log.flush()

        log.write("ALL OK\n"); log.flush()
    except Exception:
        log.write("EXCEPTION:\n"); log.flush()
        log.write(traceback.format_exc()); log.flush()
