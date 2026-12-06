import pathlib, sys
log = open("_probe.log", "w", encoding="utf-8", buffering=1)
log.write("start\n"); log.flush()

try:
    from core.generator import generate_scenario, _scenario_seed, _query_seed, generate_queries
    log.write("generator OK\n"); log.flush()
except Exception as e:
    log.write(f"generator FAIL: {e}\n"); log.flush(); sys.exit(1)

try:
    from core.landmarks import preprocess as lm_pre
    log.write("landmarks OK\n"); log.flush()
except Exception as e:
    log.write(f"landmarks FAIL: {e}\n"); log.flush(); sys.exit(1)

try:
    from core.search import search as core_search
    log.write("search OK\n"); log.flush()
except Exception as e:
    log.write(f"search FAIL: {e}\n"); log.flush(); sys.exit(1)

log.write("generating facil scenario...\n"); log.flush()
scenario = generate_scenario("facil", _scenario_seed(0))
log.write(f"scenario: nodes={scenario.graph.n} edges={len(scenario.graph.edges)}\n"); log.flush()

queries = generate_queries(scenario, n=30, seed=_query_seed(0))
log.write(f"queries: {len(queries)}\n"); log.flush()

import time, statistics
pre = lm_pre(scenario.graph, scenario.hospitals, k=4, strategy="sectores", seed=3000)
log.write(f"preprocess: {pre.time_ms:.2f}ms  landmarks={pre.landmarks}\n"); log.flush()

q = queries[0]
log.write(f"Q0: base={q.base} patient={q.patient}\n"); log.flush()
sol = core_search("ucs", scenario, q, record_events=False)
log.write(f"ucs: found={sol.found} cost={sol.cost:.4f} exp={sol.expanded} time={sol.time_ms:.4f}ms\n"); log.flush()
sol2 = core_search("astar_lr", scenario, q, pre=pre, record_events=False)
log.write(f"astar_lr: found={sol2.found} cost={sol2.cost:.4f} exp={sol2.expanded} time={sol2.time_ms:.4f}ms\n"); log.flush()

log.write("ALL OK\n"); log.flush()
log.close()
