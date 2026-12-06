"""_analyze_csv.py – Lee raw.csv y preprocess.csv y emite estadísticos para docs/texto_resultados.md."""
import csv
import math
import pathlib
import statistics
import sys

RESULTS = pathlib.Path("experiments/results")
RAW_CSV = RESULTS / "raw.csv"
PRE_CSV = RESULTS / "preprocess.csv"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stat(vals):
    if not vals:
        return "—", "—"
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def fmt(m, s, dec=2):
    if m == "—":
        return "—"
    return f"{m:.{dec}f} ± {s:.{dec}f}"


def main():
    if not RAW_CSV.exists():
        print("ERROR: raw.csv no encontrado.", file=sys.stderr)
        sys.exit(1)

    rows = read_csv(RAW_CSV)
    pre_rows = read_csv(PRE_CSV) if PRE_CSV.exists() else []

    levels = ["facil", "medio", "dificil"]
    algos  = ["bfs", "ucs", "astar_euclid", "astar_lr"]
    algo_label = {"bfs": "BFS", "ucs": "UCS", "astar_euclid": "A*-euclid", "astar_lr": "A*-LR"}
    DEFAULT_VARIANT = "sectores_4"

    print("=" * 70)
    print("TABLA II – Comparación de algoritmos")
    print("=" * 70)
    for level in levels:
        print(f"\n--- Nivel: {level} ---")
        for algo in algos:
            variant = DEFAULT_VARIANT if algo == "astar_lr" else ""
            sub = [r for r in rows
                   if r["level"] == level and r["algo"] == algo and r["variant"] == variant]
            # Deduplicar por query_id: quedarse con la primera aparición
            seen = set()
            dedup = []
            for r in sub:
                if r["query_id"] not in seen:
                    seen.add(r["query_id"])
                    dedup.append(r)
            sub = dedup

            n_total = len(sub)
            found = [r for r in sub if r["found"] == "True"]
            n_found = len(found)

            exp_m, exp_s = stat([int(r["expanded"]) for r in sub])
            gen_m, gen_s = stat([int(r["generated"]) for r in sub])
            t_m, t_s     = stat([float(r["time_ms_mean"]) for r in sub])
            b_vals = [float(r["b_star"]) for r in found if r["b_star"]]
            b_m, b_s     = stat(b_vals)
            cost_vals = [float(r["cost"]) for r in found]
            cost_m, cost_s = stat(cost_vals)

            print(f"  {algo_label[algo]:<12} n={n_total} found={n_found}"
                  f"  exp={fmt(exp_m,exp_s,1)}"
                  f"  time={fmt(t_m,t_s,4)}ms"
                  f"  cost={fmt(cost_m,cost_s,2)}s"
                  f"  b*={fmt(b_m,b_s,4)}")

    print("\n" + "=" * 70)
    print("BRECHA DE COSTO BFS vs UCS")
    print("=" * 70)
    for level in levels:
        bfs_d = {}
        ucs_d = {}
        for r in rows:
            if r["level"] != level or r["found"] != "True":
                continue
            qid = r["query_id"]
            if r["algo"] == "bfs" and qid not in bfs_d:
                bfs_d[qid] = float(r["cost"])
            if r["algo"] == "ucs" and qid not in ucs_d:
                ucs_d[qid] = float(r["cost"])
        gaps = []
        for qid in bfs_d:
            if qid in ucs_d and ucs_d[qid] > 0:
                gaps.append((bfs_d[qid] - ucs_d[qid]) / ucs_d[qid] * 100)
        m, s = stat(gaps)
        print(f"  {level}: brecha media = {fmt(m,s,2)} %  (n={len(gaps)})")

    print("\n" + "=" * 70)
    print("REDUCCIÓN DE NODOS EXPANDIDOS (vs UCS)")
    print("=" * 70)
    for level in levels:
        ucs_exp = {}
        ae_exp  = {}
        lr_exp  = {}
        for r in rows:
            if r["level"] != level:
                continue
            qid = r["query_id"]
            if r["algo"] == "ucs" and qid not in ucs_exp:
                ucs_exp[qid] = int(r["expanded"])
            if r["algo"] == "astar_euclid" and qid not in ae_exp:
                ae_exp[qid] = int(r["expanded"])
            if r["algo"] == "astar_lr" and r["variant"] == DEFAULT_VARIANT and qid not in lr_exp:
                lr_exp[qid] = int(r["expanded"])

        common = set(ucs_exp) & set(ae_exp) & set(lr_exp)
        pct_ae = [(ucs_exp[q] - ae_exp[q]) / ucs_exp[q] * 100 for q in common if ucs_exp[q] > 0]
        pct_lr = [(ucs_exp[q] - lr_exp[q]) / ucs_exp[q] * 100 for q in common if ucs_exp[q] > 0]

        # Excepciones: AE > UCS o LR > UCS
        exc_ae = [q for q in common if ae_exp[q] > ucs_exp[q]]
        exc_lr = [q for q in common if lr_exp[q] > ucs_exp[q]]

        m_ae, s_ae = stat(pct_ae)
        m_lr, s_lr = stat(pct_lr)
        print(f"  {level}:")
        print(f"    A*-euclid vs UCS: reducción = {fmt(m_ae,s_ae,1)} %  excepciones={len(exc_ae)}")
        print(f"    A*-LR vs UCS:     reducción = {fmt(m_lr,s_lr,1)} %  excepciones={len(exc_lr)}")
        # Verificar mismo costo
        cost_ok = True
        for r in rows:
            if r["level"] != level or r["found"] != "True":
                continue
            qid = r["query_id"]
            ucs_cost = next((float(x["cost"]) for x in rows
                             if x["level"]==level and x["algo"]=="ucs" and x["query_id"]==qid), None)
            if ucs_cost is None:
                continue
            if abs(float(r["cost"]) - ucs_cost) > 1e-4:
                cost_ok = False
                print(f"    COSTO DIFERENTE: {r['algo']} Q{qid} {float(r['cost']):.4f} vs ucs {ucs_cost:.4f}")
        print(f"    Mismo costo que UCS en todas las consultas: {cost_ok}")

    print("\n" + "=" * 70)
    print("TABLA III – Variantes de landmarks (nivel dificil)")
    print("=" * 70)
    variant_names = ["solo_D0", "aleatoria_4", "lejano_4", "sectores_2", "sectores_4", "sectores_8"]
    pre_map = {r["variant"]: float(r["time_ms"]) for r in pre_rows if r["level"] == "dificil"}
    for vname in variant_names:
        sub = [r for r in rows
               if r["level"] == "dificil" and r["algo"] == "astar_lr" and r["variant"] == vname]
        seen = set()
        dedup = []
        for r in sub:
            if r["query_id"] not in seen:
                seen.add(r["query_id"])
                dedup.append(r)
        sub = dedup
        if not sub:
            print(f"  {vname}: sin datos")
            continue
        exp_m, exp_s = stat([int(r["expanded"]) for r in sub])
        t_m, t_s     = stat([float(r["time_ms_mean"]) for r in sub])
        t_pre = pre_map.get(vname, math.nan)
        t_pre_s = f"{t_pre:.2f}" if not math.isnan(t_pre) else "—"
        print(f"  {vname:<14} T_pre={t_pre_s}ms  exp={fmt(exp_m,exp_s,1)}  time={fmt(t_m,t_s,4)}ms  n={len(sub)}")

    print("\n" + "=" * 70)
    print("AMORTIZACIÓN Q = T_pre / (t_rival - t_LR)")
    print("=" * 70)
    for level in levels:
        level_found = [r for r in rows if r["level"] == level and r["found"] == "True"]
        t_lr_all = []
        seen_lr = set()
        for r in level_found:
            if r["algo"] == "astar_lr" and r["variant"] == DEFAULT_VARIANT and r["query_id"] not in seen_lr:
                t_lr_all.append(float(r["time_ms_mean"]))
                seen_lr.add(r["query_id"])
        if not t_lr_all:
            print(f"  {level}: sin datos A*-LR")
            continue
        t_lr = statistics.mean(t_lr_all)
        t_pre = pre_map.get(DEFAULT_VARIANT, math.nan)
        for rival in ["ucs", "astar_euclid"]:
            t_rival_all = []
            seen_r = set()
            for r in level_found:
                if r["algo"] == rival and r["query_id"] not in seen_r:
                    t_rival_all.append(float(r["time_ms_mean"]))
                    seen_r.add(r["query_id"])
            if not t_rival_all:
                continue
            t_rival = statistics.mean(t_rival_all)
            if t_lr >= t_rival:
                q_str = "no se amortiza"
            elif math.isnan(t_pre):
                q_str = "T_pre desconocido"
            else:
                q_str = f"{t_pre / (t_rival - t_lr):.1f} consultas"
            print(f"  {level} vs {rival}: T_pre={t_pre:.2f if not math.isnan(t_pre) else 'nan'}ms  t_rival={t_rival:.4f}ms  t_LR={t_lr:.4f}ms  Q={q_str}")

    print("\n" + "=" * 70)
    print("ESCALAMIENTO – nodos expandidos por tamaño")
    print("=" * 70)
    sizes = set(r["level"] for r in rows if r["level"] not in ("facil","medio","dificil"))
    all_levels = ["facil", "medio", "dificil"] + sorted(sizes)
    for level in all_levels:
        sub = {}
        for algo in algos:
            variant = DEFAULT_VARIANT if algo == "astar_lr" else ""
            vals = []
            seen = set()
            for r in rows:
                if r["level"] == level and r["algo"] == algo and r["variant"] == variant:
                    if r["query_id"] not in seen:
                        seen.add(r["query_id"])
                        vals.append(int(r["expanded"]))
            sub[algo] = vals
        if not any(sub.values()):
            continue
        print(f"  {level}:")
        for algo in algos:
            m, s = stat(sub[algo])
            print(f"    {algo_label[algo]:<12}: exp={fmt(m,s,1)}  n={len(sub[algo])}")

    print("\nAnálisis completado.")


if __name__ == "__main__":
    main()
