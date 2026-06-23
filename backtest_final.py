#!/usr/bin/env python3
"""Final backtest: V5 meta-ensemble vs all previous versions."""
from data.tournament import COMPLETED_RESULTS
from models.monte_carlo import simulate_match, optimal_prediction
from models.v3_adaptive import optimal_v3_prediction
from models.v4_calibrated import optimal_v4_prediction
from models.v5_ensemble import optimal_v5_prediction
from collections import Counter


def score_pred(ph, pa, ah, aa):
    if ph == ah and pa == aa: return 3, "EXACT"
    if ((ph > pa and ah > aa) or (ph == pa and ah == aa) or
        (ph < pa and ah < aa)): return 1, "OK"
    return 0, "MISS"


def run():
    print("=" * 115)
    print("  FINAL BACKTEST: V1 vs V3 vs V4 vs V5 (all 46 matches)")
    print("=" * 115)
    print(f"  {'Match':<40} {'Act':>5} │ {'V1':>5}{'':>6}│ {'V3':>5}{'':>6}│ "
          f"{'V4':>5}{'':>6}│ {'V5':>5}{'':>6}│ {'Strategy':<28}")
    print(f"  {'─'*40} {'─'*5} │ {'─'*11}│ {'─'*11}│ {'─'*11}│ {'─'*11}│ {'─'*28}")

    t = {v: 0 for v in ["v1", "v3", "v4", "v5"]}
    ex = {v: 0 for v in t}
    ok = {v: 0 for v in t}
    v5_scores = Counter()

    for home, away, ah, aa, md, _ in COMPLETED_RESULTS:
        v1 = optimal_prediction(simulate_match(home, away, md))["predicted_score"]
        v3 = optimal_v3_prediction(home, away, md)["predicted_score"]
        v4 = optimal_v4_prediction(home, away, md)["predicted_score"]
        v5r = optimal_v5_prediction(home, away, md)
        v5 = v5r["predicted_score"]

        results = {}
        for ver, pred in [("v1",v1), ("v3",v3), ("v4",v4), ("v5",v5)]:
            pts, tag = score_pred(pred[0], pred[1], ah, aa)
            t[ver] += pts
            if pts == 3: ex[ver] += 1
            elif pts == 1: ok[ver] += 1
            results[ver] = (pred, pts, tag)

        v5_scores[f"{v5[0]}-{v5[1]}"] += 1

        m = f"{home} {ah}-{aa} {away}"
        delta = ""
        v5pts = results["v5"][1]
        best_other = max(results["v1"][1], results["v3"][1], results["v4"][1])
        if v5pts > best_other: delta = " <<<"
        elif v5pts < best_other: delta = " >>>"

        line = f"  {m:<40} {ah}-{aa:>2}  │ "
        for ver in ["v1", "v3", "v4", "v5"]:
            p, _, tg = results[ver]
            line += f"{p[0]}-{p[1]:>2} {tg:>5}│ "
        line += f"{v5r['strategy']:<28}{delta}"
        print(line)

    n = len(COMPLETED_RESULTS)
    print(f"\n  {'═' * 110}")
    for ver, label in [("v1","V1 Poisson"), ("v3","V3 Adaptive"),
                       ("v4","V4 Calibrated"), ("v5","V5 Meta-Ensemble")]:
        miss = n - ex[ver] - ok[ver]
        print(f"  {label:<20}: {t[ver]:>3} pts │ "
              f"{ex[ver]:>2} exact ({ex[ver]*3:>2}p) + "
              f"{ok[ver]:>2} outcome ({ok[ver]:>2}p) + "
              f"{miss:>2} miss │ "
              f"{t[ver]/n:.2f} pts/match")

    print(f"\n  V5 Score Distribution:")
    for score, count in sorted(v5_scores.items(), key=lambda x: -x[1]):
        print(f"    {score:>4}: {count:>2} {'█' * count}")

    actual = Counter()
    for _, _, gh, ga, _, _ in COMPLETED_RESULTS:
        actual[f"{gh}-{ga}"] += 1
    print(f"\n  Actual:")
    for score, count in sorted(actual.items(), key=lambda x: -x[1]):
        print(f"    {score:>4}: {count:>2} {'█' * count}")


if __name__ == "__main__":
    run()
