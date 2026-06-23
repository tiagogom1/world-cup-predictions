#!/usr/bin/env python3
"""Backtest V4 against all matches and compare to previous versions."""
from data.tournament import COMPLETED_RESULTS
from models.monte_carlo import simulate_match, optimal_prediction
from models.v3_adaptive import optimal_v3_prediction
from models.v4_calibrated import optimal_v4_prediction
from collections import Counter


def score_prediction(pred_h, pred_a, actual_h, actual_a):
    if pred_h == actual_h and pred_a == actual_a:
        return 3, "EXACT"
    elif ((pred_h > pred_a and actual_h > actual_a) or
          (pred_h == pred_a and actual_h == actual_a) or
          (pred_h < pred_a and actual_h < actual_a)):
        return 1, "OK"
    return 0, "MISS"


def run():
    print("=" * 105)
    print("  ALL 46 MATCHES: V1 vs V3 vs V4")
    print("=" * 105)
    print(f"  {'Match':<42} {'Actual':>6} │ {'V1':>5} {'':>5} │ "
          f"{'V3':>5} {'':>5} │ {'V4':>5} {'':>5}")
    print(f"  {'─'*42} {'─'*6} │ {'─'*5} {'─'*5} │ "
          f"{'─'*5} {'─'*5} │ {'─'*5} {'─'*5}")

    totals = {"v1": 0, "v3": 0, "v4": 0}
    exacts = {"v1": 0, "v3": 0, "v4": 0}
    outcomes_ok = {"v1": 0, "v3": 0, "v4": 0}
    v4_scores = Counter()
    actual_scores = Counter()

    for home, away, ah, aa, md, _ in COMPLETED_RESULTS:
        mc = optimal_prediction(simulate_match(home, away, md))["predicted_score"]
        v3 = optimal_v3_prediction(home, away, md)["predicted_score"]
        v4r = optimal_v4_prediction(home, away, md)
        v4 = v4r["predicted_score"]

        v1p, v1t = score_prediction(mc[0], mc[1], ah, aa)
        v3p, v3t = score_prediction(v3[0], v3[1], ah, aa)
        v4p, v4t = score_prediction(v4[0], v4[1], ah, aa)

        for ver, pts, tag in [("v1", v1p, v1t), ("v3", v3p, v3t), ("v4", v4p, v4t)]:
            totals[ver] += pts
            if pts == 3: exacts[ver] += 1
            elif pts == 1: outcomes_ok[ver] += 1

        v4_scores[f"{v4[0]}-{v4[1]}"] += 1
        actual_scores[f"{ah}-{aa}"] += 1

        match_str = f"{home} {ah}-{aa} {away}"
        delta = ""
        if v4p > max(v1p, v3p): delta = " <<<"
        elif v4p < min(v1p, v3p): delta = " >>>"

        print(f"  {match_str:<42} {ah}-{aa:>3}  │ "
              f"{mc[0]}-{mc[1]:>2} {v1t:>5} │ "
              f"{v3[0]}-{v3[1]:>2} {v3t:>5} │ "
              f"{v4[0]}-{v4[1]:>2} {v4t:>5}{delta}")

    n = len(COMPLETED_RESULTS)
    print(f"\n  {'═' * 100}")
    print(f"  RESULTS SUMMARY (46 matches)")
    print(f"  {'═' * 100}")
    for ver, label in [("v1", "V1 (Poisson MC)"), ("v3", "V3 (Adaptive)"),
                       ("v4", "V4 (Calibrated)")]:
        miss = n - exacts[ver] - outcomes_ok[ver]
        print(f"  {label:<22}: {totals[ver]:>3} pts │ "
              f"{exacts[ver]:>2} exact ({exacts[ver]*3:>2}p)  "
              f"{outcomes_ok[ver]:>2} outcome ({outcomes_ok[ver]:>2}p)  "
              f"{miss:>2} miss │ "
              f"{totals[ver]/n:.2f} pts/match  "
              f"outcome_acc={100*(exacts[ver]+outcomes_ok[ver])/n:.0f}%")

    print(f"\n  V4 Score Diversity:")
    for score, count in sorted(v4_scores.items(), key=lambda x: -x[1]):
        bar = "█" * count
        print(f"    {score:>4}: {count:>2} {bar}")

    print(f"\n  Actual Score Distribution:")
    for score, count in sorted(actual_scores.items(), key=lambda x: -x[1]):
        bar = "█" * count
        print(f"    {score:>4}: {count:>2} {bar}")


if __name__ == "__main__":
    run()
