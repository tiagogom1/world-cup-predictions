#!/usr/bin/env python3
"""
Backtest the improved model against matchday 2 results and compare to v1.
"""
from data.tournament import COMPLETED_RESULTS
from models.improved import optimal_bet_improved
from models.monte_carlo import simulate_match, optimal_prediction
from models.team_strength import compute_team_xg


def score_prediction(pred_h, pred_a, actual_h, actual_a):
    """Score a prediction: 3 for exact, 1 for outcome, 0 for miss."""
    if pred_h == actual_h and pred_a == actual_a:
        return 3, "EXACT"
    elif ((pred_h > pred_a and actual_h > actual_a) or
          (pred_h == pred_a and actual_h == actual_a) or
          (pred_h < pred_a and actual_h < actual_a)):
        return 1, "OK"
    return 0, "MISS"


def run_backtest():
    md2_results = [(h, a, sh, sa, md, d) for h, a, sh, sa, md, d
                   in COMPLETED_RESULTS if md == 2]

    print("=" * 90)
    print("  BACKTEST COMPARISON: Original Model vs Improved Model (Matchday 2)")
    print("=" * 90)
    print(f"  {'Match':<45} {'Actual':>6} {'V1':>6} {'V1':>6} {'V2':>6} {'V2':>6}")
    print(f"  {'':<45} {'':>6} {'Pred':>6} {'Pts':>6} {'Pred':>6} {'Pts':>6}")
    print(f"  {'─'*45} {'─'*6} {'─'*6} {'─'*6} {'─'*6} {'─'*6}")

    v1_total = 0
    v2_total = 0
    v1_exact = 0
    v2_exact = 0
    v1_outcome = 0
    v2_outcome = 0
    n = len(md2_results)

    for home, away, actual_h, actual_a, _, date in md2_results:
        # V1: Original Monte Carlo
        mc_sim = simulate_match(home, away, 2)
        mc_opt = optimal_prediction(mc_sim)
        v1_pred = mc_opt["predicted_score"]
        v1_pts, v1_tag = score_prediction(v1_pred[0], v1_pred[1], actual_h, actual_a)

        # V2: Improved model
        v2_result = optimal_bet_improved(home, away, 2)
        v2_pred = v2_result["predicted_score"]
        v2_pts, v2_tag = score_prediction(v2_pred[0], v2_pred[1], actual_h, actual_a)

        v1_total += v1_pts
        v2_total += v2_pts
        if v1_pts == 3: v1_exact += 1
        elif v1_pts == 1: v1_outcome += 1
        if v2_pts == 3: v2_exact += 1
        elif v2_pts == 1: v2_outcome += 1

        match_str = f"{home} {actual_h}-{actual_a} {away}"
        v1_str = f"{v1_pred[0]}-{v1_pred[1]}"
        v2_str = f"{v2_pred[0]}-{v2_pred[1]}"

        # Highlight improvements
        delta = ""
        if v2_pts > v1_pts:
            delta = " <<<"
        elif v2_pts < v1_pts:
            delta = " >>>"

        print(f"  {match_str:<45} {'':>6} {v1_str:>6} {v1_tag:>6} "
              f"{v2_str:>6} {v2_tag:>6}{delta}")

    print(f"\n  {'─' * 80}")
    print(f"  ORIGINAL (V1):  {v1_total} pts  "
          f"({v1_exact} exact, {v1_outcome} outcome, "
          f"{n - v1_exact - v1_outcome} miss)  "
          f"| {v1_total/n:.2f} pts/match")
    print(f"  IMPROVED (V2):  {v2_total} pts  "
          f"({v2_exact} exact, {v2_outcome} outcome, "
          f"{n - v2_exact - v2_outcome} miss)  "
          f"| {v2_total/n:.2f} pts/match")
    improvement = v2_total - v1_total
    print(f"\n  DELTA: {'+' if improvement >= 0 else ''}{improvement} pts "
          f"({'IMPROVED' if improvement > 0 else 'SAME' if improvement == 0 else 'WORSE'})")

    # Detailed analysis of where V2 differs
    print(f"\n{'=' * 90}")
    print("  V2 SCORE DISTRIBUTION vs ACTUAL")
    print(f"{'=' * 90}")

    from collections import Counter
    v2_scores = Counter()
    actual_scores = Counter()
    for home, away, actual_h, actual_a, _, _ in md2_results:
        v2_result = optimal_bet_improved(home, away, 2)
        v2_pred = v2_result["predicted_score"]
        v2_scores[f"{v2_pred[0]}-{v2_pred[1]}"] += 1
        actual_scores[f"{actual_h}-{actual_a}"] += 1

    print(f"\n  V2 Predicted distribution:")
    for score, count in sorted(v2_scores.items(), key=lambda x: -x[1]):
        print(f"    {score}: {count} times")

    print(f"\n  Actual distribution:")
    for score, count in sorted(actual_scores.items(), key=lambda x: -x[1]):
        print(f"    {score}: {count} times")


if __name__ == "__main__":
    run_backtest()
