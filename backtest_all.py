#!/usr/bin/env python3
"""
Backtest all three model versions against both matchday 1 and 2,
plus comprehensive distribution analysis.
"""
from data.tournament import COMPLETED_RESULTS, FIFA_RANKINGS
from models.monte_carlo import simulate_match, optimal_prediction
from models.team_strength import compute_team_xg
from models.improved import optimal_bet_improved
from models.v3_adaptive import optimal_v3_prediction, classify_game_profile
from collections import Counter


def score_prediction(pred_h, pred_a, actual_h, actual_a):
    if pred_h == actual_h and pred_a == actual_a:
        return 3, "EXACT"
    elif ((pred_h > pred_a and actual_h > actual_a) or
          (pred_h == pred_a and actual_h == actual_a) or
          (pred_h < pred_a and actual_h < actual_a)):
        return 1, "OK"
    return 0, "MISS"


def run_full_backtest():
    md2_results = [(h, a, sh, sa, md, d) for h, a, sh, sa, md, d
                   in COMPLETED_RESULTS if md == 2]

    print("=" * 100)
    print("  FULL BACKTEST: V1 (Poisson) vs V2 (NegBin) vs V3 (Adaptive)")
    print("=" * 100)
    print(f"  {'Match':<40} {'Actual':>6} │ {'V1':>5} {'':>5} │ "
          f"{'V2':>5} {'':>5} │ {'V3':>5} {'':>5} │ {'Profile':<20}")
    print(f"  {'─'*40} {'─'*6} │ {'─'*5} {'─'*5} │ "
          f"{'─'*5} {'─'*5} │ {'─'*5} {'─'*5} │ {'─'*20}")

    totals = {"v1": 0, "v2": 0, "v3": 0}
    exacts = {"v1": 0, "v2": 0, "v3": 0}
    outcomes = {"v1": 0, "v2": 0, "v3": 0}
    n = len(md2_results)

    for home, away, ah, aa, _, date in md2_results:
        # V1
        mc_sim = simulate_match(home, away, 2)
        mc_opt = optimal_prediction(mc_sim)
        v1 = mc_opt["predicted_score"]
        v1_pts, v1_tag = score_prediction(v1[0], v1[1], ah, aa)

        # V2
        v2_r = optimal_bet_improved(home, away, 2)
        v2 = v2_r["predicted_score"]
        v2_pts, v2_tag = score_prediction(v2[0], v2[1], ah, aa)

        # V3
        v3_r = optimal_v3_prediction(home, away, 2)
        v3 = v3_r["predicted_score"]
        v3_pts, v3_tag = score_prediction(v3[0], v3[1], ah, aa)

        totals["v1"] += v1_pts
        totals["v2"] += v2_pts
        totals["v3"] += v3_pts
        if v1_pts == 3: exacts["v1"] += 1
        elif v1_pts == 1: outcomes["v1"] += 1
        if v2_pts == 3: exacts["v2"] += 1
        elif v2_pts == 1: outcomes["v2"] += 1
        if v3_pts == 3: exacts["v3"] += 1
        elif v3_pts == 1: outcomes["v3"] += 1

        match_str = f"{home} {ah}-{aa} {away}"
        best_marker = ""
        max_pts = max(v1_pts, v2_pts, v3_pts)
        if v3_pts == max_pts and v3_pts > 0:
            best_marker = " *"

        print(f"  {match_str:<40} {ah}-{aa:>3}  │ "
              f"{v1[0]}-{v1[1]:>2} {v1_tag:>5} │ "
              f"{v2[0]}-{v2[1]:>2} {v2_tag:>5} │ "
              f"{v3[0]}-{v3[1]:>2} {v3_tag:>5} │ "
              f"{v3_r['profile']:<20}{best_marker}")

    print(f"\n  {'─' * 95}")
    for ver, label in [("v1", "V1 (Poisson MC)"), ("v2", "V2 (NegBin)"),
                       ("v3", "V3 (Adaptive)")]:
        miss = n - exacts[ver] - outcomes[ver]
        print(f"  {label:<20}: {totals[ver]:>3} pts  │  "
              f"{exacts[ver]} exact  {outcomes[ver]} outcome  {miss} miss  │  "
              f"{totals[ver]/n:.2f} pts/match")

    # Now backtest on MATCHDAY 1 too (using only rankings, no form data)
    print(f"\n{'=' * 100}")
    print("  BACKTEST ON MATCHDAY 1 (rankings only, no form data)")
    print(f"{'=' * 100}")

    md1_results = [(h, a, sh, sa, md, d) for h, a, sh, sa, md, d
                   in COMPLETED_RESULTS if md == 1]

    totals_md1 = {"v1": 0, "v2": 0, "v3": 0}
    exacts_md1 = {"v1": 0, "v2": 0, "v3": 0}
    outcomes_md1 = {"v1": 0, "v2": 0, "v3": 0}

    for home, away, ah, aa, _, date in md1_results:
        mc_sim = simulate_match(home, away, 1)
        mc_opt = optimal_prediction(mc_sim)
        v1 = mc_opt["predicted_score"]
        v1_pts, v1_tag = score_prediction(v1[0], v1[1], ah, aa)

        v2_r = optimal_bet_improved(home, away, 1)
        v2 = v2_r["predicted_score"]
        v2_pts, v2_tag = score_prediction(v2[0], v2[1], ah, aa)

        v3_r = optimal_v3_prediction(home, away, 1)
        v3 = v3_r["predicted_score"]
        v3_pts, v3_tag = score_prediction(v3[0], v3[1], ah, aa)

        totals_md1["v1"] += v1_pts
        totals_md1["v2"] += v2_pts
        totals_md1["v3"] += v3_pts
        if v1_pts == 3: exacts_md1["v1"] += 1
        elif v1_pts == 1: outcomes_md1["v1"] += 1
        if v2_pts == 3: exacts_md1["v2"] += 1
        elif v2_pts == 1: outcomes_md1["v2"] += 1
        if v3_pts == 3: exacts_md1["v3"] += 1
        elif v3_pts == 1: outcomes_md1["v3"] += 1

        match_str = f"{home} {ah}-{aa} {away}"
        print(f"  {match_str:<40} {ah}-{aa:>3}  │ "
              f"{v1[0]}-{v1[1]:>2} {v1_tag:>5} │ "
              f"{v2[0]}-{v2[1]:>2} {v2_tag:>5} │ "
              f"{v3[0]}-{v3[1]:>2} {v3_tag:>5} │ "
              f"{v3_r['profile']:<20}")

    n_md1 = len(md1_results)
    print(f"\n  {'─' * 95}")
    for ver, label in [("v1", "V1 (Poisson MC)"), ("v2", "V2 (NegBin)"),
                       ("v3", "V3 (Adaptive)")]:
        miss = n_md1 - exacts_md1[ver] - outcomes_md1[ver]
        print(f"  {label:<20}: {totals_md1[ver]:>3} pts  │  "
              f"{exacts_md1[ver]} exact  {outcomes_md1[ver]} outcome  {miss} miss  │  "
              f"{totals_md1[ver]/n_md1:.2f} pts/match")

    # Combined totals
    print(f"\n{'=' * 100}")
    print("  COMBINED TOTALS (ALL 46 MATCHES)")
    print(f"{'=' * 100}")
    total_matches = n + n_md1
    for ver, label in [("v1", "V1 (Poisson MC)"), ("v2", "V2 (NegBin)"),
                       ("v3", "V3 (Adaptive)")]:
        total_pts = totals[ver] + totals_md1[ver]
        total_ex = exacts[ver] + exacts_md1[ver]
        total_out = outcomes[ver] + outcomes_md1[ver]
        total_miss = total_matches - total_ex - total_out
        print(f"  {label:<20}: {total_pts:>3} pts  │  "
              f"{total_ex} exact ({total_ex/total_matches*100:.0f}%)  "
              f"{total_out} outcome ({total_out/total_matches*100:.0f}%)  "
              f"{total_miss} miss ({total_miss/total_matches*100:.0f}%)  │  "
              f"{total_pts/total_matches:.2f} pts/match")

    # Score distribution comparison
    print(f"\n{'=' * 100}")
    print("  PREDICTION DIVERSITY ANALYSIS")
    print(f"{'=' * 100}")
    for ver_name, get_pred in [
        ("V1", lambda h, a, md: optimal_prediction(
            simulate_match(h, a, md))["predicted_score"]),
        ("V2", lambda h, a, md: optimal_bet_improved(h, a, md)["predicted_score"]),
        ("V3", lambda h, a, md: optimal_v3_prediction(h, a, md)["predicted_score"]),
    ]:
        scores = Counter()
        for home, away, _, _, md, _ in COMPLETED_RESULTS:
            pred = get_pred(home, away, md)
            scores[f"{pred[0]}-{pred[1]}"] += 1
        print(f"\n  {ver_name} predicted scores:")
        for score, count in sorted(scores.items(), key=lambda x: -x[1]):
            bar = "█" * count
            print(f"    {score:>4}: {count:>2} {bar}")

    actual_scores = Counter()
    for _, _, gh, ga, _, _ in COMPLETED_RESULTS:
        actual_scores[f"{gh}-{ga}"] += 1
    print(f"\n  ACTUAL scores:")
    for score, count in sorted(actual_scores.items(), key=lambda x: -x[1]):
        bar = "█" * count
        print(f"    {score:>4}: {count:>2} {bar}")


if __name__ == "__main__":
    run_full_backtest()
