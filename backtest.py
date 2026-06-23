#!/usr/bin/env python3
"""
Backtesting module: runs the prediction model against already-played matches
to measure model accuracy and calibrate confidence in forward predictions.
"""
from data.tournament import COMPLETED_RESULTS
from models.monte_carlo import simulate_match, optimal_prediction
from models.stochastic import optimal_bet_dc
from models.team_strength import compute_team_xg


def backtest_matchday2():
    """
    Backtest against matchday 2 results.
    We simulate as if only matchday 1 data is available.
    """
    md1_results = [(h, a, sh, sa, md, d) for h, a, sh, sa, md, d
                   in COMPLETED_RESULTS if md == 1]
    md2_results = [(h, a, sh, sa, md, d) for h, a, sh, sa, md, d
                   in COMPLETED_RESULTS if md == 2]

    print("=" * 72)
    print("  BACKTEST: Model vs Matchday 2 Actual Results")
    print("=" * 72)

    total_points_mc = 0
    total_points_dc = 0
    exact_mc = 0
    exact_dc = 0
    outcome_mc = 0
    outcome_dc = 0
    n_matches = len(md2_results)

    for home, away, actual_h, actual_a, _, date in md2_results:
        mc_sim = simulate_match(home, away, 2)
        mc_opt = optimal_prediction(mc_sim)

        xg_a, _ = compute_team_xg(home, away, 2)
        xg_b, _ = compute_team_xg(away, home, 2)
        dc_opt = optimal_bet_dc(xg_a, xg_b)

        mc_pred = mc_opt["predicted_score"]
        dc_pred = dc_opt["predicted_score"]

        # Score MC prediction
        mc_pts = 0
        if mc_pred[0] == actual_h and mc_pred[1] == actual_a:
            mc_pts = 3
            exact_mc += 1
        elif ((mc_pred[0] > mc_pred[1] and actual_h > actual_a) or
              (mc_pred[0] == mc_pred[1] and actual_h == actual_a) or
              (mc_pred[0] < mc_pred[1] and actual_h < actual_a)):
            mc_pts = 1
            outcome_mc += 1

        # Score DC prediction
        dc_pts = 0
        if dc_pred[0] == actual_h and dc_pred[1] == actual_a:
            dc_pts = 3
            exact_dc += 1
        elif ((dc_pred[0] > dc_pred[1] and actual_h > actual_a) or
              (dc_pred[0] == dc_pred[1] and actual_h == actual_a) or
              (dc_pred[0] < dc_pred[1] and actual_h < actual_a)):
            dc_pts = 1
            outcome_dc += 1

        total_points_mc += mc_pts
        total_points_dc += dc_pts

        marker_mc = "EXACT" if mc_pts == 3 else ("OK" if mc_pts == 1 else "MISS")
        marker_dc = "EXACT" if dc_pts == 3 else ("OK" if dc_pts == 1 else "MISS")

        print(f"  {home:>25} {actual_h}-{actual_a} {away:<25} "
              f"MC:{mc_pred[0]}-{mc_pred[1]}[{marker_mc}] "
              f"DC:{dc_pred[0]}-{dc_pred[1]}[{marker_dc}]")

    print(f"\n  {'─' * 60}")
    print(f"  Monte Carlo:  {total_points_mc} pts "
          f"({exact_mc} exact, {outcome_mc} outcome, "
          f"{n_matches - exact_mc - outcome_mc} miss) "
          f"from {n_matches} matches")
    print(f"  Dixon-Coles:  {total_points_dc} pts "
          f"({exact_dc} exact, {outcome_dc} outcome, "
          f"{n_matches - exact_dc - outcome_dc} miss) "
          f"from {n_matches} matches")
    print(f"  MC pts/match: {total_points_mc/n_matches:.2f}")
    print(f"  DC pts/match: {total_points_dc/n_matches:.2f}")


if __name__ == "__main__":
    backtest_matchday2()
