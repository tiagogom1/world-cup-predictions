#!/usr/bin/env python3
"""
World Cup 2026 Group Stage Score Predictor
==========================================
Multi-model ensemble combining:
  1. Monte Carlo simulation (100K iterations, Poisson goals)
  2. Dixon-Coles stochastic model (corrected for low-score correlation)
  3. Fitness/travel impact analysis (jet lag, altitude, congestion, climate)

Scoring optimization: 3pts exact score, 1pt correct outcome (W/D/L).
"""
import sys
import json
from datetime import datetime

from data.tournament import REMAINING_MATCHES, FIFA_RANKINGS, COMPLETED_RESULTS
from models.team_strength import compute_team_xg, compute_tournament_form
from models.monte_carlo import simulate_match, optimal_prediction
from models.stochastic import optimal_bet_dc, build_score_matrix_dc
from models.fitness_travel import full_fitness_assessment


def ensemble_prediction(team_a: str, team_b: str, matchday: int) -> dict:
    """
    Combine Monte Carlo + Dixon-Coles + fitness models into final prediction.
    """
    # ── Model 1: Monte Carlo simulation ──
    mc_result = simulate_match(team_a, team_b, matchday)
    mc_optimal = optimal_prediction(mc_result)

    # ── Model 2: Dixon-Coles stochastic ──
    xg_a = mc_result["xg_a"]
    xg_b = mc_result["xg_b"]
    dc_result = optimal_bet_dc(xg_a, xg_b)

    # ── Model 3: Fitness assessment ──
    fitness_a = full_fitness_assessment(team_a, matchday)
    fitness_b = full_fitness_assessment(team_b, matchday)

    # Apply fitness adjustments to xG
    adj_xg_a = xg_a * fitness_a["combined_fitness"]
    adj_xg_b = xg_b * fitness_b["combined_fitness"]

    # Run Dixon-Coles with fitness-adjusted xG
    dc_fitness = optimal_bet_dc(adj_xg_a, adj_xg_b)

    # ── Ensemble: weighted combination ──
    # Weight: MC=0.35, DC=0.35, DC+Fitness=0.30
    candidates = {}

    for model_name, result, weight in [
        ("Monte Carlo", mc_optimal, 0.35),
        ("Dixon-Coles", dc_result, 0.35),
        ("DC+Fitness", dc_fitness, 0.30),
    ]:
        score = result["predicted_score"]
        key = f"{score[0]}-{score[1]}"
        if key not in candidates:
            candidates[key] = {
                "score": score,
                "weighted_ev": 0,
                "models_agreeing": [],
                "p_exact_avg": 0,
            }
        candidates[key]["weighted_ev"] += weight * result["expected_points"]
        candidates[key]["models_agreeing"].append(model_name)
        candidates[key]["p_exact_avg"] += weight * result["p_exact"]

    # Find the best ensemble score
    best_key = max(candidates, key=lambda k: candidates[k]["weighted_ev"])
    best = candidates[best_key]

    # Calculate consensus level
    all_agree = len(best["models_agreeing"]) == 3
    majority = len(best["models_agreeing"]) >= 2

    return {
        "team_a": team_a,
        "team_b": team_b,
        "matchday": matchday,
        "xg_a": round(xg_a, 2),
        "xg_b": round(xg_b, 2),
        "adj_xg_a": round(adj_xg_a, 2),
        "adj_xg_b": round(adj_xg_b, 2),
        "predicted_score": best["score"],
        "ensemble_ev": round(best["weighted_ev"], 4),
        "p_exact": round(best["p_exact_avg"], 4),
        "consensus": "STRONG" if all_agree else ("MAJORITY" if majority else "SPLIT"),
        "models_agreeing": best["models_agreeing"],
        "mc_prediction": mc_optimal["predicted_score"],
        "mc_ev": round(mc_optimal["expected_points"], 4),
        "dc_prediction": dc_result["predicted_score"],
        "dc_ev": round(dc_result["expected_points"], 4),
        "dc_fitness_prediction": dc_fitness["predicted_score"],
        "dc_fitness_ev": round(dc_fitness["expected_points"], 4),
        "mc_top5": mc_optimal["top_alternatives"][:5],
        "dc_top5": dc_result["top_alternatives"][:5],
        "outcome_probs": {
            "team_a_win": round(mc_result["p_team_a_win"], 3),
            "draw": round(mc_result["p_draw"], 3),
            "team_b_win": round(mc_result["p_team_b_win"], 3),
        },
        "fitness_a": fitness_a,
        "fitness_b": fitness_b,
        "form_a": compute_tournament_form(team_a),
        "form_b": compute_tournament_form(team_b),
    }


def format_prediction(pred: dict) -> str:
    """Format a single match prediction for display."""
    ta, tb = pred["team_a"], pred["team_b"]
    sa, sb = pred["predicted_score"]
    group = ""

    # Determine favorite
    pa = pred["outcome_probs"]["team_a_win"]
    pd = pred["outcome_probs"]["draw"]
    pb = pred["outcome_probs"]["team_b_win"]

    lines = []
    lines.append(f"  {ta} vs {tb}")
    lines.append(f"  ┌─ PREDICTION: {ta} {sa} - {sb} {tb}")
    lines.append(f"  │  Expected Points: {pred['ensemble_ev']:.3f}  |  "
                 f"P(exact): {pred['p_exact']*100:.1f}%  |  "
                 f"Consensus: {pred['consensus']}")
    lines.append(f"  │  Outcome: W {pa*100:.0f}% | D {pd*100:.0f}% | L {pb*100:.0f}%")
    lines.append(f"  │  xG: {pred['xg_a']:.2f} vs {pred['xg_b']:.2f}  "
                 f"(adj: {pred['adj_xg_a']:.2f} vs {pred['adj_xg_b']:.2f})")

    # Model breakdown
    mc = pred["mc_prediction"]
    dc = pred["dc_prediction"]
    dcf = pred["dc_fitness_prediction"]
    lines.append(f"  │  Models: MC={mc[0]}-{mc[1]}  DC={dc[0]}-{dc[1]}  "
                 f"DC+Fit={dcf[0]}-{dcf[1]}")

    # Form summary
    fa, fb = pred["form_a"], pred["form_b"]
    if fa["matches"] > 0:
        lines.append(f"  │  Form: {ta}: {fa['points']}pts "
                     f"({fa['goals_scored']}GF-{fa['goals_conceded']}GA) | "
                     f"{tb}: {fb['points']}pts "
                     f"({fb['goals_scored']}GF-{fb['goals_conceded']}GA)")

    lines.append(f"  └─────────────────────────────────")
    return "\n".join(lines)


def run_all_predictions():
    """Run predictions for all remaining matches."""
    print("=" * 72)
    print("  WORLD CUP 2026 - GROUP STAGE SCORE PREDICTIONS")
    print(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("  Models: Monte Carlo (100K) + Dixon-Coles + Fitness/Travel")
    print("  Scoring: 3pts exact score | 1pt correct outcome")
    print("=" * 72)

    predictions = []
    current_date = ""

    for match in REMAINING_MATCHES:
        team_a, team_b, matchday, date, group = match

        if date != current_date:
            current_date = date
            print(f"\n{'─' * 72}")
            print(f"  📅 {date} | Matchday {matchday} | Group {group}")
            print(f"{'─' * 72}")

        pred = ensemble_prediction(team_a, team_b, matchday)
        pred["group"] = group
        pred["date"] = date
        predictions.append(pred)
        print(format_prediction(pred))
        print()

    # Summary table
    print("\n" + "=" * 72)
    print("  QUICK REFERENCE: ALL PREDICTIONS")
    print("=" * 72)
    print(f"  {'Date':<12} {'Grp':<4} {'Match':<40} {'Score':<8} {'EV':<8} {'Conf'}")
    print(f"  {'─'*12} {'─'*4} {'─'*40} {'─'*8} {'─'*8} {'─'*8}")

    total_ev = 0
    for p in predictions:
        sa, sb = p["predicted_score"]
        match_str = f"{p['team_a']} vs {p['team_b']}"
        score_str = f"{sa}-{sb}"
        ev_str = f"{p['ensemble_ev']:.3f}"
        print(f"  {p['date']:<12} {p['group']:<4} {match_str:<40} "
              f"{score_str:<8} {ev_str:<8} {p['consensus']}")
        total_ev += p["ensemble_ev"]

    print(f"\n  Total Expected Points: {total_ev:.2f} "
          f"(across {len(predictions)} matches)")
    print(f"  Average EV per match: {total_ev/len(predictions):.3f}")

    # Save to JSON for further analysis
    output = []
    for p in predictions:
        clean = {
            "date": p["date"],
            "group": p["group"],
            "team_a": p["team_a"],
            "team_b": p["team_b"],
            "predicted_score_a": p["predicted_score"][0],
            "predicted_score_b": p["predicted_score"][1],
            "ensemble_ev": p["ensemble_ev"],
            "p_exact": p["p_exact"],
            "consensus": p["consensus"],
            "xg_a": p["xg_a"],
            "xg_b": p["xg_b"],
            "outcome_probs": p["outcome_probs"],
        }
        output.append(clean)

    with open("predictions.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Detailed predictions saved to predictions.json")

    return predictions


if __name__ == "__main__":
    run_all_predictions()
