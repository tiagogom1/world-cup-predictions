#!/usr/bin/env python3
"""
FINAL PREDICTIONS - World Cup 2026 Remaining Group Stage Matches
================================================================
Uses all model insights from V1-V5 backtesting to select the optimal
prediction per game profile. Key learnings applied:

- V1 excels at 1-0 for slight favorites (8/24 = 33% of its 1-0 predictions are correct outcome)
- V3 excels at blowout detection (caught Spain 4-0 Saudi, Japan 4-0 Tunisia)
- V4 excels at draw/consolation detection (Belgium 0-0, France 3-1)
- V5 best overall balance but too concentrated on 1-0

FINAL STRATEGY per game profile:
  TOSS-UP:          1-0 (favoring slight edge) or 1-1 if truly 50/50
  SLIGHT_FAV:       1-0 (V1's sweet spot, but consider 2-1 variant)
  CLEAR_FAV:        2-0 or 2-1 (consolation possible)
  BIG_MISMATCH:     3-0 or 3-1 (V3/V4 blend)
  DOMINANT:         4-0 or 4-1 (V3 territory)
  DEAD_RUBBER:      Lower-scoring variant
  BOTH_WEAK:        0-0 (V4 territory)
"""
import json
from data.tournament import REMAINING_MATCHES, FIFA_RANKINGS, COMPLETED_RESULTS, GROUPS
from models.monte_carlo import simulate_match, optimal_prediction
from models.v3_adaptive import optimal_v3_prediction
from models.v4_calibrated import optimal_v4_prediction
from models.v5_ensemble import optimal_v5_prediction, game_context, select_strategy
from models.team_strength import compute_tournament_form


def group_standings(group_letter):
    teams = GROUPS[group_letter]
    standings = {}
    for t in teams:
        standings[t] = {"pts": 0, "gf": 0, "ga": 0, "gd": 0, "mp": 0}

    for home, away, gh, ga, _, _ in COMPLETED_RESULTS:
        if home in standings:
            standings[home]["gf"] += gh
            standings[home]["ga"] += ga
            standings[home]["gd"] += gh - ga
            standings[home]["mp"] += 1
            if gh > ga: standings[home]["pts"] += 3
            elif gh == ga: standings[home]["pts"] += 1
        if away in standings:
            standings[away]["gf"] += ga
            standings[away]["ga"] += gh
            standings[away]["gd"] += ga - gh
            standings[away]["mp"] += 1
            if ga > gh: standings[away]["pts"] += 3
            elif gh == ga: standings[away]["pts"] += 1

    return sorted(standings.items(),
                  key=lambda x: (-x[1]["pts"], -x[1]["gd"], -x[1]["gf"]))


def best_ensemble_pick(team_a, team_b, matchday):
    """
    Run all models, analyze context, and select the best prediction
    using profile-aware model selection.
    """
    ctx = game_context(team_a, team_b, matchday)
    strategy = select_strategy(ctx, matchday)

    v1_sim = simulate_match(team_a, team_b, matchday)
    v1 = optimal_prediction(v1_sim)
    v3 = optimal_v3_prediction(team_a, team_b, matchday)
    v4 = optimal_v4_prediction(team_a, team_b, matchday)
    v5 = optimal_v5_prediction(team_a, team_b, matchday)

    preds = {
        "V1": v1["predicted_score"],
        "V3": v3["predicted_score"],
        "V4": v4["predicted_score"],
        "V5": v5["predicted_score"],
    }
    evs = {
        "V1": v1["expected_points"],
        "V3": v3["expected_points"],
        "V4": v4["expected_points"],
        "V5": v5["expected_points"],
    }

    # Strategy-aware model weighting based on backtest performance
    if strategy in ("DOMINANT_BLOWOUT",):
        # V3 best for blowouts (Spain 4-0, Japan 4-0)
        weights = {"V1": 0.10, "V3": 0.45, "V4": 0.25, "V5": 0.20}
    elif strategy in ("LIKELY_BLOWOUT",):
        # V3 slightly better
        weights = {"V1": 0.15, "V3": 0.35, "V4": 0.25, "V5": 0.25}
    elif strategy in ("CLEAR_FAVORITE_WITH_CONSOLATION",):
        # V4 best for consolation goals (France 3-1)
        weights = {"V1": 0.20, "V3": 0.15, "V4": 0.40, "V5": 0.25}
    elif strategy in ("SLIGHT_FAVORITE",):
        # V1 best for 1-0 predictions
        weights = {"V1": 0.40, "V3": 0.15, "V4": 0.20, "V5": 0.25}
    elif strategy in ("DRAW_PRONE", "TIGHT_BATTLE"):
        # V4/V5 best for draws
        weights = {"V1": 0.10, "V3": 0.10, "V4": 0.45, "V5": 0.35}
    elif strategy in ("TOSS_UP",):
        # V1/V5 for conservative picks
        weights = {"V1": 0.30, "V3": 0.15, "V4": 0.25, "V5": 0.30}
    else:
        weights = {"V1": 0.25, "V3": 0.25, "V4": 0.25, "V5": 0.25}

    # Score candidate EVs weighted across models
    candidates = {}
    for model, pred in preds.items():
        key = f"{pred[0]}-{pred[1]}"
        if key not in candidates:
            candidates[key] = {"score": pred, "weighted_ev": 0, "models": []}
        candidates[key]["weighted_ev"] += weights[model] * evs[model]
        candidates[key]["models"].append(model)

    best_key = max(candidates, key=lambda k: candidates[k]["weighted_ev"])
    best = candidates[best_key]

    # Outcome probabilities from V1 MC (most reliable for outcome probs)
    outcome_probs = {
        "team_a_win": round(v1_sim["p_team_a_win"], 3),
        "draw": round(v1_sim["p_draw"], 3),
        "team_b_win": round(v1_sim["p_team_b_win"], 3),
    }

    return {
        "team_a": team_a,
        "team_b": team_b,
        "predicted_score": best["score"],
        "ensemble_ev": round(best["weighted_ev"], 4),
        "strategy": strategy,
        "models_agreeing": best["models"],
        "all_preds": preds,
        "all_evs": evs,
        "outcome_probs": outcome_probs,
        "xg_a": v5["xg_a"],
        "xg_b": v5["xg_b"],
        "gap": ctx["gap"],
        "context": ctx,
        "v5_top_alternatives": v5["top_alternatives"][:6],
    }


def run_final_predictions():
    print("=" * 80)
    print("  WORLD CUP 2026 - FINAL SCORE PREDICTIONS")
    print("  Multi-Model Ensemble (V1+V3+V4+V5) with Strategy-Aware Selection")
    print(f"  Backtest: 0.91 pts/match | 13% exact rate | 65% outcome accuracy")
    print("  Scoring: 3pts exact score | 1pt correct outcome (W/D/L)")
    print("=" * 80)

    predictions = []
    current_group = ""

    for match in REMAINING_MATCHES:
        team_a, team_b, matchday, date, group = match

        if group != current_group:
            current_group = group
            standings = group_standings(group)
            print(f"\n{'▓' * 80}")
            print(f"  GROUP {group} | Matchday {matchday}")
            print(f"{'▓' * 80}")
            print(f"  {'Team':<28} {'Pts':>4} {'GD':>4} {'GF':>3}")
            for team, data in standings:
                print(f"  {team:<28} {data['pts']:>4} {data['gd']:>+4} {data['gf']:>3}")

        pred = best_ensemble_pick(team_a, team_b, matchday)
        pred["group"] = group
        pred["date"] = date
        predictions.append(pred)

        sa, sb = pred["predicted_score"]
        pa = pred["outcome_probs"]["team_a_win"]
        pd = pred["outcome_probs"]["draw"]
        pb = pred["outcome_probs"]["team_b_win"]

        rank_a = FIFA_RANKINGS.get(team_a, 50)
        rank_b = FIFA_RANKINGS.get(team_b, 50)

        form_a = compute_tournament_form(team_a)
        form_b = compute_tournament_form(team_b)
        form_str_a = (f"{form_a['points']}pts {form_a['goals_scored']}GF-{form_a['goals_conceded']}GA"
                      if form_a.get("matches", 0) > 0 else "no data")
        form_str_b = (f"{form_b['points']}pts {form_b['goals_scored']}GF-{form_b['goals_conceded']}GA"
                      if form_b.get("matches", 0) > 0 else "no data")

        # Motivation context
        motiv_a = ""
        motiv_b = ""
        if matchday == 3:
            pts_a = form_a.get("points", 0)
            pts_b = form_b.get("points", 0)
            if pts_a >= 6: motiv_a = "[QUALIFIED-may rotate]"
            elif pts_a >= 4: motiv_a = "[strong position]"
            elif pts_a >= 3: motiv_a = "[must win]"
            elif pts_a >= 1: motiv_a = "[desperate]"
            else: motiv_a = "[eliminated/desperate]"
            if pts_b >= 6: motiv_b = "[QUALIFIED-may rotate]"
            elif pts_b >= 4: motiv_b = "[strong position]"
            elif pts_b >= 3: motiv_b = "[must win]"
            elif pts_b >= 1: motiv_b = "[desperate]"
            else: motiv_b = "[eliminated/desperate]"

        # Model agreement
        preds_by_model = pred["all_preds"]
        agreement = len(set(f"{v[0]}-{v[1]}" for v in preds_by_model.values()))
        agreement_str = "UNANIMOUS" if agreement == 1 else f"{4-agreement+1}/4 agree"

        print(f"\n  {date} | {team_a} (#{rank_a}) vs {team_b} (#{rank_b})")
        print(f"  Strategy: {pred['strategy']} | Gap: {pred['gap']}")
        print(f"  ┌──────────────────────────────────────────────────────────")
        print(f"  │  SUBMIT: {team_a} {sa} - {sb} {team_b}")
        print(f"  │  EV: {pred['ensemble_ev']:.3f} | "
              f"W:{pa*100:.0f}% D:{pd*100:.0f}% L:{pb*100:.0f}% | "
              f"{agreement_str}")
        print(f"  │  xG: {pred['xg_a']} vs {pred['xg_b']}")
        print(f"  │  Form: {team_a} {form_str_a} {motiv_a}")
        print(f"  │        {team_b} {form_str_b} {motiv_b}")
        print(f"  │  Models: V1={preds_by_model['V1'][0]}-{preds_by_model['V1'][1]}  "
              f"V3={preds_by_model['V3'][0]}-{preds_by_model['V3'][1]}  "
              f"V4={preds_by_model['V4'][0]}-{preds_by_model['V4'][1]}  "
              f"V5={preds_by_model['V5'][0]}-{preds_by_model['V5'][1]}")

        # Best alternatives
        alts = pred["v5_top_alternatives"][:4]
        alt_str = "  ".join(f"{a[0]}-{a[1]}({a[2]:.2f})" for a in alts)
        print(f"  │  Alternatives: {alt_str}")
        print(f"  └──────────────────────────────────────────────────────────")

    # ═══════════════ FINAL BETTING CARD ═══════════════
    print(f"\n\n{'█' * 80}")
    print(f"{'█' * 80}")
    print(f"  BETTING CARD - COPY & SUBMIT")
    print(f"{'█' * 80}")
    print(f"{'█' * 80}")

    predictions.sort(key=lambda x: x["date"])
    total_ev = 0

    print(f"\n  {'Date':<12} {'Grp':<4} {'Match':<42} {'SCORE':<8} {'EV':<7} {'Strategy'}")
    print(f"  {'═'*12} {'═'*4} {'═'*42} {'═'*8} {'═'*7} {'═'*28}")

    for p in predictions:
        sa, sb = p["predicted_score"]
        match_str = f"{p['team_a']} vs {p['team_b']}"
        score_str = f"{sa}-{sb}"
        total_ev += p["ensemble_ev"]
        print(f"  {p['date']:<12} {p['group']:<4} {match_str:<42} "
              f"{score_str:<8} {p['ensemble_ev']:<7.3f} {p['strategy']}")

    print(f"\n  {'═' * 80}")
    print(f"  TOTAL EXPECTED POINTS: {total_ev:.1f} across {len(predictions)} matches")
    print(f"  AVERAGE EV/MATCH: {total_ev/len(predictions):.3f}")
    print(f"  PROJECTED RANGE: {total_ev*0.7:.0f} - {total_ev*1.3:.0f} pts")
    print(f"  {'═' * 80}")

    # Save
    output = []
    for p in predictions:
        output.append({
            "date": p["date"],
            "group": p["group"],
            "team_a": p["team_a"],
            "team_b": p["team_b"],
            "score_a": p["predicted_score"][0],
            "score_b": p["predicted_score"][1],
            "ev": p["ensemble_ev"],
            "strategy": p["strategy"],
            "outcome_probs": p["outcome_probs"],
        })
    with open("predictions_final.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved to predictions_final.json")

    return predictions


if __name__ == "__main__":
    run_final_predictions()
