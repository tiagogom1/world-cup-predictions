#!/usr/bin/env python3
"""
Comprehensive analysis report: deep dive into each match with
multi-model reasoning, strategic context, and confidence tiers.
"""
from predict import ensemble_prediction
from models.team_strength import compute_tournament_form, ranking_to_base_strength
from models.fitness_travel import full_fitness_assessment
from data.tournament import (
    REMAINING_MATCHES, FIFA_RANKINGS, COMPLETED_RESULTS, GROUPS
)


def group_standings(group_letter: str) -> list:
    """Compute current group standings."""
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
            if gh > ga:
                standings[home]["pts"] += 3
            elif gh == ga:
                standings[home]["pts"] += 1
        if away in standings:
            standings[away]["gf"] += ga
            standings[away]["ga"] += gh
            standings[away]["gd"] += ga - gh
            standings[away]["mp"] += 1
            if ga > gh:
                standings[away]["pts"] += 3
            elif gh == ga:
                standings[away]["pts"] += 1

    sorted_teams = sorted(standings.items(),
                          key=lambda x: (-x[1]["pts"], -x[1]["gd"], -x[1]["gf"]))
    return sorted_teams


def motivation_analysis(team: str, group: str) -> str:
    """Analyze what's at stake for a team in their final group match."""
    standings = group_standings(group)
    team_data = None
    position = 0
    for i, (t, data) in enumerate(standings):
        if t == team:
            team_data = data
            position = i + 1
            break

    if team_data is None:
        return "Unknown"

    pts = team_data["pts"]
    if pts >= 6:
        return "QUALIFIED - may rotate squad"
    elif pts >= 4:
        return "STRONG position - win seals it"
    elif pts >= 3:
        return "MUST WIN or need results elsewhere"
    elif pts >= 1:
        return "DESPERATE - likely need a win"
    else:
        return "ELIMINATED or must win big"


def generate_report():
    """Generate the full analysis report."""
    print("=" * 80)
    print("  WORLD CUP 2026 GROUP STAGE - COMPREHENSIVE BETTING ANALYSIS")
    print("  Multi-Model Ensemble: Monte Carlo + Dixon-Coles + Fitness/Travel")
    print("  Backtest Performance: 1.14 pts/match (77% outcome accuracy)")
    print("=" * 80)

    # Group-by-group analysis
    groups_with_remaining = {}
    for match in REMAINING_MATCHES:
        team_a, team_b, matchday, date, group = match
        if group not in groups_with_remaining:
            groups_with_remaining[group] = []
        groups_with_remaining[group].append(match)

    all_predictions = []

    for group in sorted(groups_with_remaining.keys()):
        matches = groups_with_remaining[group]
        standings = group_standings(group)

        print(f"\n{'▓' * 80}")
        print(f"  GROUP {group}")
        print(f"{'▓' * 80}")

        # Current standings
        print(f"\n  Current Standings:")
        print(f"  {'Team':<30} {'MP':>3} {'W':>3} {'D':>3} {'L':>3} "
              f"{'GF':>3} {'GA':>3} {'GD':>4} {'Pts':>4}")
        print(f"  {'─'*30} {'─'*3} {'─'*3} {'─'*3} {'─'*3} "
              f"{'─'*3} {'─'*3} {'─'*4} {'─'*4}")

        for team, data in standings:
            mp = data["mp"]
            w = sum(1 for h, a, gh, ga, _, _ in COMPLETED_RESULTS
                    if (h == team and gh > ga) or (a == team and ga > gh))
            d = sum(1 for h, a, gh, ga, _, _ in COMPLETED_RESULTS
                    if (h == team or a == team) and gh == ga)
            l = mp - w - d
            print(f"  {team:<30} {mp:>3} {w:>3} {d:>3} {l:>3} "
                  f"{data['gf']:>3} {data['ga']:>3} {data['gd']:>+4} {data['pts']:>4}")

        # Match predictions
        for match in matches:
            team_a, team_b, matchday, date, grp = match
            pred = ensemble_prediction(team_a, team_b, matchday)
            pred["group"] = grp
            pred["date"] = date
            all_predictions.append(pred)

            sa, sb = pred["predicted_score"]
            pa = pred["outcome_probs"]["team_a_win"]
            pd = pred["outcome_probs"]["draw"]
            pb = pred["outcome_probs"]["team_b_win"]

            mot_a = motivation_analysis(team_a, grp)
            mot_b = motivation_analysis(team_b, grp)

            rank_a = FIFA_RANKINGS.get(team_a, 50)
            rank_b = FIFA_RANKINGS.get(team_b, 50)

            print(f"\n  ┌────────────────────────────────────────────────────────────────")
            print(f"  │ {date} | {team_a} (#{rank_a}) vs {team_b} (#{rank_b})")
            print(f"  │")
            print(f"  │ >>> PREDICTED SCORE: {team_a} {sa} - {sb} {team_b} <<<")
            print(f"  │")
            print(f"  │ Expected Points: {pred['ensemble_ev']:.3f} | "
                  f"P(exact): {pred['p_exact']*100:.1f}% | "
                  f"Consensus: {pred['consensus']}")
            print(f"  │ Probabilities: {team_a} Win {pa*100:.0f}% | "
                  f"Draw {pd*100:.0f}% | {team_b} Win {pb*100:.0f}%")
            print(f"  │ xG: {pred['xg_a']:.2f} vs {pred['xg_b']:.2f} "
                  f"(fitness-adj: {pred['adj_xg_a']:.2f} vs {pred['adj_xg_b']:.2f})")
            print(f"  │")
            print(f"  │ Model Breakdown:")

            mc = pred["mc_prediction"]
            dc = pred["dc_prediction"]
            dcf = pred["dc_fitness_prediction"]
            print(f"  │   Monte Carlo (100K sims): {mc[0]}-{mc[1]} "
                  f"(EV: {pred['mc_ev']:.3f})")
            print(f"  │   Dixon-Coles:             {dc[0]}-{dc[1]} "
                  f"(EV: {pred['dc_ev']:.3f})")
            print(f"  │   DC + Fitness adj:         {dcf[0]}-{dcf[1]} "
                  f"(EV: {pred['dc_fitness_ev']:.3f})")
            print(f"  │")
            print(f"  │ Context:")
            print(f"  │   {team_a}: {mot_a}")
            print(f"  │   {team_b}: {mot_b}")

            fit_a = pred["fitness_a"]
            fit_b = pred["fitness_b"]
            print(f"  │   Fitness: {team_a} {fit_a['combined_fitness']:.3f} | "
                  f"{team_b} {fit_b['combined_fitness']:.3f}")

            # Top alternative scores
            print(f"  │")
            print(f"  │ Top 5 Alternative Scores (by EV):")
            for score_a, score_b, ev, p_ex, p_out in pred["mc_top5"]:
                print(f"  │   {score_a}-{score_b}  "
                      f"EV={ev:.3f}  P(exact)={p_ex*100:.1f}%  "
                      f"P(outcome)={p_out*100:.0f}%")

            print(f"  └────────────────────────────────────────────────────────────────")

    # Final summary with confidence tiers
    print(f"\n{'=' * 80}")
    print("  FINAL BETTING SHEET - SORTED BY CONFIDENCE")
    print(f"{'=' * 80}")

    # Sort by EV (confidence)
    all_predictions.sort(key=lambda x: -x["ensemble_ev"])

    # Tier classification
    print(f"\n  TIER 1 - HIGH CONFIDENCE (EV > 1.0)")
    print(f"  {'─' * 74}")
    for p in all_predictions:
        if p["ensemble_ev"] > 1.0:
            sa, sb = p["predicted_score"]
            print(f"  {p['date']}  Grp {p['group']}  "
                  f"{p['team_a']:>20} {sa}-{sb} {p['team_b']:<20}  "
                  f"EV:{p['ensemble_ev']:.3f}  P(ex):{p['p_exact']*100:.1f}%")

    print(f"\n  TIER 2 - MEDIUM CONFIDENCE (EV 0.7-1.0)")
    print(f"  {'─' * 74}")
    for p in all_predictions:
        if 0.7 <= p["ensemble_ev"] <= 1.0:
            sa, sb = p["predicted_score"]
            print(f"  {p['date']}  Grp {p['group']}  "
                  f"{p['team_a']:>20} {sa}-{sb} {p['team_b']:<20}  "
                  f"EV:{p['ensemble_ev']:.3f}  P(ex):{p['p_exact']*100:.1f}%")

    print(f"\n  TIER 3 - LOWER CONFIDENCE (EV < 0.7)")
    print(f"  {'─' * 74}")
    for p in all_predictions:
        if p["ensemble_ev"] < 0.7:
            sa, sb = p["predicted_score"]
            print(f"  {p['date']}  Grp {p['group']}  "
                  f"{p['team_a']:>20} {sa}-{sb} {p['team_b']:<20}  "
                  f"EV:{p['ensemble_ev']:.3f}  P(ex):{p['p_exact']*100:.1f}%")

    total_ev = sum(p["ensemble_ev"] for p in all_predictions)
    print(f"\n  {'=' * 74}")
    print(f"  TOTAL EXPECTED POINTS: {total_ev:.2f} across {len(all_predictions)} matches")
    print(f"  AVERAGE EV/MATCH: {total_ev/len(all_predictions):.3f}")
    print(f"  PROJECTED RANGE: {total_ev*0.75:.0f} - {total_ev*1.25:.0f} pts "
          f"(75%-125% of EV)")
    print(f"  {'=' * 74}")


if __name__ == "__main__":
    generate_report()
