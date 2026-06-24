#!/usr/bin/env python3
"""
KNOCKOUT STAGE PREDICTIONS - World Cup 2026 Round of 32
========================================================
Extends the group stage ensemble to the knockout rounds.

Key adaptations for knockout football:
- Tighter, more defensive matches (historically ~2.3 goals vs 3.0 in groups)
- Higher 90-minute draw rate (~28%) due to cautious play
- 1-0 is the most common knockout score
- Both teams highly motivated (elimination stakes)
- 4th match fatigue after 3 group games in ~17 days
- Predictions are for 90-minute regulation time (draws possible)

Pipeline:
  1. Predict remaining group matches using full ensemble
  2. Compute projected final group standings
  3. Determine 32 qualifiers (top 2 + 8 best 3rd-place)
  4. Allocate 3rd-place teams to bracket via constraint solver
  5. Generate knockout-adapted predictions for all 16 R32 matches
"""
import json
import numpy as np
from scipy.stats import nbinom, poisson
from data.tournament import (
    GROUPS, FIFA_RANKINGS, COMPLETED_RESULTS, REMAINING_MATCHES
)
from data.bracket import ROUND_OF_32_BRACKET
from models.v5_ensemble import optimal_v5_prediction, nb_pmf
from models.monte_carlo import simulate_match, optimal_prediction
from models.v3_adaptive import optimal_v3_prediction
from models.v4_calibrated import optimal_v4_prediction
from models.team_strength import compute_tournament_form


def compute_group_standings(group_letter, extra_results=None):
    """Compute group standings from completed + predicted results."""
    teams = GROUPS[group_letter]
    standings = {}
    for t in teams:
        standings[t] = {"pts": 0, "gf": 0, "ga": 0, "gd": 0, "mp": 0}

    all_results = list(COMPLETED_RESULTS)
    if extra_results:
        all_results.extend(extra_results)

    for home, away, gh, ga, _, _ in all_results:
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

    return sorted(standings.items(),
                  key=lambda x: (-x[1]["pts"], -x[1]["gd"], -x[1]["gf"]))


def predict_remaining_group_matches():
    """Run ensemble predictions on all remaining group matches."""
    predicted_results = []

    for match in REMAINING_MATCHES:
        team_a, team_b, matchday, date, group = match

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

        candidates = {}
        for model, pred in preds.items():
            key = f"{pred[0]}-{pred[1]}"
            if key not in candidates:
                candidates[key] = {"score": pred, "weighted_ev": 0}
            candidates[key]["weighted_ev"] += 0.25 * evs[model]

        best_key = max(candidates, key=lambda k: candidates[k]["weighted_ev"])
        sa, sb = candidates[best_key]["score"]
        predicted_results.append((team_a, team_b, sa, sb, matchday, date))

    return predicted_results


def get_final_standings(predicted_results):
    """Get final group standings using completed + predicted results."""
    all_standings = {}
    for group_letter in GROUPS:
        all_standings[group_letter] = compute_group_standings(
            group_letter, predicted_results
        )
    return all_standings


def determine_qualifiers(all_standings):
    """Determine all 32 qualifying teams: top 2 per group + 8 best 3rd."""
    group_winners = {}
    group_runners_up = {}
    third_place_teams = []

    for group, standings in all_standings.items():
        group_winners[group] = standings[0]
        group_runners_up[group] = standings[1]
        if len(standings) >= 3:
            team, stats = standings[2]
            third_place_teams.append((group, team, stats))

    third_place_teams.sort(
        key=lambda x: (-x[2]["pts"], -x[2]["gd"], -x[2]["gf"])
    )

    qualifying_third = third_place_teams[:8]
    eliminated_third = third_place_teams[8:]

    return group_winners, group_runners_up, qualifying_third, eliminated_third


def allocate_third_place(qualifying_groups):
    """Assign 8 qualifying 3rd-place groups to bracket slots via backtracking."""
    slots = [
        ("3ABCDF", set("ABCDF")),
        ("3CDFGH", set("CDFGH")),
        ("3CEFHI", set("CEFHI")),
        ("3EHIJK", set("EHIJK")),
        ("3BEFIJ", set("BEFIJ")),
        ("3AEHIJ", set("AEHIJ")),
        ("3EFGIJ", set("EFGIJ")),
        ("3DEIJL", set("DEIJL")),
    ]
    groups = sorted(qualifying_groups)
    assignment = {}

    def backtrack(slot_idx):
        if slot_idx == len(slots):
            return True
        slot_name, eligible = slots[slot_idx]
        for g in groups:
            if g in eligible and g not in assignment.values():
                assignment[slot_name] = g
                if backtrack(slot_idx + 1):
                    return True
                del assignment[slot_name]
        return False

    if backtrack(0):
        return assignment
    slots.reverse()
    assignment.clear()
    if backtrack(0):
        return assignment
    return {}


def resolve_slot(slot, winners, runners_up, third_teams, third_alloc):
    """Resolve a bracket slot like '1A', '2B', '3ABCDF' to a team name."""
    if slot.startswith("1"):
        group = slot[1]
        return winners[group][0]
    elif slot.startswith("2"):
        group = slot[1]
        return runners_up[group][0]
    elif slot.startswith("3"):
        group = third_alloc.get(slot, None)
        if group and group in third_teams:
            return third_teams[group]
        return f"3rd({slot[1:]})"
    return "TBD"


def resolve_bracket(winners, runners_up, qualifying_third, third_alloc):
    """Map bracket slots to actual team names."""
    third_teams = {group: team for group, team, _ in qualifying_third}
    matches = []
    for match_num, slot1, slot2, date, venue in ROUND_OF_32_BRACKET:
        team1 = resolve_slot(slot1, winners, runners_up, third_teams, third_alloc)
        team2 = resolve_slot(slot2, winners, runners_up, third_teams, third_alloc)
        matches.append((match_num, team1, team2, date, venue, slot1, slot2))
    return matches


# ═══════════════════════════════════════════════════════════════════════════════
# KNOCKOUT-ADAPTED PREDICTION MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def knockout_xg(team, opponent, venue):
    """
    Compute xG adapted for knockout matches.
    Knockout football is tighter - teams concede fewer and score fewer.
    """
    rank = FIFA_RANKINGS.get(team, 40)
    opp_rank = FIFA_RANKINGS.get(opponent, 40)

    base = max(0.5, 2.2 - rank * 0.035) / 1.5 * 1.51

    form = compute_tournament_form(team)
    opp_form = compute_tournament_form(opponent)

    if form.get("matches", 0) > 0:
        w = min(0.60, form["matches"] * 0.20)
        base = base * (1 - w) + form["avg_scored"] * w

    if opp_form.get("matches", 0) > 0:
        opp_concede = opp_form["avg_conceded"]
        base *= (0.75 + 0.25 * min(1.8, opp_concede / 1.51))

    gap_directed = opp_rank - rank
    if gap_directed > 25:
        base *= 1.20
    elif gap_directed > 15:
        base *= 1.10
    elif gap_directed > 8:
        base *= 1.03
    elif gap_directed < -25:
        base *= 0.60
    elif gap_directed < -15:
        base *= 0.75
    elif gap_directed < -8:
        base *= 0.88

    # Knockout caution: teams are more conservative with elimination at stake
    base *= 0.85

    # 4th match fatigue (after 3 group games in ~17 days)
    base *= 0.97

    return max(0.30, min(4.0, base))


def knockout_matrix(xg_a, xg_b, gap):
    """Build score probability matrix tuned for knockout dynamics."""
    max_goals = 8

    if gap >= 25:
        od = 1.45
    elif gap >= 15:
        od = 1.30
    else:
        od = 1.20

    rho = -0.12

    matrix = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        for j in range(max_goals):
            p = nb_pmf(i, xg_a, od) * nb_pmf(j, xg_b, od)

            if i == 0 and j == 0:
                p *= (1 - xg_a * xg_b * rho)
            elif i == 0 and j == 1:
                p *= (1 + xg_a * rho)
            elif i == 1 and j == 0:
                p *= (1 + xg_b * rho)
            elif i == 1 and j == 1:
                p *= (1 - rho)

            matrix[i][j] = max(0, p)

    if gap > 15:
        stronger_is_a = xg_a > xg_b
        for g in range(2, max_goals):
            if stronger_is_a:
                transfer = matrix[g][0] * 0.25
                matrix[g][0] -= transfer
                matrix[g][1] += transfer
            else:
                transfer = matrix[0][g] * 0.25
                matrix[0][g] -= transfer
                matrix[1][g] += transfer

    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix


def knockout_prediction(team_a, team_b, venue, gap):
    """
    Generate knockout match prediction.
    Returns 90-minute score (draws possible - goes to ET/penalties).
    """
    xg_a = knockout_xg(team_a, team_b, venue)
    xg_b = knockout_xg(team_b, team_a, venue)

    matrix = knockout_matrix(xg_a, xg_b, gap)
    max_g = matrix.shape[0]

    p_a_win = sum(matrix[i][j] for i in range(max_g)
                  for j in range(max_g) if i > j)
    p_draw = sum(matrix[i][i] for i in range(max_g))
    p_b_win = sum(matrix[i][j] for i in range(max_g)
                  for j in range(max_g) if i < j)

    best_score = (0, 0)
    best_ev = -1
    all_scores = []

    for i in range(min(6, max_g)):
        for j in range(min(6, max_g)):
            p_exact = matrix[i][j]
            if i > j:
                p_outcome = p_a_win
            elif i == j:
                p_outcome = p_draw
            else:
                p_outcome = p_b_win
            ev = 3 * p_exact + 1 * (p_outcome - p_exact)
            all_scores.append((i, j, ev, p_exact, p_outcome))
            if ev > best_ev:
                best_ev = ev
                best_score = (i, j)

    all_scores.sort(key=lambda x: -x[2])

    rank_a = FIFA_RANKINGS.get(team_a, 40)
    rank_b = FIFA_RANKINGS.get(team_b, 40)
    pen_win_a = 0.52 if rank_a < rank_b else 0.48

    p_advance_a = p_a_win + p_draw * pen_win_a
    p_advance_b = p_b_win + p_draw * (1 - pen_win_a)

    return {
        "team_a": team_a,
        "team_b": team_b,
        "predicted_score": best_score,
        "expected_points": best_ev,
        "xg_a": round(xg_a, 2),
        "xg_b": round(xg_b, 2),
        "gap": gap,
        "outcome_probs": {
            "team_a_win": round(p_a_win, 3),
            "draw_90min": round(p_draw, 3),
            "team_b_win": round(p_b_win, 3),
        },
        "advance_probs": {
            "team_a": round(p_advance_a, 3),
            "team_b": round(p_advance_b, 3),
        },
        "penalty_prob": round(p_draw, 3),
        "top_alternatives": all_scores[:6],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def run_knockout_predictions():
    print("=" * 80)
    print("  WORLD CUP 2026 - ROUND OF 32 PREDICTIONS")
    print("  Knockout-Adapted Multi-Model Ensemble")
    print("  Scoring: 3pts exact score | 1pt correct outcome (W/D/L)")
    print("  Note: Predictions are for 90-minute regulation time")
    print("=" * 80)

    # ═══ STEP 1: Predict remaining group matches ═══
    print(f"\n{'=' * 80}")
    print(f"  STEP 1: Predicting remaining {len(REMAINING_MATCHES)} "
          f"group stage matches...")
    print(f"{'=' * 80}")

    predicted_results = predict_remaining_group_matches()

    for team_a, team_b, sa, sb, md, date in predicted_results:
        print(f"  {date} MD{md}: {team_a} {sa}-{sb} {team_b}")

    # ═══ STEP 2: Projected final group standings ═══
    print(f"\n{'=' * 80}")
    print(f"  STEP 2: Projected Final Group Standings")
    print(f"{'=' * 80}")

    all_standings = get_final_standings(predicted_results)

    for group in sorted(all_standings.keys()):
        standings = all_standings[group]
        print(f"\n  GROUP {group}")
        print(f"  {'Pos':<4}{'Team':<28} {'Pts':>4} {'GD':>4} {'GF':>3} "
              f"{'GA':>3} {'Status'}")
        for i, (team, data) in enumerate(standings):
            if i < 2:
                status = "QUALIFIED"
            elif i == 2:
                status = "3rd (TBD)"
            else:
                status = "eliminated"
            print(f"  {i+1:<4}{team:<28} {data['pts']:>4} {data['gd']:>+4} "
                  f"{data['gf']:>3} {data['ga']:>3} {status}")

    # ═══ STEP 3: Determine qualifiers ═══
    print(f"\n{'=' * 80}")
    print(f"  STEP 3: Qualifying Teams (32)")
    print(f"{'=' * 80}")

    winners, runners_up, qual_third, elim_third = determine_qualifiers(
        all_standings
    )

    print(f"\n  GROUP WINNERS (12 teams):")
    for g in sorted(winners.keys()):
        team, stats = winners[g]
        rank = FIFA_RANKINGS.get(team, 50)
        print(f"    1{g}: {team:<24} (#{rank:>2}) "
              f"{stats['pts']}pts  GD:{stats['gd']:>+3}")

    print(f"\n  RUNNERS-UP (12 teams):")
    for g in sorted(runners_up.keys()):
        team, stats = runners_up[g]
        rank = FIFA_RANKINGS.get(team, 50)
        print(f"    2{g}: {team:<24} (#{rank:>2}) "
              f"{stats['pts']}pts  GD:{stats['gd']:>+3}")

    print(f"\n  BEST 3RD-PLACE (8 qualify):")
    for i, (group, team, stats) in enumerate(qual_third):
        rank = FIFA_RANKINGS.get(team, 50)
        print(f"    3{group}: {team:<24} (#{rank:>2}) "
              f"{stats['pts']}pts  GD:{stats['gd']:>+3}  GF:{stats['gf']}")

    if elim_third:
        print(f"\n  ELIMINATED 3RD-PLACE (4 out):")
        for group, team, stats in elim_third:
            rank = FIFA_RANKINGS.get(team, 50)
            print(f"    3{group}: {team:<24} (#{rank:>2}) "
                  f"{stats['pts']}pts  GD:{stats['gd']:>+3}  GF:{stats['gf']}")

    # ═══ STEP 4: Allocate 3rd-place and resolve bracket ═══
    qualifying_groups = set(g for g, _, _ in qual_third)
    third_alloc = allocate_third_place(qualifying_groups)

    print(f"\n  THIRD-PLACE BRACKET ALLOCATION:")
    for slot in sorted(third_alloc.keys()):
        group = third_alloc[slot]
        team = next(t for g, t, _ in qual_third if g == group)
        print(f"    {slot} -> Group {group} ({team})")

    bracket_matches = resolve_bracket(
        winners, runners_up, qual_third, third_alloc
    )

    # ═══ STEP 5: Knockout predictions ═══
    print(f"\n\n{'=' * 80}")
    print(f"{'=' * 80}")
    print(f"  ROUND OF 32 - KNOCKOUT SCORE PREDICTIONS")
    print(f"  (90-minute regulation time - draws go to ET/penalties)")
    print(f"{'=' * 80}")
    print(f"{'=' * 80}")

    predictions = []
    for match_num, team_a, team_b, date, venue, slot1, slot2 in bracket_matches:
        rank_a = FIFA_RANKINGS.get(team_a, 50)
        rank_b = FIFA_RANKINGS.get(team_b, 50)
        gap = abs(rank_a - rank_b)

        pred = knockout_prediction(team_a, team_b, venue, gap)
        pred["match_num"] = match_num
        pred["date"] = date
        pred["venue"] = venue
        pred["slot1"] = slot1
        pred["slot2"] = slot2
        predictions.append(pred)

        sa, sb = pred["predicted_score"]
        pa = pred["outcome_probs"]["team_a_win"]
        pd = pred["outcome_probs"]["draw_90min"]
        pb = pred["outcome_probs"]["team_b_win"]
        adv_a = pred["advance_probs"]["team_a"]
        adv_b = pred["advance_probs"]["team_b"]

        form_a = compute_tournament_form(team_a)
        form_b = compute_tournament_form(team_b)
        form_str_a = (f"{form_a['points']}pts {form_a['goals_scored']}GF"
                      if form_a.get("matches", 0) > 0 else "no form data")
        form_str_b = (f"{form_b['points']}pts {form_b['goals_scored']}GF"
                      if form_b.get("matches", 0) > 0 else "no form data")

        print(f"\n  Match {match_num} | {date} | {venue}")
        print(f"  {slot1} {team_a} (#{rank_a}) vs "
              f"{team_b} (#{rank_b}) {slot2}")
        print(f"  +---------------------------------------------------------")
        print(f"  |  SUBMIT: {team_a} {sa} - {sb} {team_b}")
        print(f"  |  EV: {pred['expected_points']:.3f} | "
              f"W:{pa*100:.0f}% D:{pd*100:.0f}% L:{pb*100:.0f}%")
        xg_str = f"{pred['xg_a']} vs {pred['xg_b']}"
        print(f"  |  xG: {xg_str}")
        print(f"  |  Advance: {team_a} {adv_a*100:.0f}% | "
              f"{team_b} {adv_b*100:.0f}%")
        pen_pct = pred['penalty_prob'] * 100
        print(f"  |  Penalty prob: {pen_pct:.0f}%")
        print(f"  |  Form: {team_a} ({form_str_a})")
        print(f"  |        {team_b} ({form_str_b})")

        alts = pred["top_alternatives"][:4]
        alt_str = "  ".join(f"{a[0]}-{a[1]}({a[2]:.2f})" for a in alts)
        print(f"  |  Alt: {alt_str}")
        print(f"  +---------------------------------------------------------")

    # ═══════════════ FINAL BETTING CARD ═══════════════
    print(f"\n\n{'=' * 90}")
    print(f"{'=' * 90}")
    print(f"  ROUND OF 32 BETTING CARD - COPY & SUBMIT")
    print(f"{'=' * 90}")
    print(f"{'=' * 90}")

    predictions.sort(key=lambda x: x["date"])
    total_ev = 0

    print(f"\n  {'M#':>3} {'Date':<12} {'Venue':<16} "
          f"{'Fixture':<40} {'SCORE':<7} {'EV':<7} {'Adv%'}")
    print(f"  {'=':=<3} {'=':=<12} {'=':=<16} "
          f"{'=':=<40} {'=':=<7} {'=':=<7} {'=':=<10}")

    for p in predictions:
        sa, sb = p["predicted_score"]
        fixture = f"{p['team_a']} vs {p['team_b']}"
        score_str = f"{sa}-{sb}"
        total_ev += p["expected_points"]
        adv_a = p["advance_probs"]["team_a"]
        adv_b = p["advance_probs"]["team_b"]
        fav = p["team_a"] if adv_a > adv_b else p["team_b"]
        fav_pct = max(adv_a, adv_b)
        print(f"  {p['match_num']:>3} {p['date']:<12} {p['venue']:<16} "
              f"{fixture:<40} {score_str:<7} {p['expected_points']:<7.3f} "
              f"{fav} {fav_pct*100:.0f}%")

    print(f"\n  {'=' * 88}")
    print(f"  TOTAL EXPECTED POINTS: {total_ev:.1f} across "
          f"{len(predictions)} knockout matches")
    print(f"  AVERAGE EV/MATCH: {total_ev/len(predictions):.3f}")
    print(f"  PROJECTED RANGE: {total_ev*0.7:.0f} - {total_ev*1.3:.0f} pts")
    print(f"  {'=' * 88}")

    # Save predictions
    output = []
    for p in predictions:
        output.append({
            "match_num": p["match_num"],
            "date": p["date"],
            "venue": p["venue"],
            "team_a": p["team_a"],
            "team_b": p["team_b"],
            "slot1": p["slot1"],
            "slot2": p["slot2"],
            "score_a": p["predicted_score"][0],
            "score_b": p["predicted_score"][1],
            "ev": p["expected_points"],
            "outcome_probs": p["outcome_probs"],
            "advance_probs": p["advance_probs"],
            "penalty_prob": p["penalty_prob"],
            "xg_a": p["xg_a"],
            "xg_b": p["xg_b"],
        })
    with open("predictions_knockout.json", "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved to predictions_knockout.json")

    return predictions


if __name__ == "__main__":
    run_knockout_predictions()
