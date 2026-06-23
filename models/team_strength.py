"""
Team strength model combining FIFA rankings, tournament form, and contextual factors.
Outputs an attacking strength (expected goals scored) and defensive strength for each team.
"""
import math
from data.tournament import (
    FIFA_RANKINGS, COMPLETED_RESULTS, TRAVEL_HOURS, CLIMATE_PENALTY
)


def ranking_to_base_strength(rank: int) -> float:
    """Convert FIFA ranking to a base strength score (higher = stronger)."""
    return max(0.3, 2.2 - 0.035 * rank)


def compute_tournament_form(team: str) -> dict:
    """Analyze a team's current tournament form from completed results."""
    goals_scored = 0
    goals_conceded = 0
    matches = 0
    points = 0

    for home, away, gs_h, gs_a, _, _ in COMPLETED_RESULTS:
        if home == team:
            goals_scored += gs_h
            goals_conceded += gs_a
            matches += 1
            if gs_h > gs_a:
                points += 3
            elif gs_h == gs_a:
                points += 1
        elif away == team:
            goals_scored += gs_a
            goals_conceded += gs_h
            matches += 1
            if gs_a > gs_h:
                points += 3
            elif gs_h == gs_a:
                points += 1

    if matches == 0:
        return {"avg_scored": 0, "avg_conceded": 0, "form_bonus": 0, "matches": 0}

    avg_scored = goals_scored / matches
    avg_conceded = goals_conceded / matches
    ppg = points / matches

    # Form bonus: teams on winning streaks or high-scoring get a boost
    form_bonus = (ppg - 1.5) * 0.15  # centered around 1.5 ppg (average)

    return {
        "avg_scored": avg_scored,
        "avg_conceded": avg_conceded,
        "form_bonus": form_bonus,
        "matches": matches,
        "goals_scored": goals_scored,
        "goals_conceded": goals_conceded,
        "points": points,
    }


def travel_fatigue_factor(team: str, matchday: int) -> float:
    """
    Fatigue factor based on travel distance and match sequence.
    Returns a multiplier (1.0 = no effect, <1.0 = fatigued).
    """
    hours = TRAVEL_HOURS.get(team, 10)
    climate = CLIMATE_PENALTY.get(team, 0.01)

    # Long-haul teams suffer more, especially in early matches
    travel_penalty = min(0.06, hours * 0.003)

    # Climate penalty compounds with matchday (adaptation improves)
    climate_effect = climate * max(0, 1.2 - matchday * 0.3)

    # Matchday 3 fatigue: accumulated tiredness, especially for teams
    # that played intense matches
    md3_fatigue = 0.02 if matchday == 3 else 0

    return 1.0 - travel_penalty - climate_effect - md3_fatigue


def compute_team_xg(team: str, opponent: str, matchday: int) -> tuple:
    """
    Compute expected goals for a team against an opponent.
    Returns (team_xg, contextual_factors_dict).
    """
    rank = FIFA_RANKINGS.get(team, 40)
    opp_rank = FIFA_RANKINGS.get(opponent, 40)

    base = ranking_to_base_strength(rank)
    opp_defensive = ranking_to_base_strength(opp_rank)

    form = compute_tournament_form(team)
    opp_form = compute_tournament_form(opponent)

    # Adjust base strength with tournament form
    if form["matches"] > 0:
        scoring_adj = (form["avg_scored"] - 1.3) * 0.2
        base += scoring_adj + form["form_bonus"]

    # Opponent's defensive quality reduces our expected goals
    if opp_form["matches"] > 0:
        opp_def_adj = (opp_form["avg_conceded"] - 1.3) * 0.15
        defensive_modifier = 1.0 - (opp_defensive * 0.12) + opp_def_adj
    else:
        defensive_modifier = 1.0 - (opp_defensive * 0.12)

    fatigue = travel_fatigue_factor(team, matchday)

    # Matchday 3 motivation: teams with nothing to play for may rest players
    # Teams already qualified might rotate; teams eliminated might be desperate
    motivation = 1.0
    if matchday == 3 and form["matches"] >= 2:
        if form["points"] >= 6:
            motivation = 0.90  # already through, may rest players
        elif form["points"] == 0:
            motivation = 1.05  # desperate, nothing to lose

    xg = base * defensive_modifier * fatigue * motivation

    # Clamp to reasonable range
    xg = max(0.3, min(4.5, xg))

    factors = {
        "base_strength": ranking_to_base_strength(rank),
        "form_bonus": form.get("form_bonus", 0),
        "fatigue": fatigue,
        "motivation": motivation,
        "opp_defensive_mod": defensive_modifier,
    }

    return xg, factors
