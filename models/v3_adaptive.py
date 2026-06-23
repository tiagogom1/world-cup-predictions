"""
V3 Adaptive Model - addresses the bimodal score distribution in WC2026.

Key insight: this tournament has TWO types of games:
  - TIGHT games (0-0, 1-0, 1-1): evenly matched teams, tactical battles
  - BLOWOUT games (3-0, 4-0, 5-1): quality mismatches, dominance

V1 predicted everything as 1-0/0-1 (too conservative).
V2 predicted too many 4-0 blowouts (over-corrected).
V3 classifies each match into a game profile, then applies the right
score distribution.

Also introduces:
  - Match-specific xG calibrated to THIS tournament's actual numbers
  - Negative Binomial with per-match overdispersion
  - Empirical draw boost from tournament data (30% draw rate)
  - Matchday 3 dead-rubber classification
"""
import numpy as np
from scipy.stats import nbinom, poisson
from models.team_strength import (
    compute_team_xg, compute_tournament_form, ranking_to_base_strength
)
from models.fitness_travel import full_fitness_assessment
from data.tournament import FIFA_RANKINGS, COMPLETED_RESULTS


def classify_game_profile(team_a: str, team_b: str, matchday: int) -> dict:
    """
    Classify a match into a game profile based on quality gap,
    form, and tactical context. Returns profile with parameters.
    """
    rank_a = FIFA_RANKINGS.get(team_a, 40)
    rank_b = FIFA_RANKINGS.get(team_b, 40)
    gap = abs(rank_a - rank_b)
    stronger = team_a if rank_a < rank_b else team_b
    weaker = team_b if rank_a < rank_b else team_a
    weaker_rank = max(rank_a, rank_b)

    form_a = compute_tournament_form(team_a)
    form_b = compute_tournament_form(team_b)

    # Key factors for classification
    is_mismatch = gap > 15
    is_big_mismatch = gap > 25
    weaker_is_very_weak = weaker_rank > 38
    stronger_is_top = min(rank_a, rank_b) <= 10

    stronger_scoring = False
    if stronger == team_a and form_a.get("matches", 0) > 0:
        stronger_scoring = form_a["avg_scored"] >= 2.0
    elif stronger == team_b and form_b.get("matches", 0) > 0:
        stronger_scoring = form_b["avg_scored"] >= 2.0

    weaker_defending = False
    if weaker == team_a and form_a.get("matches", 0) > 0:
        weaker_defending = form_a["avg_conceded"] <= 1.0
    elif weaker == team_b and form_b.get("matches", 0) > 0:
        weaker_defending = form_b["avg_conceded"] <= 1.0

    # Dead rubber detection
    dead_rubber_a = matchday == 3 and form_a.get("points", 0) >= 6
    dead_rubber_b = matchday == 3 and form_b.get("points", 0) >= 6

    # Profile classification
    if is_big_mismatch and weaker_is_very_weak and stronger_scoring:
        profile = "DOMINANT_BLOWOUT"
        stronger_xg_mult = 2.2
        weaker_xg_mult = 0.4
        overdispersion = 1.8  # high variance, could be 3-0 or 6-0
    elif is_big_mismatch and stronger_is_top:
        profile = "LIKELY_BLOWOUT"
        stronger_xg_mult = 1.8
        weaker_xg_mult = 0.5
        overdispersion = 1.6
    elif is_mismatch:
        profile = "CLEAR_FAVORITE"
        stronger_xg_mult = 1.4
        weaker_xg_mult = 0.65
        overdispersion = 1.4
    elif gap > 8:
        profile = "SLIGHT_FAVORITE"
        stronger_xg_mult = 1.15
        weaker_xg_mult = 0.85
        overdispersion = 1.3
    else:
        profile = "TOSS_UP"
        stronger_xg_mult = 1.0
        weaker_xg_mult = 1.0
        overdispersion = 1.2

    # Dead rubber adjustment
    if dead_rubber_a or dead_rubber_b:
        profile += "_DEADRUBBER"
        if dead_rubber_a:
            if team_a == stronger:
                stronger_xg_mult *= 0.80
            else:
                weaker_xg_mult *= 0.80
        if dead_rubber_b:
            if team_b == stronger:
                stronger_xg_mult *= 0.80
            else:
                weaker_xg_mult *= 0.80

    # Desperate teams (0 pts) play more open - more goals but also more vulnerable
    desperate_a = matchday == 3 and form_a.get("points", 0) == 0
    desperate_b = matchday == 3 and form_b.get("points", 0) == 0

    if desperate_a and desperate_b:
        overdispersion *= 1.15

    return {
        "profile": profile,
        "stronger": stronger,
        "weaker": weaker,
        "gap": gap,
        "stronger_xg_mult": stronger_xg_mult,
        "weaker_xg_mult": weaker_xg_mult,
        "overdispersion": overdispersion,
        "dead_rubber_a": dead_rubber_a,
        "dead_rubber_b": dead_rubber_b,
    }


def compute_v3_xg(team: str, opponent: str, matchday: int,
                   game_profile: dict) -> float:
    """Compute xG using game profile classification."""
    rank = FIFA_RANKINGS.get(team, 40)
    opp_rank = FIFA_RANKINGS.get(opponent, 40)
    form = compute_tournament_form(team)
    opp_form = compute_tournament_form(opponent)

    # Base xG from tournament average (1.51 per team)
    base = 1.51

    # Ranking adjustment: scale from 0.6 (rank 48) to 2.0 (rank 1)
    rank_factor = max(0.5, 2.2 - rank * 0.035) / 1.5

    # Form adjustment
    form_adj = 1.0
    if form.get("matches", 0) > 0:
        scoring_rate = form["avg_scored"]
        form_adj = 0.7 + 0.3 * min(2.0, scoring_rate / 1.51)

    # Opponent defensive quality adjustment
    opp_def = 1.0
    if opp_form.get("matches", 0) > 0:
        concede_rate = opp_form["avg_conceded"]
        opp_def = 0.8 + 0.2 * min(1.5, concede_rate / 1.51)

    # Apply game profile multiplier
    if team == game_profile["stronger"]:
        profile_mult = game_profile["stronger_xg_mult"]
    else:
        profile_mult = game_profile["weaker_xg_mult"]

    # Fitness
    fitness = full_fitness_assessment(team, matchday)

    xg = base * rank_factor * form_adj * opp_def * profile_mult * fitness["combined_fitness"]

    return max(0.25, min(5.5, xg))


def nb_pmf(k: int, mu: float, overdispersion: float) -> float:
    """Negative Binomial PMF."""
    if overdispersion <= 1.0:
        return poisson.pmf(k, mu)
    var = mu * overdispersion
    r = mu ** 2 / (var - mu)
    p = r / (r + mu)
    return nbinom.pmf(k, r, p)


def build_v3_matrix(xg_a: float, xg_b: float, overdispersion: float,
                    max_goals: int = 10) -> np.ndarray:
    """Build score matrix with NB + calibrated draw correction."""
    matrix = np.zeros((max_goals, max_goals))

    for i in range(max_goals):
        for j in range(max_goals):
            p = nb_pmf(i, xg_a, overdispersion) * nb_pmf(j, xg_b, overdispersion)

            # Draw correction calibrated to 30% draw rate in this tournament
            rho = -0.08
            if i == 0 and j == 0:
                p *= (1 - xg_a * xg_b * rho)
            elif i == 0 and j == 1:
                p *= (1 + xg_a * rho)
            elif i == 1 and j == 0:
                p *= (1 + xg_b * rho)
            elif i == 1 and j == 1:
                p *= (1 - rho)

            matrix[i][j] = max(0, p)

    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix


def optimal_v3_prediction(team_a: str, team_b: str, matchday: int) -> dict:
    """
    Full V3 prediction pipeline.
    """
    profile = classify_game_profile(team_a, team_b, matchday)

    xg_a = compute_v3_xg(team_a, team_b, matchday, profile)
    xg_b = compute_v3_xg(team_b, team_a, matchday, profile)

    matrix = build_v3_matrix(xg_a, xg_b, profile["overdispersion"])

    max_g = matrix.shape[0]
    p_home_win = sum(matrix[i][j] for i in range(max_g)
                     for j in range(max_g) if i > j)
    p_draw = sum(matrix[i][i] for i in range(max_g))
    p_away_win = sum(matrix[i][j] for i in range(max_g)
                     for j in range(max_g) if i < j)

    best_score = (0, 0)
    best_ev = -1
    all_scores = []

    for i in range(min(8, max_g)):
        for j in range(min(8, max_g)):
            p_exact = matrix[i][j]
            if i > j:
                p_outcome = p_home_win
            elif i == j:
                p_outcome = p_draw
            else:
                p_outcome = p_away_win
            ev = 3 * p_exact + 1 * (p_outcome - p_exact)
            all_scores.append((i, j, ev, p_exact, p_outcome))
            if ev > best_ev:
                best_ev = ev
                best_score = (i, j)

    all_scores.sort(key=lambda x: -x[2])

    return {
        "team_a": team_a,
        "team_b": team_b,
        "predicted_score": best_score,
        "expected_points": best_ev,
        "p_exact": matrix[best_score[0]][best_score[1]],
        "xg_a": round(xg_a, 2),
        "xg_b": round(xg_b, 2),
        "profile": profile["profile"],
        "gap": profile["gap"],
        "overdispersion": profile["overdispersion"],
        "outcome_probs": {
            "team_a_win": round(p_home_win, 3),
            "draw": round(p_draw, 3),
            "team_b_win": round(p_away_win, 3),
        },
        "top_alternatives": all_scores[:8],
        "matrix": matrix,
    }
