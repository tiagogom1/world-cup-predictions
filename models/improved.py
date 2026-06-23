"""
Improved prediction model addressing key weaknesses:

1. Negative Binomial instead of Poisson (captures overdispersion = 1.52)
2. Quality gap blowout adjustment (top teams destroy weak opponents)
3. Tournament-calibrated draw correction (30% draw rate in WC2026)
4. Historical World Cup upset modeling
5. Matchday 3 dead-rubber / desperation dynamics
"""
import numpy as np
from scipy.stats import nbinom, poisson
from models.team_strength import (
    compute_team_xg, compute_tournament_form, ranking_to_base_strength
)
from models.fitness_travel import full_fitness_assessment
from data.tournament import FIFA_RANKINGS, COMPLETED_RESULTS


# ── Calibration constants from THIS tournament's 46 matches ──
TOURNAMENT_AVG_GOALS = 3.02       # per match
TOURNAMENT_OVERDISPERSION = 1.52  # var/mean ratio
TOURNAMENT_DRAW_RATE = 0.304      # 14/46
TOURNAMENT_BLOWOUT_RATE = 0.413   # 19/46 have 4+ goals


def negative_binomial_params(mu: float, overdispersion: float = 1.52):
    """
    Convert mean (mu) to Negative Binomial parameters.
    NB has var = mu + mu^2/r, so r = mu^2 / (var - mu).
    With overdispersion = var/mu, var = mu * overdispersion.
    """
    var = mu * overdispersion
    if var <= mu:
        var = mu * 1.01
    r = mu ** 2 / (var - mu)
    p = r / (r + mu)
    return r, p


def nb_pmf(k: int, mu: float, overdispersion: float = 1.52) -> float:
    """Negative Binomial PMF parameterized by mean."""
    r, p = negative_binomial_params(mu, overdispersion)
    return nbinom.pmf(k, r, p)


def quality_gap_factor(team: str, opponent: str) -> float:
    """
    Boost xG when there's a large quality gap.
    This tournament shows top teams scoring 4-7 goals against weak opponents.
    """
    rank_a = FIFA_RANKINGS.get(team, 40)
    rank_b = FIFA_RANKINGS.get(opponent, 40)
    gap = rank_b - rank_a  # positive = team is better

    if gap <= 10:
        return 1.0
    elif gap <= 20:
        return 1.15
    elif gap <= 30:
        return 1.35
    else:
        return 1.55


def underdog_suppression(team: str, opponent: str) -> float:
    """
    Weak teams score less than base Poisson suggests against top teams.
    Curaçao scored 1 vs Germany (7), Tunisia scored 1 vs Sweden (5), etc.
    """
    rank_a = FIFA_RANKINGS.get(team, 40)
    rank_b = FIFA_RANKINGS.get(opponent, 40)
    gap = rank_b - rank_a  # negative = opponent is much better

    if gap >= -10:
        return 1.0
    elif gap >= -20:
        return 0.85
    elif gap >= -30:
        return 0.70
    else:
        return 0.55


def world_cup_upset_factor(team: str, opponent: str) -> float:
    """
    Historical World Cup upset rate is ~28-32%.
    Underdogs perform better than club football suggests because:
    - National pride motivation
    - One-off match format (no two legs)
    - Unfamiliar opponents / less scouting
    - Pressure on favorites
    """
    rank_a = FIFA_RANKINGS.get(team, 40)
    rank_b = FIFA_RANKINGS.get(opponent, 40)

    if abs(rank_a - rank_b) < 10:
        return 1.0

    # Slight boost to underdog, slight reduction to favorite
    if rank_a > rank_b:  # team is the underdog
        return 1.08
    else:
        return 0.97


def matchday3_dynamics(team: str, opponent: str, matchday: int) -> tuple:
    """
    Matchday 3 creates specific dynamics:
    - Teams already through with 6pts may rest key players
    - Teams with 0pts and eliminated may play freely (sometimes score more)
    - Must-win scenarios create tense, lower-scoring games
    - Dead rubbers between two eliminated teams are unpredictable

    Returns (team_multiplier, opponent_multiplier).
    """
    if matchday != 3:
        return 1.0, 1.0

    form_a = compute_tournament_form(team)
    form_b = compute_tournament_form(opponent)
    pts_a = form_a.get("points", 0)
    pts_b = form_b.get("points", 0)

    mult_a = 1.0
    mult_b = 1.0

    # Already qualified (6pts) - rotating squad
    if pts_a >= 6:
        mult_a = 0.85
    if pts_b >= 6:
        mult_b = 0.85

    # Eliminated teams with nothing to lose play more open
    if pts_a == 0:
        mult_a = 1.05  # desperate or liberated
    if pts_b == 0:
        mult_b = 1.05

    # Both teams desperate = tight game
    if 1 <= pts_a <= 3 and 1 <= pts_b <= 3:
        mult_a *= 0.92
        mult_b *= 0.92

    return mult_a, mult_b


def compute_improved_xg(team: str, opponent: str, matchday: int) -> tuple:
    """
    Enhanced xG computation with all correction factors.
    Returns (xg_team, xg_opponent, factors_dict).
    """
    base_xg, base_factors = compute_team_xg(team, opponent, matchday)

    # Apply quality gap adjustment
    qg = quality_gap_factor(team, opponent)
    suppression = underdog_suppression(team, opponent)
    upset = world_cup_upset_factor(team, opponent)
    md3_team, md3_opp = matchday3_dynamics(team, opponent, matchday)

    # Fitness
    fitness = full_fitness_assessment(team, matchday)

    adjusted_xg = base_xg * qg * suppression * upset * md3_team * fitness["combined_fitness"]

    # Scale to match tournament average (1.51 goals per team)
    # Our base model produces lower xG, so we calibrate
    tournament_scaling = TOURNAMENT_AVG_GOALS / 2.0 / 1.0  # target 1.51 per team
    adjusted_xg *= tournament_scaling

    adjusted_xg = max(0.25, min(5.0, adjusted_xg))

    factors = {
        "base_xg": base_xg,
        "quality_gap": qg,
        "underdog_suppression": suppression,
        "upset_factor": upset,
        "md3_dynamics": md3_team,
        "fitness": fitness["combined_fitness"],
        "tournament_scaling": tournament_scaling,
        "final_xg": adjusted_xg,
    }

    return adjusted_xg, factors


def build_improved_matrix(xg_a: float, xg_b: float,
                          max_goals: int = 10) -> np.ndarray:
    """
    Score probability matrix using Negative Binomial + Dixon-Coles draw correction.
    """
    matrix = np.zeros((max_goals, max_goals))

    for i in range(max_goals):
        for j in range(max_goals):
            p = nb_pmf(i, xg_a) * nb_pmf(j, xg_b)

            # Dixon-Coles low-score correction
            rho = -0.10  # calibrated for WC2026 draw rate
            if i == 0 and j == 0:
                p *= (1 - xg_a * xg_b * rho)
            elif i == 0 and j == 1:
                p *= (1 + xg_a * rho)
            elif i == 1 and j == 0:
                p *= (1 + xg_b * rho)
            elif i == 1 and j == 1:
                p *= (1 - rho)

            matrix[i][j] = max(0, p)

    # Normalize
    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix


def optimal_bet_improved(team_a: str, team_b: str, matchday: int) -> dict:
    """
    Find optimal score prediction using improved model.
    """
    xg_a, factors_a = compute_improved_xg(team_a, team_b, matchday)
    xg_b, factors_b = compute_improved_xg(team_b, team_a, matchday)

    matrix = build_improved_matrix(xg_a, xg_b)

    # Outcome probabilities
    max_g = matrix.shape[0]
    p_home_win = sum(matrix[i][j] for i in range(max_g)
                     for j in range(max_g) if i > j)
    p_draw = sum(matrix[i][i] for i in range(max_g))
    p_away_win = sum(matrix[i][j] for i in range(max_g)
                     for j in range(max_g) if i < j)

    # Find best score by EV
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

    # Monte Carlo with NB for confidence intervals
    rng = np.random.default_rng(seed=42)
    r_a, p_a = negative_binomial_params(xg_a)
    r_b, p_b = negative_binomial_params(xg_b)
    mc_goals_a = rng.negative_binomial(r_a, p_a, 100_000)
    mc_goals_b = rng.negative_binomial(r_b, p_b, 100_000)

    mc_home_win = np.mean(mc_goals_a > mc_goals_b)
    mc_draw = np.mean(mc_goals_a == mc_goals_b)
    mc_away_win = np.mean(mc_goals_a < mc_goals_b)

    return {
        "team_a": team_a,
        "team_b": team_b,
        "predicted_score": best_score,
        "expected_points": best_ev,
        "p_exact": matrix[best_score[0]][best_score[1]],
        "xg_a": xg_a,
        "xg_b": xg_b,
        "outcome_probs": {
            "team_a_win": round(p_home_win, 3),
            "draw": round(p_draw, 3),
            "team_b_win": round(p_away_win, 3),
        },
        "mc_outcome_probs": {
            "team_a_win": round(mc_home_win, 3),
            "draw": round(mc_draw, 3),
            "team_b_win": round(mc_away_win, 3),
        },
        "top_alternatives": all_scores[:8],
        "factors_a": factors_a,
        "factors_b": factors_b,
        "matrix": matrix,
    }
