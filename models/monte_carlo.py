"""
Monte Carlo simulation engine for match score prediction.
Uses Poisson distribution for goal scoring, calibrated by team strength model.
Runs N simulations per match and finds the optimal score prediction.
"""
import numpy as np
from scipy.stats import poisson
from models.team_strength import compute_team_xg

N_SIMULATIONS = 100_000


def simulate_match(team_a: str, team_b: str, matchday: int,
                   n_sims: int = N_SIMULATIONS) -> dict:
    """
    Run Monte Carlo simulation for a single match.
    Returns distribution of scores and optimal betting prediction.
    """
    xg_a, factors_a = compute_team_xg(team_a, team_b, matchday)
    xg_b, factors_b = compute_team_xg(team_b, team_a, matchday)

    # Simulate goals using Poisson distribution
    rng = np.random.default_rng(seed=42)
    goals_a = rng.poisson(xg_a, n_sims)
    goals_b = rng.poisson(xg_b, n_sims)

    # Cap at 9 goals per team for score matrix
    max_goals = 10
    score_matrix = np.zeros((max_goals, max_goals))
    for ga, gb in zip(goals_a, goals_b):
        ga_c = min(ga, max_goals - 1)
        gb_c = min(gb, max_goals - 1)
        score_matrix[ga_c][gb_c] += 1
    score_matrix /= n_sims

    # Also compute analytical Poisson probabilities for comparison
    analytical_matrix = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        for j in range(max_goals):
            analytical_matrix[i][j] = (poisson.pmf(i, xg_a) *
                                       poisson.pmf(j, xg_b))

    # Outcome probabilities
    team_a_wins = np.sum(goals_a > goals_b) / n_sims
    draws = np.sum(goals_a == goals_b) / n_sims
    team_b_wins = np.sum(goals_a < goals_b) / n_sims

    return {
        "team_a": team_a,
        "team_b": team_b,
        "xg_a": xg_a,
        "xg_b": xg_b,
        "score_matrix": score_matrix,
        "analytical_matrix": analytical_matrix,
        "p_team_a_win": team_a_wins,
        "p_draw": draws,
        "p_team_b_win": team_b_wins,
        "factors_a": factors_a,
        "factors_b": factors_b,
        "goals_a_samples": goals_a,
        "goals_b_samples": goals_b,
    }


def optimal_prediction(sim_result: dict) -> dict:
    """
    Find the score prediction that maximizes expected points.
    Scoring: 3 points for exact score, 1 point for correct outcome.

    For each candidate score (i, j), expected points =
        3 * P(exact score = i-j) + 1 * P(correct outcome matching i vs j)

    The "correct outcome" bonus only counts when the outcome matches
    but the exact score doesn't.
    """
    matrix = sim_result["analytical_matrix"]
    max_goals = matrix.shape[0]

    best_score = (0, 0)
    best_ev = -1

    for i in range(max_goals):
        for j in range(max_goals):
            p_exact = matrix[i][j]

            # Probability of same outcome (win/draw/loss) as predicted
            if i > j:  # predicted: team A wins
                p_outcome = sim_result["p_team_a_win"]
            elif i == j:  # predicted: draw
                p_outcome = sim_result["p_draw"]
            else:  # predicted: team B wins
                p_outcome = sim_result["p_team_b_win"]

            # EV = 3 * P(exact) + 1 * P(correct outcome but not exact)
            ev = 3 * p_exact + 1 * (p_outcome - p_exact)

            if ev > best_ev:
                best_ev = ev
                best_score = (i, j)

    # Also find top 5 alternatives
    all_scores = []
    for i in range(min(6, max_goals)):
        for j in range(min(6, max_goals)):
            p_exact = matrix[i][j]
            if i > j:
                p_outcome = sim_result["p_team_a_win"]
            elif i == j:
                p_outcome = sim_result["p_draw"]
            else:
                p_outcome = sim_result["p_team_b_win"]
            ev = 3 * p_exact + 1 * (p_outcome - p_exact)
            all_scores.append((i, j, ev, p_exact, p_outcome))

    all_scores.sort(key=lambda x: -x[2])

    return {
        "predicted_score": best_score,
        "expected_points": best_ev,
        "p_exact": matrix[best_score[0]][best_score[1]],
        "top_alternatives": all_scores[:5],
    }
