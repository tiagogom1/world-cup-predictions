"""
Stochastic goal-scoring model using Dixon-Coles modification of Poisson.
Adjusts for the known correlation between low-scoring outcomes in football:
draws (0-0, 1-1) are more likely than independent Poisson would suggest.
"""
import numpy as np
from scipy.stats import poisson


def dixon_coles_correction(goals_a: int, goals_b: int,
                           lambda_a: float, lambda_b: float,
                           rho: float = -0.13) -> float:
    """
    Dixon-Coles adjustment factor for low-scoring games.
    rho < 0 means 0-0 and 1-1 draws are boosted relative to pure Poisson.
    """
    if goals_a == 0 and goals_b == 0:
        return 1 - lambda_a * lambda_b * rho
    elif goals_a == 0 and goals_b == 1:
        return 1 + lambda_a * rho
    elif goals_a == 1 and goals_b == 0:
        return 1 + lambda_b * rho
    elif goals_a == 1 and goals_b == 1:
        return 1 - rho
    else:
        return 1.0


def dixon_coles_probability(goals_a: int, goals_b: int,
                            lambda_a: float, lambda_b: float,
                            rho: float = -0.13) -> float:
    """Compute P(goals_a, goals_b) with Dixon-Coles correction."""
    base = poisson.pmf(goals_a, lambda_a) * poisson.pmf(goals_b, lambda_b)
    correction = dixon_coles_correction(goals_a, goals_b,
                                        lambda_a, lambda_b, rho)
    return base * correction


def build_score_matrix_dc(lambda_a: float, lambda_b: float,
                          max_goals: int = 10, rho: float = -0.13) -> np.ndarray:
    """Build full score probability matrix with Dixon-Coles correction."""
    matrix = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        for j in range(max_goals):
            matrix[i][j] = dixon_coles_probability(i, j, lambda_a, lambda_b, rho)

    # Normalize to ensure probabilities sum to ~1
    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix


def compute_outcome_probs(matrix: np.ndarray) -> dict:
    """Compute win/draw/loss probabilities from score matrix."""
    max_g = matrix.shape[0]
    p_home_win = sum(matrix[i][j] for i in range(max_g)
                     for j in range(max_g) if i > j)
    p_draw = sum(matrix[i][i] for i in range(max_g))
    p_away_win = sum(matrix[i][j] for i in range(max_g)
                     for j in range(max_g) if i < j)
    return {
        "p_home_win": p_home_win,
        "p_draw": p_draw,
        "p_away_win": p_away_win,
    }


def optimal_bet_dc(lambda_a: float, lambda_b: float,
                   rho: float = -0.13) -> dict:
    """
    Find the optimal score prediction using Dixon-Coles model.
    Maximizes EV under scoring: 3pts exact, 1pt correct outcome.
    """
    matrix = build_score_matrix_dc(lambda_a, lambda_b, rho=rho)
    outcomes = compute_outcome_probs(matrix)

    best_score = (0, 0)
    best_ev = -1
    all_scores = []

    for i in range(min(7, matrix.shape[0])):
        for j in range(min(7, matrix.shape[1])):
            p_exact = matrix[i][j]
            if i > j:
                p_outcome = outcomes["p_home_win"]
            elif i == j:
                p_outcome = outcomes["p_draw"]
            else:
                p_outcome = outcomes["p_away_win"]

            ev = 3 * p_exact + 1 * (p_outcome - p_exact)
            all_scores.append((i, j, ev, p_exact, p_outcome))

            if ev > best_ev:
                best_ev = ev
                best_score = (i, j)

    all_scores.sort(key=lambda x: -x[2])

    return {
        "predicted_score": best_score,
        "expected_points": best_ev,
        "p_exact": matrix[best_score[0]][best_score[1]],
        "matrix": matrix,
        "outcomes": outcomes,
        "top_alternatives": all_scores[:5],
    }
