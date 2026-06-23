"""
V4 Calibrated Model - addresses the three biggest blind spots:

1. CONSOLATION GOALS: Blowouts are often 3-1, 4-1 not 3-0, 4-0
   - In this WC: 3-1 appeared 4x, 4-1 appeared 3x, 5-1 appeared 2x
   - vs 3-0 only 3x and 4-0 only 2x
   - Weaker teams score a late/early consolation in ~60% of mismatches

2. DRAW IDENTIFICATION: 1-1 is the #1 most common score (7x = 15%)
   - Matches between teams ranked 15-35 are very draw-prone
   - Opening matches (MD1) are more cautious
   - Only predict draws when the EV math actually supports it

3. BIVARIATE CORRELATION: Goals aren't independent. When favorite
   scores 3+, the trailing team plays more open and often scores 1.
   Standard Poisson/NB assumes independence, which misses this.
"""
import numpy as np
from scipy.stats import nbinom, poisson
from models.team_strength import compute_tournament_form, ranking_to_base_strength
from models.fitness_travel import full_fitness_assessment
from data.tournament import FIFA_RANKINGS, COMPLETED_RESULTS


# Observed consolation goal rates in this tournament
# When favorite scores 3+, how often does underdog score at least 1?
# Data: 7-1, 5-1, 4-2, 6-0, 4-1x3, 3-1x4, 5-0x2, 3-0x3, 4-0x2, 3-2
# Underdog scored 1+: 7-1, 5-1, 4-2, 4-1x3, 3-1x4, 3-2 = 11 matches
# Underdog scored 0: 6-0, 5-0x2, 3-0x3, 4-0x2 = 8 matches
# Rate: 11/19 = 57.9%
CONSOLATION_GOAL_RATE = 0.58


def nb_pmf(k, mu, overdispersion=1.45):
    """Negative Binomial PMF."""
    if overdispersion <= 1.01 or mu < 0.1:
        return poisson.pmf(k, max(0.1, mu))
    var = mu * overdispersion
    r = mu ** 2 / (var - mu)
    p = r / (r + mu)
    return float(nbinom.pmf(k, r, p))


def classify_match(team_a, team_b, matchday):
    """Classify match into profile with calibrated parameters."""
    rank_a = FIFA_RANKINGS.get(team_a, 40)
    rank_b = FIFA_RANKINGS.get(team_b, 40)
    gap = abs(rank_a - rank_b)
    stronger = team_a if rank_a < rank_b else team_b
    weaker = team_b if rank_a < rank_b else team_a

    form_a = compute_tournament_form(team_a)
    form_b = compute_tournament_form(team_b)

    # Form-based scoring rate (if available, else use ranking proxy)
    if form_a.get("matches", 0) > 0:
        attack_a = form_a["avg_scored"]
        defend_a = form_a["avg_conceded"]
    else:
        attack_a = max(0.8, 2.5 - rank_a * 0.035)
        defend_a = max(0.5, 0.5 + rank_a * 0.025)

    if form_b.get("matches", 0) > 0:
        attack_b = form_b["avg_scored"]
        defend_b = form_b["avg_conceded"]
    else:
        attack_b = max(0.8, 2.5 - rank_b * 0.035)
        defend_b = max(0.5, 0.5 + rank_b * 0.025)

    return {
        "gap": gap,
        "stronger": stronger,
        "weaker": weaker,
        "rank_a": rank_a,
        "rank_b": rank_b,
        "attack_a": attack_a,
        "defend_a": defend_a,
        "attack_b": attack_b,
        "defend_b": defend_b,
    }


def compute_v4_xg(team, opponent, matchday, match_info):
    """
    Compute xG calibrated to tournament's 3.02 goals/match average.
    Uses form data when available, ranking-based priors otherwise.
    """
    rank = FIFA_RANKINGS.get(team, 40)
    opp_rank = FIFA_RANKINGS.get(opponent, 40)

    # Base from ranking (calibrated: rank 1 → ~2.1, rank 48 → ~0.5)
    base = max(0.45, 2.3 - rank * 0.038)

    form = compute_tournament_form(team)
    opp_form = compute_tournament_form(opponent)

    # Form adjustment with Bayesian-style blending
    if form.get("matches", 0) > 0:
        form_weight = min(0.6, form["matches"] * 0.3)
        form_scoring = form["avg_scored"]
        base = base * (1 - form_weight) + form_scoring * form_weight

    # Opponent defensive adjustment
    if opp_form.get("matches", 0) > 0:
        opp_concede = opp_form["avg_conceded"]
        # If opponent concedes a lot, boost our xG
        opp_factor = 0.7 + 0.3 * min(2.0, opp_concede / 1.51)
        base *= opp_factor
    else:
        # Use ranking as defensive proxy
        opp_def = max(0.7, 1.3 - opp_rank * 0.012)
        base *= (2.0 - opp_def)

    # Quality gap scaling
    gap = opp_rank - rank  # positive = we're stronger
    if gap > 25:
        base *= 1.35
    elif gap > 15:
        base *= 1.15
    elif gap < -25:
        base *= 0.65
    elif gap < -15:
        base *= 0.80

    # MD3 dynamics
    if matchday == 3 and form.get("matches", 0) >= 2:
        pts = form.get("points", 0)
        if pts >= 6:
            base *= 0.82  # squad rotation
        elif pts == 0:
            base *= 0.95  # demoralized but desperate

    # Fitness
    fitness = full_fitness_assessment(team, matchday)
    base *= fitness["combined_fitness"]

    return max(0.30, min(5.0, base))


def build_v4_matrix(xg_a, xg_b, gap, max_goals=10):
    """
    Build score probability matrix with:
    1. Negative Binomial (overdispersion 1.45)
    2. Dixon-Coles draw correction
    3. Consolation goal correlation (bivariate adjustment)
    """
    # Overdispersion varies by match type
    if gap > 25:
        od = 1.7  # blowouts have high variance
    elif gap > 15:
        od = 1.5
    else:
        od = 1.3  # tight games have lower variance

    matrix = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        for j in range(max_goals):
            p = nb_pmf(i, xg_a, od) * nb_pmf(j, xg_b, od)

            # Dixon-Coles correction (rho calibrated for 30% draw rate)
            rho = -0.09
            if i == 0 and j == 0:
                p *= (1 - xg_a * xg_b * rho)
            elif i == 0 and j == 1:
                p *= (1 + xg_a * rho)
            elif i == 1 and j == 0:
                p *= (1 + xg_b * rho)
            elif i == 1 and j == 1:
                p *= (1 - rho)

            matrix[i][j] = max(0, p)

    # ── Consolation goal adjustment ──
    # Redistribute probability from X-0 to X-1 for mismatches
    if gap > 12:
        # Determine which team is stronger (lower rank = stronger)
        # For matrix: rows = team_a goals, cols = team_b goals
        for goals_strong in range(3, max_goals):
            # Transfer some probability from (strong_goals, 0) to (strong_goals, 1)
            # and from (strong_goals-1, 0) to (strong_goals, 1)
            p_clean = matrix[goals_strong][0]
            transfer = p_clean * 0.35  # move 35% of clean sheet prob to 1-goal
            matrix[goals_strong][0] -= transfer
            matrix[goals_strong][1] += transfer

        # Same for columns if team_b is stronger
        if xg_b > xg_a:
            for goals_strong in range(3, max_goals):
                p_clean = matrix[0][goals_strong]
                transfer = p_clean * 0.35
                matrix[0][goals_strong] -= transfer
                matrix[1][goals_strong] += transfer

    # Normalize
    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix


def optimal_v4_prediction(team_a, team_b, matchday):
    """Full V4 prediction."""
    match_info = classify_match(team_a, team_b, matchday)

    xg_a = compute_v4_xg(team_a, team_b, matchday, match_info)
    xg_b = compute_v4_xg(team_b, team_a, matchday, match_info)

    gap = match_info["gap"]

    # Use directional gap (positive = team_a is stronger)
    directed_gap = match_info["rank_b"] - match_info["rank_a"]
    matrix = build_v4_matrix(xg_a, xg_b, abs(directed_gap))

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
        "gap": gap,
        "match_profile": match_info,
        "outcome_probs": {
            "team_a_win": round(p_home_win, 3),
            "draw": round(p_draw, 3),
            "team_b_win": round(p_away_win, 3),
        },
        "top_alternatives": all_scores[:8],
        "matrix": matrix,
    }
