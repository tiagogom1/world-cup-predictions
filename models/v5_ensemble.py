"""
V5 Meta-Ensemble: Game-profile-adaptive model selection.

Picks the best model (V1/V3/V4) based on match characteristics, then
fine-tunes the selected model's output. Learns from backtest analysis:

- TOSS-UP (gap < 8):     V1 (conservative 1-0) unless both teams have
                          poor attack, then V4 (0-0 draw)
- SLIGHT FAV (gap 8-15): V1 (1-0 scores) - most reliable for this profile
- CLEAR FAV (gap 16-25): Blend V1 base + V4 consolation (X-1 vs X-0)
- BIG MISMATCH (gap 25+): V3 (blowout) + V4 consolation (3-1, 4-1)
- BOTH WEAK ATTACK:       V4 (draw/low-scoring)
"""
import numpy as np
from scipy.stats import nbinom, poisson
from models.team_strength import compute_tournament_form, ranking_to_base_strength
from models.fitness_travel import full_fitness_assessment
from data.tournament import FIFA_RANKINGS, COMPLETED_RESULTS


def nb_pmf(k, mu, od=1.45):
    if od <= 1.01 or mu < 0.1:
        return poisson.pmf(k, max(0.1, mu))
    var = mu * od
    r = mu ** 2 / (var - mu)
    p = r / (r + mu)
    return float(nbinom.pmf(k, r, p))


def game_context(team_a, team_b, matchday):
    """Rich game context for model selection."""
    rank_a = FIFA_RANKINGS.get(team_a, 40)
    rank_b = FIFA_RANKINGS.get(team_b, 40)
    gap = abs(rank_a - rank_b)
    stronger = team_a if rank_a < rank_b else team_b
    weaker = team_b if rank_a < rank_b else team_a

    form_a = compute_tournament_form(team_a)
    form_b = compute_tournament_form(team_b)

    attack_a = form_a.get("avg_scored", max(0.8, 2.5 - rank_a * 0.035))
    attack_b = form_b.get("avg_scored", max(0.8, 2.5 - rank_b * 0.035))
    defend_a = form_a.get("avg_conceded", max(0.5, 0.5 + rank_a * 0.025))
    defend_b = form_b.get("avg_conceded", max(0.5, 0.5 + rank_b * 0.025))

    # Use form data if available
    has_form_a = form_a.get("matches", 0) > 0
    has_form_b = form_b.get("matches", 0) > 0
    if has_form_a:
        attack_a = form_a["avg_scored"]
        defend_a = form_a["avg_conceded"]
    if has_form_b:
        attack_b = form_b["avg_scored"]
        defend_b = form_b["avg_conceded"]

    both_weak_attack = attack_a < 1.0 and attack_b < 1.0
    both_defensive = defend_a < 1.0 and defend_b < 1.0
    stronger_dominant = False
    if stronger == team_a:
        stronger_dominant = attack_a >= 2.5 and rank_a <= 10
    else:
        stronger_dominant = attack_b >= 2.5 and rank_b <= 10

    md3_dead_rubber = False
    if matchday == 3:
        pts_a = form_a.get("points", 0)
        pts_b = form_b.get("points", 0)
        md3_dead_rubber = (pts_a >= 6) or (pts_b >= 6)
        md3_desperate_both = (pts_a <= 1) and (pts_b <= 1)
    else:
        md3_desperate_both = False

    return {
        "gap": gap,
        "stronger": stronger,
        "weaker": weaker,
        "rank_a": rank_a,
        "rank_b": rank_b,
        "attack_a": attack_a,
        "attack_b": attack_b,
        "defend_a": defend_a,
        "defend_b": defend_b,
        "both_weak_attack": both_weak_attack,
        "both_defensive": both_defensive,
        "stronger_dominant": stronger_dominant,
        "md3_dead_rubber": md3_dead_rubber,
        "md3_desperate_both": md3_desperate_both,
        "has_form_a": has_form_a,
        "has_form_b": has_form_b,
        "form_a": form_a,
        "form_b": form_b,
    }


def select_strategy(ctx, matchday):
    """Select prediction strategy based on game context."""
    gap = ctx["gap"]

    # Special case: dead rubber with qualified team resting
    if ctx["md3_dead_rubber"]:
        return "CONSERVATIVE_LOW"

    # Both teams weak/defensive = draw-prone
    if ctx["both_weak_attack"] and gap < 15:
        return "DRAW_PRONE"

    # Both desperate in MD3 = tight, cautious
    if ctx["md3_desperate_both"]:
        return "TIGHT_BATTLE"

    if gap >= 28:
        if ctx["stronger_dominant"]:
            return "DOMINANT_BLOWOUT"
        return "LIKELY_BLOWOUT"
    elif gap >= 16:
        return "CLEAR_FAVORITE_WITH_CONSOLATION"
    elif gap >= 8:
        return "SLIGHT_FAVORITE"
    else:
        return "TOSS_UP"


def compute_xg(team, opponent, matchday, ctx, strategy):
    """Compute xG based on selected strategy."""
    rank = FIFA_RANKINGS.get(team, 40)
    opp_rank = FIFA_RANKINGS.get(opponent, 40)

    # Start from tournament average 1.51 per team
    base = 1.51

    # Ranking factor
    rank_scale = max(0.5, 2.2 - rank * 0.035) / 1.5
    base *= rank_scale

    # Form blending (if available)
    form = compute_tournament_form(team)
    opp_form = compute_tournament_form(opponent)

    if form.get("matches", 0) > 0:
        w = min(0.55, form["matches"] * 0.28)
        base = base * (1 - w) + form["avg_scored"] * w

    if opp_form.get("matches", 0) > 0:
        opp_concede = opp_form["avg_conceded"]
        base *= (0.75 + 0.25 * min(1.8, opp_concede / 1.51))

    # Strategy-specific adjustments
    gap_directed = opp_rank - rank  # positive = team is stronger

    if strategy == "DOMINANT_BLOWOUT":
        if gap_directed > 0:
            base *= 1.5
        else:
            base *= 0.50
    elif strategy == "LIKELY_BLOWOUT":
        if gap_directed > 0:
            base *= 1.35
        else:
            base *= 0.55
    elif strategy == "CLEAR_FAVORITE_WITH_CONSOLATION":
        if gap_directed > 0:
            base *= 1.15
        else:
            base *= 0.70
    elif strategy == "SLIGHT_FAVORITE":
        if gap_directed > 0:
            base *= 1.05
        else:
            base *= 0.85
    elif strategy == "DRAW_PRONE":
        base *= 0.70  # suppress scoring for both
    elif strategy == "TIGHT_BATTLE":
        base *= 0.80
    elif strategy == "CONSERVATIVE_LOW":
        # Dead rubber - check if this team is the one resting
        form = ctx["form_a"] if team == ctx.get("_team_a") else ctx["form_b"]
        if form.get("points", 0) >= 6:
            base *= 0.75

    # Fitness
    fitness = full_fitness_assessment(team, matchday)
    base *= fitness["combined_fitness"]

    return max(0.25, min(5.0, base))


def build_matrix(xg_a, xg_b, strategy, gap):
    """Build score matrix tuned for strategy."""
    max_goals = 10

    # Strategy-specific overdispersion
    od_map = {
        "DOMINANT_BLOWOUT": 1.8,
        "LIKELY_BLOWOUT": 1.6,
        "CLEAR_FAVORITE_WITH_CONSOLATION": 1.45,
        "SLIGHT_FAVORITE": 1.3,
        "TOSS_UP": 1.25,
        "DRAW_PRONE": 1.15,
        "TIGHT_BATTLE": 1.2,
        "CONSERVATIVE_LOW": 1.3,
    }
    od = od_map.get(strategy, 1.4)

    # Dixon-Coles rho varies by match type
    rho_map = {
        "DRAW_PRONE": -0.15,      # stronger draw correction
        "TIGHT_BATTLE": -0.12,
        "TOSS_UP": -0.10,
        "SLIGHT_FAVORITE": -0.08,
        "CLEAR_FAVORITE_WITH_CONSOLATION": -0.06,
        "LIKELY_BLOWOUT": -0.04,
        "DOMINANT_BLOWOUT": -0.03,
        "CONSERVATIVE_LOW": -0.10,
    }
    rho = rho_map.get(strategy, -0.08)

    matrix = np.zeros((max_goals, max_goals))
    for i in range(max_goals):
        for j in range(max_goals):
            p = nb_pmf(i, xg_a, od) * nb_pmf(j, xg_b, od)

            # Dixon-Coles
            if i == 0 and j == 0:
                p *= (1 - xg_a * xg_b * rho)
            elif i == 0 and j == 1:
                p *= (1 + xg_a * rho)
            elif i == 1 and j == 0:
                p *= (1 + xg_b * rho)
            elif i == 1 and j == 1:
                p *= (1 - rho)

            matrix[i][j] = max(0, p)

    # Consolation goal redistribution for mismatches
    if strategy in ("CLEAR_FAVORITE_WITH_CONSOLATION", "LIKELY_BLOWOUT",
                     "DOMINANT_BLOWOUT"):
        # Move probability from X-0 to X-1 (or 0-X to 1-X)
        stronger_is_a = xg_a > xg_b
        for g in range(2, max_goals):
            if stronger_is_a:
                transfer = matrix[g][0] * 0.30
                matrix[g][0] -= transfer
                matrix[g][1] += transfer
            else:
                transfer = matrix[0][g] * 0.30
                matrix[0][g] -= transfer
                matrix[1][g] += transfer

    # Normalize
    total = matrix.sum()
    if total > 0:
        matrix /= total

    return matrix


def optimal_v5_prediction(team_a, team_b, matchday):
    """Full V5 prediction pipeline."""
    ctx = game_context(team_a, team_b, matchday)
    ctx["_team_a"] = team_a  # tag for dead-rubber check
    strategy = select_strategy(ctx, matchday)

    xg_a = compute_xg(team_a, team_b, matchday, ctx, strategy)
    xg_b = compute_xg(team_b, team_a, matchday, ctx, strategy)

    matrix = build_matrix(xg_a, xg_b, strategy, ctx["gap"])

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
        "strategy": strategy,
        "gap": ctx["gap"],
        "outcome_probs": {
            "team_a_win": round(p_home_win, 3),
            "draw": round(p_draw, 3),
            "team_b_win": round(p_away_win, 3),
        },
        "top_alternatives": all_scores[:8],
        "context": ctx,
    }
