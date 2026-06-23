"""
Fitness and travel impact analysis.
Evaluates how travel distance, jet lag, altitude, climate, and match congestion
affect team performance in the World Cup.
"""
from data.tournament import (
    TRAVEL_HOURS, CLIMATE_PENALTY, COMPLETED_RESULTS, VENUES
)

# Altitude of host cities (meters above sea level)
CITY_ALTITUDE = {
    "Mexico City": 2240, "Vancouver": 0, "Los Angeles": 71,
    "Atlanta": 320, "Seattle": 56, "Dallas": 131,
    "New York": 10, "Kansas City": 247, "Houston": 15,
    "Guadalajara": 1566, "Boston": 6, "Toronto": 76,
    "San Francisco": 16, "Miami": 2, "Philadelphia": 12,
}

# Teams accustomed to high altitude
ALTITUDE_ADAPTED = {
    "Mexico", "Colombia", "Ecuador", "Bolivia",
}


def altitude_impact(team: str, venue_city: str) -> float:
    """
    Returns altitude penalty multiplier (1.0 = no impact, <1.0 = penalized).
    Teams from low altitude playing in Mexico City suffer most.
    """
    alt = CITY_ALTITUDE.get(venue_city, 100)
    if alt < 500:
        return 1.0

    if team in ALTITUDE_ADAPTED:
        return 1.0

    # Penalty scales with altitude above 1000m
    if alt > 1500:
        return 0.96
    elif alt > 1000:
        return 0.98
    return 1.0


def jet_lag_impact(team: str, matchday: int) -> float:
    """
    Jet lag recovery model. Teams generally need 1 day per timezone crossed.
    By matchday 2-3, most teams have adapted.
    """
    hours = TRAVEL_HOURS.get(team, 10)
    timezones_crossed = hours // 2  # rough approximation

    if matchday >= 2:
        recovery = min(1.0, 0.5 + matchday * 0.25)
    else:
        recovery = 0.3

    residual_lag = timezones_crossed * 0.005 * (1 - recovery)
    return 1.0 - residual_lag


def match_congestion_factor(team: str, matchday: int) -> float:
    """
    Teams playing 3 matches in ~10 days experience physical toll.
    Teams with intense previous matches (high-scoring, extra effort) are more affected.
    """
    if matchday <= 1:
        return 1.0

    total_goals_involved = 0
    matches_played = 0
    for home, away, gs_h, gs_a, md, _ in COMPLETED_RESULTS:
        if (home == team or away == team) and md < matchday:
            total_goals_involved += gs_h + gs_a
            matches_played += 1

    if matches_played == 0:
        return 1.0

    # High-intensity matches (many goals, likely lots of running) cause more fatigue
    intensity = total_goals_involved / matches_played
    fatigue = 0.01 * matches_played + 0.005 * max(0, intensity - 2)

    return 1.0 - fatigue


def full_fitness_assessment(team: str, matchday: int) -> dict:
    """
    Comprehensive fitness assessment combining all factors.
    """
    venue_city = VENUES.get(team, "New York")

    alt = altitude_impact(team, venue_city)
    jet = jet_lag_impact(team, matchday)
    congestion = match_congestion_factor(team, matchday)
    climate = 1.0 - CLIMATE_PENALTY.get(team, 0.01)

    combined = alt * jet * congestion * climate

    return {
        "team": team,
        "matchday": matchday,
        "altitude_factor": alt,
        "jet_lag_factor": jet,
        "congestion_factor": congestion,
        "climate_factor": climate,
        "combined_fitness": combined,
        "venue": venue_city,
    }
