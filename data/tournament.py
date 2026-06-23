"""
World Cup 2026 tournament data: groups, results, venues, FIFA rankings.
Data sourced from FIFA, ESPN, and multiple sports outlets as of June 23, 2026.
"""

GROUPS = {
    "A": ["Mexico", "South Korea", "South Africa", "Czechia"],
    "B": ["Canada", "Switzerland", "Bosnia and Herzegovina", "Qatar"],
    "C": ["Brazil", "Morocco", "Scotland", "Haiti"],
    "D": ["United States", "Australia", "Paraguay", "Türkiye"],
    "E": ["Germany", "Ivory Coast", "Ecuador", "Curaçao"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Uruguay", "Saudi Arabia", "Cape Verde"],
    "I": ["France", "Norway", "Senegal", "Iraq"],
    "J": ["Argentina", "Austria", "Algeria", "Jordan"],
    "K": ["Portugal", "Colombia", "DR Congo", "Uzbekistan"],
    "L": ["England", "Ghana", "Croatia", "Panama"],
}

# FIFA rankings (June 11, 2026 update)
FIFA_RANKINGS = {
    "Argentina": 1, "Spain": 2, "France": 3, "England": 4, "Portugal": 5,
    "Brazil": 6, "Netherlands": 7, "Belgium": 8, "Germany": 9, "Colombia": 10,
    "Italy": 11, "Uruguay": 12, "Japan": 13, "Mexico": 14, "Croatia": 15,
    "Morocco": 16, "United States": 17, "Switzerland": 18, "Iran": 19,
    "Türkiye": 20, "South Korea": 21, "Senegal": 22, "Austria": 23,
    "Australia": 24, "Ecuador": 25, "Scotland": 26, "Norway": 27,
    "Egypt": 28, "Sweden": 29, "Canada": 30, "DR Congo": 31,
    "Algeria": 32, "Saudi Arabia": 33, "Panama": 34, "Ivory Coast": 35,
    "Ghana": 36, "Iraq": 37, "Cape Verde": 38, "Paraguay": 39,
    "Tunisia": 40, "Jordan": 41, "New Zealand": 42, "Haiti": 43,
    "Czechia": 44, "Uzbekistan": 45, "Qatar": 46,
    "Bosnia and Herzegovina": 47, "Curaçao": 48,
}

# Completed match results: (team_a, team_b, score_a, score_b, matchday, date)
COMPLETED_RESULTS = [
    # ── Matchday 1 ──
    # Group A - June 11
    ("Mexico", "South Africa", 2, 0, 1, "2026-06-11"),
    ("South Korea", "Czechia", 2, 1, 1, "2026-06-11"),
    # Group B - June 12
    ("Canada", "Bosnia and Herzegovina", 1, 1, 1, "2026-06-12"),
    ("Switzerland", "Qatar", 1, 1, 1, "2026-06-12"),
    # Group C - June 13
    ("Brazil", "Morocco", 1, 1, 1, "2026-06-13"),
    ("Scotland", "Haiti", 1, 0, 1, "2026-06-13"),
    # Group D - June 12/13
    ("United States", "Paraguay", 4, 1, 1, "2026-06-12"),
    ("Australia", "Türkiye", 2, 0, 1, "2026-06-13"),
    # Group E - June 14
    ("Germany", "Curaçao", 7, 1, 1, "2026-06-14"),
    ("Ivory Coast", "Ecuador", 1, 0, 1, "2026-06-14"),
    # Group F - June 14
    ("Netherlands", "Japan", 2, 2, 1, "2026-06-14"),
    ("Sweden", "Tunisia", 5, 1, 1, "2026-06-14"),
    # Group G - June 15
    ("Belgium", "Egypt", 1, 1, 1, "2026-06-15"),
    ("Iran", "New Zealand", 2, 2, 1, "2026-06-15"),
    # Group H - June 15
    ("Spain", "Cape Verde", 0, 0, 1, "2026-06-15"),
    ("Saudi Arabia", "Uruguay", 1, 1, 1, "2026-06-15"),
    # Group I - June 16
    ("France", "Senegal", 3, 1, 1, "2026-06-16"),
    ("Norway", "Iraq", 4, 1, 1, "2026-06-16"),
    # Group J - June 16
    ("Argentina", "Algeria", 3, 0, 1, "2026-06-16"),
    ("Austria", "Jordan", 3, 1, 1, "2026-06-16"),
    # Group K - June 17
    ("Portugal", "DR Congo", 1, 1, 1, "2026-06-17"),
    ("Colombia", "Uzbekistan", 3, 1, 1, "2026-06-17"),
    # Group L - June 17
    ("England", "Croatia", 4, 2, 1, "2026-06-17"),
    ("Ghana", "Panama", 1, 0, 1, "2026-06-17"),

    # ── Matchday 2 ──
    # Group A - June 18
    ("Czechia", "South Africa", 1, 1, 2, "2026-06-18"),
    ("Mexico", "South Korea", 1, 0, 2, "2026-06-18"),
    # Group B - June 18
    ("Switzerland", "Bosnia and Herzegovina", 4, 1, 2, "2026-06-18"),
    ("Canada", "Qatar", 6, 0, 2, "2026-06-18"),
    # Group C - June 19
    ("Morocco", "Scotland", 1, 0, 2, "2026-06-19"),
    ("Brazil", "Haiti", 3, 0, 2, "2026-06-19"),
    # Group D - June 19
    ("United States", "Australia", 2, 0, 2, "2026-06-19"),
    ("Paraguay", "Türkiye", 1, 0, 2, "2026-06-19"),
    # Group E - June 20
    ("Germany", "Ivory Coast", 2, 1, 2, "2026-06-20"),
    ("Ecuador", "Curaçao", 0, 0, 2, "2026-06-20"),
    # Group F - June 20
    ("Netherlands", "Sweden", 5, 1, 2, "2026-06-20"),
    ("Japan", "Tunisia", 4, 0, 2, "2026-06-20"),
    # Group G - June 21
    ("Belgium", "Iran", 0, 0, 2, "2026-06-21"),
    ("Egypt", "New Zealand", 3, 1, 2, "2026-06-21"),
    # Group H - June 21
    ("Spain", "Saudi Arabia", 4, 0, 2, "2026-06-21"),
    ("Uruguay", "Cape Verde", 2, 2, 2, "2026-06-21"),
    # Group I - June 22
    ("France", "Iraq", 3, 0, 2, "2026-06-22"),
    ("Norway", "Senegal", 3, 2, 2, "2026-06-22"),
    # Group J - June 22
    ("Argentina", "Austria", 2, 0, 2, "2026-06-22"),
    ("Algeria", "Jordan", 2, 1, 2, "2026-06-22"),
    # Group K - June 23
    ("Portugal", "Uzbekistan", 5, 0, 2, "2026-06-23"),
    # Group L - June 23
    ("England", "Ghana", 0, 0, 2, "2026-06-23"),
]

# Remaining group stage matches (matchday 2 still in progress + all matchday 3)
REMAINING_MATCHES = [
    # ── Matchday 2 (still today June 23) ──
    # Group K
    ("Colombia", "DR Congo", 2, "2026-06-23", "K"),
    # Group L
    ("Croatia", "Panama", 2, "2026-06-23", "L"),

    # ── Matchday 3 ──
    # Group A - June 24
    ("Czechia", "Mexico", 3, "2026-06-24", "A"),
    ("South Africa", "South Korea", 3, "2026-06-24", "A"),
    # Group B - June 24
    ("Switzerland", "Canada", 3, "2026-06-24", "B"),
    ("Bosnia and Herzegovina", "Qatar", 3, "2026-06-24", "B"),
    # Group C - June 24
    ("Scotland", "Brazil", 3, "2026-06-24", "C"),
    ("Morocco", "Haiti", 3, "2026-06-24", "C"),
    # Group D - June 25
    ("Türkiye", "United States", 3, "2026-06-25", "D"),
    ("Paraguay", "Australia", 3, "2026-06-25", "D"),
    # Group E - June 25
    ("Ecuador", "Germany", 3, "2026-06-25", "E"),
    ("Curaçao", "Ivory Coast", 3, "2026-06-25", "E"),
    # Group F - June 25
    ("Japan", "Sweden", 3, "2026-06-25", "F"),
    ("Tunisia", "Netherlands", 3, "2026-06-25", "F"),
    # Group G - June 26
    ("Egypt", "Iran", 3, "2026-06-26", "G"),
    ("New Zealand", "Belgium", 3, "2026-06-26", "G"),
    # Group H - June 26
    ("Cape Verde", "Saudi Arabia", 3, "2026-06-26", "H"),
    ("Uruguay", "Spain", 3, "2026-06-26", "H"),
    # Group I - June 26
    ("Norway", "France", 3, "2026-06-26", "I"),
    ("Senegal", "Iraq", 3, "2026-06-26", "I"),
    # Group J - June 27
    ("Algeria", "Austria", 3, "2026-06-27", "J"),
    ("Jordan", "Argentina", 3, "2026-06-27", "J"),
    # Group K - June 27
    ("Colombia", "Portugal", 3, "2026-06-27", "K"),
    ("DR Congo", "Uzbekistan", 3, "2026-06-27", "K"),
    # Group L - June 27
    ("Panama", "England", 3, "2026-06-27", "L"),
    ("Croatia", "Ghana", 3, "2026-06-27", "L"),
]

# Venue locations for travel/fitness analysis
VENUES = {
    # Group A
    "Mexico": "Mexico City",
    "South Africa": "Mexico City",
    "South Korea": "Mexico City",
    "Czechia": "Mexico City",
    # Group B
    "Canada": "Vancouver",
    "Switzerland": "Vancouver",
    "Bosnia and Herzegovina": "Vancouver",
    "Qatar": "Vancouver",
    # Group C
    "Brazil": "Los Angeles",
    "Morocco": "Los Angeles",
    "Scotland": "Los Angeles",
    "Haiti": "Los Angeles",
    # Group D
    "United States": "Los Angeles",
    "Australia": "Los Angeles",
    "Paraguay": "Los Angeles",
    "Türkiye": "Los Angeles",
    # Group E
    "Germany": "Atlanta",
    "Ivory Coast": "Atlanta",
    "Ecuador": "Atlanta",
    "Curaçao": "Atlanta",
    # Group F
    "Netherlands": "Seattle",
    "Japan": "Seattle",
    "Sweden": "Seattle",
    "Tunisia": "Seattle",
    # Group G
    "Belgium": "Los Angeles",
    "Egypt": "Los Angeles",
    "Iran": "Los Angeles",
    "New Zealand": "Los Angeles",
    # Group H
    "Spain": "Dallas",
    "Uruguay": "Dallas",
    "Saudi Arabia": "Dallas",
    "Cape Verde": "Dallas",
    # Group I
    "France": "New York",
    "Norway": "New York",
    "Senegal": "New York",
    "Iraq": "New York",
    # Group J
    "Argentina": "Dallas",
    "Austria": "Kansas City",
    "Algeria": "Kansas City",
    "Jordan": "Dallas",
    # Group K
    "Portugal": "Houston",
    "Colombia": "Guadalajara",
    "DR Congo": "Atlanta",
    "Uzbekistan": "Houston",
    # Group L
    "England": "Boston",
    "Ghana": "Boston",
    "Croatia": "Toronto",
    "Panama": "Toronto",
}

# Travel distances from home country to venue (approximate hours of flight)
TRAVEL_HOURS = {
    "Mexico": 0, "South Africa": 18, "South Korea": 14, "Czechia": 12,
    "Canada": 0, "Switzerland": 11, "Bosnia and Herzegovina": 12, "Qatar": 16,
    "Brazil": 11, "Morocco": 11, "Scotland": 10, "Haiti": 4,
    "United States": 0, "Australia": 16, "Paraguay": 12, "Türkiye": 13,
    "Germany": 10, "Ivory Coast": 12, "Ecuador": 6, "Curaçao": 5,
    "Netherlands": 10, "Japan": 10, "Sweden": 10, "Tunisia": 12,
    "Belgium": 11, "Egypt": 14, "Iran": 15, "New Zealand": 17,
    "Spain": 9, "Uruguay": 11, "Saudi Arabia": 15, "Cape Verde": 9,
    "France": 8, "Norway": 9, "Senegal": 10, "Iraq": 14,
    "Argentina": 12, "Austria": 10, "Algeria": 10, "Jordan": 13,
    "Portugal": 9, "Colombia": 4, "DR Congo": 14, "Uzbekistan": 15,
    "England": 7, "Ghana": 11, "Croatia": 10, "Panama": 4,
}

# Climate adaptation penalty (0 = comfortable, higher = harder to adapt)
# Based on summer conditions in host cities vs home country climate
CLIMATE_PENALTY = {
    "Mexico": 0.0, "South Africa": 0.02, "South Korea": 0.01, "Czechia": 0.01,
    "Canada": 0.0, "Switzerland": 0.0, "Bosnia and Herzegovina": 0.0, "Qatar": 0.03,
    "Brazil": 0.01, "Morocco": 0.01, "Scotland": 0.01, "Haiti": 0.0,
    "United States": 0.0, "Australia": 0.02, "Paraguay": 0.01, "Türkiye": 0.01,
    "Germany": 0.0, "Ivory Coast": 0.01, "Ecuador": 0.02, "Curaçao": 0.0,
    "Netherlands": 0.0, "Japan": 0.01, "Sweden": 0.0, "Tunisia": 0.01,
    "Belgium": 0.0, "Egypt": 0.01, "Iran": 0.01, "New Zealand": 0.03,
    "Spain": 0.0, "Uruguay": 0.01, "Saudi Arabia": 0.01, "Cape Verde": 0.01,
    "France": 0.0, "Norway": 0.01, "Senegal": 0.01, "Iraq": 0.02,
    "Argentina": 0.01, "Austria": 0.0, "Algeria": 0.01, "Jordan": 0.01,
    "Portugal": 0.0, "Colombia": 0.0, "DR Congo": 0.02, "Uzbekistan": 0.02,
    "England": 0.0, "Ghana": 0.01, "Croatia": 0.0, "Panama": 0.0,
}
