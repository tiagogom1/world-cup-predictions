"""
World Cup 2026 Round of 32 bracket structure.
The bracket is pre-determined by FIFA based on group positions.
Third-place allocation depends on which 8 groups send a 3rd-place qualifier.
"""

# Round of 32 bracket: (match_num, team_slot_1, team_slot_2, date, venue)
# Slots use format: "1A" = winner Group A, "2B" = runner-up Group B, "3ABCDF" = best 3rd from those groups
ROUND_OF_32_BRACKET = [
    (73, "2A", "2B", "2026-06-28", "Los Angeles"),
    (74, "1E", "3ABCDF", "2026-06-29", "Foxborough"),
    (75, "1F", "2C", "2026-06-30", "Guadalajara"),
    (76, "1C", "2F", "2026-06-29", "Houston"),
    (77, "1I", "3CDFGH", "2026-06-30", "New Jersey"),
    (78, "2E", "2I", "2026-06-30", "Arlington"),
    (79, "1A", "3CEFHI", "2026-07-01", "Mexico City"),
    (80, "1L", "3EHIJK", "2026-07-01", "Atlanta"),
    (81, "1D", "3BEFIJ", "2026-07-01", "San Francisco"),
    (82, "1G", "3AEHIJ", "2026-07-01", "Seattle"),
    (83, "2K", "2L", "2026-07-02", "Toronto"),
    (84, "1H", "2J", "2026-07-02", "Los Angeles"),
    (85, "1B", "3EFGIJ", "2026-07-02", "Vancouver"),
    (86, "1J", "2H", "2026-07-02", "Miami"),
    (87, "1K", "3DEIJL", "2026-07-02", "Kansas City"),
    (88, "2D", "2G", "2026-07-03", "Dallas"),
]

# FIFA third-place allocation table (simplified: maps the set of qualifying
# 3rd-place groups to their bracket positions)
# The actual FIFA table has 495 combinations; here we map the most likely
# scenarios based on current standings
# Format: frozenset of qualifying groups -> {bracket_slot: group_letter}
# bracket_slot keys match the "3XXXXX" patterns above
THIRD_PLACE_ALLOCATION = {
    # If 3rd-place qualifiers come from groups A,B,C,D,E,F,G,H
    # (most likely based on current standings):
    "3ABCDF": None,   # allocated at runtime based on qualifying groups
    "3CDFGH": None,
    "3CEFHI": None,
    "3EHIJK": None,
    "3BEFIJ": None,
    "3AEHIJ": None,
    "3EFGIJ": None,
    "3DEIJL": None,
}
