import numpy as np
from collections import defaultdict
from model import FEATURES

# 2026 World Cup Groups 
# 48 teams, 12 groups of 4
# Top 2 from each group + best 8 third-place teams = 32 in knockouts
WC_2026_GROUPS = {
    "A": ["Mexico", "South Africa", "South Korea", "Czech Republic"],
    "B": ["Canada", "Bosnia and Herzegovina", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curacao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}


def _get_stats(team, team_history):
    """Pull current form and goal stats from rolling history."""
    h = list(team_history.get(team, []))
    if not h:
        return 0.5, 1.3, 1.3 # form, scored, conceded
    last5 = h[-5:]
    form = sum(1 for e in last5 if e[2]) / len(last5)
    scored = sum(e[0] for e in h) / len(h)
    conceded = sum(e[1] for e in h) / len(h)
    return form, scored, conceded


def predict_match(model, le, elo_ratings, team_history, team_a, team_b):
    """
    Returns (P(A wins), P(draw), P(B wins)).
    World Cup matches are always at neutral venues.
    """
    import pandas as pd

    elo_a = elo_ratings.get(team_a, 1500.0)
    elo_b = elo_ratings.get(team_b, 1500.0)
    fa, sa, ca = _get_stats(team_a, team_history)
    fb, sb, cb = _get_stats(team_b, team_history)

    feat = pd.DataFrame([{
        "elo_diff": elo_a - elo_b,
        "home_elo": elo_a,
        "away_elo": elo_b,
        "home_form": fa,
        "away_form": fb,
        "form_diff": fa - fb,
        "home_scored": sa,
        "home_conceded": ca,
        "away_scored": sb,
        "away_conceded": cb,
        "home_attack_edge": sa - cb,
        "away_attack_edge": sb - ca,
        "is_neutral": 1, # World Cup always neutral
    }])[FEATURES]

    proba = model.predict_proba(feat)[0]
    proba = proba / proba.sum() # renormalize in case of rounding issues
    class_map = dict(zip(le.classes_, proba))
    return class_map["home_win"], class_map["draw"], class_map["away_win"]


def _simulate_group(teams, model, le, elo_ratings, team_history):
    """Round robin. Returns teams sorted by points -> GD -> GF."""
    pts = defaultdict(int)
    gd = defaultdict(int)
    gf = defaultdict(int)

    for i in range(len(teams)):
        for j in range(i + 1, len(teams)):
            a, b = teams[i], teams[j]
            pw, pd_, pl = predict_match(model, le, elo_ratings, team_history, a, b)
            p = np.array([pw, pd_, pl], dtype=float)
            p /= p.sum()
            outcome = np.random.choice(["win", "draw", "lose"], p=p)

            # Simulate a scoreline with Poisson, then nudge to match outcome
            _, sa, _ = _get_stats(a, team_history)
            _, sb, _ = _get_stats(b, team_history)
            ga = int(np.random.poisson(max(0.2, sa)))
            gb = int(np.random.poisson(max(0.2, sb)))

            if outcome == "win"  and ga <= gb: ga = gb + 1
            if outcome == "lose" and gb <= ga: gb = ga + 1
            if outcome == "draw": gb = ga

            if   outcome == "win":  pts[a] += 3
            elif outcome == "lose": pts[b] += 3
            else: pts[a] += 1; pts[b] += 1

            gd[a] += ga - gb; gd[b] += gb - ga
            gf[a] += ga; gf[b] += gb

    return sorted(teams, key=lambda t: (pts[t], gd[t], gf[t]), reverse=True)


def _knockout_match(a, b, model, le, elo_ratings, team_history):
    """
    No draws in knockout rounds.
    Draw probability is split proportionally between the two sides.
    """
    pw, pd_, pl = predict_match(model, le, elo_ratings, team_history, a, b)
    total = pw + pl + 1e-12
    pwa = pw + pd_ * (pw / total)
    pla = pl + pd_ * (pl / total)

    p = np.array([pwa, pla], dtype=float)
    p /= p.sum()
    return np.random.choice([a, b], p=p)

def simulate_tournament(model, le, elo_ratings, team_history):
    """One full tournament. Returns the winner."""
    qualifiers = []
    third_place = []

    for teams in WC_2026_GROUPS.values():
        ranked = _simulate_group(teams, model, le, elo_ratings, team_history)
        qualifiers.extend(ranked[:2])
        third_place.append(ranked[2])

    # Best 8 third-place teams advance (ranked by ELO as proxy for group points)
    best_third = sorted(
        third_place,
        key=lambda t: elo_ratings.get(t, 1500),
        reverse=True
    )[:8]

    bracket = qualifiers + best_third # 32 teams
    np.random.shuffle(bracket)

    # Knockout rounds: R32 -> R16 -> QF -> SF -> Final
    while len(bracket) > 1:
        bracket = [
            _knockout_match(bracket[i], bracket[i + 1],
                            model, le, elo_ratings, team_history)
            for i in range(0, len(bracket), 2)
        ]

    return bracket[0]


def run_monte_carlo(n, model, le, elo_ratings, team_history):
    """Simulate the tournament n times. Returns win % per team."""
    print(f"  Running {n:,} simulations...")
    counts = defaultdict(int)

    for i in range(n):
        if i % 2000 == 0:
            print(f" {i:,} / {n:,}")
        counts[simulate_tournament(model, le, elo_ratings, team_history)] += 1

    return dict(sorted(
        {t: c / n * 100 for t, c in counts.items()}.items(),
        key=lambda x: x[1], reverse=True
    ))