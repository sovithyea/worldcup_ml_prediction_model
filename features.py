import pandas as pd
from collections import defaultdict, deque


def build_features(df):
    """
    Build feature matrix walking chronologically through matches.
    Features are computed BEFORE the match result is recorded — no leakage.
    Also returns team_history so the simulator can get current team stats.
    """
    team_history = defaultdict(lambda: deque(maxlen=10))
    # Each entry: (goals_scored, goals_conceded, is_win)

    def get_stats(team):
        h = list(team_history[team])
        if not h:
            return 0.5, 1.3, 1.3 # form, scored, conceded
        last5 = h[-5:]
        form = sum(1 for e in last5 if e[2]) / len(last5)
        scored = sum(e[0] for e in h) / len(h)
        conceded = sum(e[1] for e in h) / len(h)
        return form, scored, conceded

    feat_rows = []

    for _, row in df.iterrows():
        ht, at = row["home_team"], row["away_team"]

        hf, hs, hc = get_stats(ht)
        af, as_, ac = get_stats(at)

        feat_rows.append({
            "elo_diff": row["elo_diff"],
            "home_elo": row["home_elo"],
            "away_elo": row["away_elo"],
            "home_form": hf,
            "away_form": af,
            "form_diff": hf - af,
            "home_scored": hs,
            "home_conceded": hc,
            "away_scored": as_,
            "away_conceded": ac,
            "home_attack_edge": hs - ac,
            "away_attack_edge": as_ - hc,
            "is_neutral": row["neutral"],
            "result": row["result"],
        })

        # Update AFTER computing features
        h_win = row["result"] == "home_win"
        a_win = row["result"] == "away_win"
        team_history[ht].append((row["home_score"], row["away_score"], h_win))
        team_history[at].append((row["away_score"], row["home_score"], a_win))

    return pd.DataFrame(feat_rows), team_history