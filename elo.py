from collections import defaultdict

K_FACTORS = {
    "FIFA World Cup": 60,
    "UEFA Euro": 50,
    "Copa América": 50,
    "Africa Cup of Nations": 50,
    "CONCACAF Gold Cup": 45,
    "AFC Asian Cup":  45,
    "Friendly": 20,
}
DEFAULT_K = 35


def get_k(tournament):
    for key, val in K_FACTORS.items():
        if key in tournament:
            return val
    return DEFAULT_K


def expected(ra, rb):
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def compute_elo(df):
    elo = defaultdict(lambda: 1500.0)
    home_elos, away_elos = [], []

    for _, row in df.iterrows():
        home_elos.append(elo[row["home_team"]])
        away_elos.append(elo[row["away_team"]])

        k  = get_k(row["tournament"])
        rh, ra = elo[row["home_team"]], elo[row["away_team"]]
        eh = expected(rh, ra)
        sh = 1.0 if row["home_score"] > row["away_score"] else \
             0.0 if row["home_score"] < row["away_score"] else 0.5

        elo[row["home_team"]] += k * (sh - eh)
        elo[row["away_team"]] += k * ((1 - sh) - (1 - eh))

    df = df.copy()
    df["home_elo"] = home_elos
    df["away_elo"] = away_elos
    df["elo_diff"] = df["home_elo"] - df["away_elo"]

    # Return df and the current ratings dict for use in simulation
    return df, dict(elo)