import pandas as pd


def load_and_clean(filepath="https://raw.githubusercontent.com/martj42/international_results/master/results.csv"):
    df = pd.read_csv(filepath)
    df["date"] = pd.to_datetime(df["date"])

    df = df.dropna(subset=["home_score", "away_score"])
    df = df[df["date"] >= "1994-01-01"].copy()

    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    df["neutral"] = df["neutral"].astype(int)

    df["result"] = df.apply(
        lambda r: "home_win" if r["home_score"] > r["away_score"]
             else "away_win" if r["home_score"] < r["away_score"]
             else "draw", axis=1
    )

    df = df.sort_values("date").reset_index(drop=True)
    return df