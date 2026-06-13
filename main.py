from data_loader import load_and_clean
from elo import compute_elo
from features import build_features
from model import train_model
from simulator import run_monte_carlo

# Step 1: Load & clean 
print("=" * 50)
print("[1] Loading data...")
df = load_and_clean("https://raw.githubusercontent.com/martj42/international_results/master/results.csv")
print(f" {len(df):,} matches  |  {df['date'].min().date()} -> {df['date'].max().date()}")

# Step 2: ELO ratings 
print("\n[2] Computing ELO ratings...")
df, elo_ratings = compute_elo(df)
top10 = sorted(elo_ratings.items(), key=lambda x: x[1], reverse=True)[:10]
print(" Top 10 teams:")
for rank, (team, rating) in enumerate(top10, 1):
    print(f" {rank}. {team:<25} {rating:.1f}")

# Step 3: Feature engineering 
print("\n[3] Building features...")
feat_df, team_history = build_features(df)
print(f" {feat_df.shape[0]:,} rows × {feat_df.shape[1]} cols")

# Step 4: Train model 
print("\n[4] Training model...")
model, le = train_model(feat_df)
print(" Finished training model. ")

# Step 5: Monte Carlo simulation 
# print("\n[5] Simulating World Cup 2026...")
win_probs = run_monte_carlo(
    n=10_000,
    model=model,
    le=le,
    elo_ratings=elo_ratings,
    team_history=team_history,
)
 
# Results 
print("\n" + "=" * 50)
print("  WORLD CUP 2026 — PREDICTED WIN PROBABILITIES")
print("=" * 50)
print(f"  {'Rank':<5} {'Team':<25} {'Probability':>10}")
print("  " + "-" * 43)
for rank, (team, prob) in enumerate(win_probs.items(), 1):
    bar = "█" * max(1, int(prob / 0.5))
    print(f"  {rank:<5} {team:<25} {prob:>8.2f}%  {bar}")
print("=" * 50)