 # World Cup 2026 Winner Predictor

A machine learning pipeline that predicts World Cup 2026 win probabilities using historical match data, ELO ratings, XGBoost, and Monte Carlo simulation.

---

## How it works

The model never directly predicts a tournament winner. Instead it:

1. Learns to predict the outcome of a single match (win / draw / loss)
2. Simulates the entire 48-team tournament 10,000 times
3. Counts how often each team wins → that's their probability

This is more honest than picking one deterministic path — it respects the randomness of football.

### Pipeline

| Step | File | What happens |
|------|------|-------------|
| Load & clean | `data_loader.py` | Reads match results, drops nulls, filters to 1994+ |
| ELO ratings | `elo.py` | Assigns every team a dynamic strength score, updated after every match |
| Feature engineering | `features.py` | Builds a feature vector per match using only data from before that match |
| Model training | `model.py` | Trains XGBoost with TimeSeriesSplit cross-validation |
| Simulation | `simulator.py` | Simulates the full tournament 10,000 times (Monte Carlo) |

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/sovithyea/worldcup_ml_prediction_model.git
cd worldcup_ml_prediction_model
```

**2. Create a virtual environment**
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Download the dataset**
```bash
curl -L "https://raw.githubusercontent.com/martj42/international_results/master/results.csv" 
```

Or download it manually from:
"https://github.com/martj42/international_results"

**5. Run**
```bash
python main.py
```

---

## Project structure

```
worldcup_ml_prediction_model/
├── main.py            ← entry point, runs the full pipeline
├── data_loader.py     ← loads and cleans results.csv
├── elo.py             ← ELO rating system
├── features.py        ← feature engineering
├── model.py           ← XGBoost training and cross-validation
├── simulator.py       ← Monte Carlo tournament simulation
├── requirements.txt
└──  .gitignore
```

---

## Model details

**Features used per match:**

| Feature | Description |
|---------|-------------|
| `elo_diff` | ELO rating difference between teams |
| `home_elo` / `away_elo` | Absolute ELO of each team |
| `home_form` / `away_form` | Win rate in last 5 matches |
| `form_diff` | Form gap between teams |
| `home_scored` / `away_scored` | Avg goals scored (last 10 matches) |
| `home_conceded` / `away_conceded` | Avg goals conceded (last 10 matches) |
| `home_attack_edge` | Your attack vs their defense |
| `away_attack_edge` | Their attack vs your defense |
| `is_neutral` | 1 if played at neutral venue |

**Why ELO over FIFA rankings?**
ELO updates after every match, weights tournament games higher than friendlies, and gives a continuous number that represents the gap between two teams — not just a rank.

**Why TimeSeriesSplit over regular k-fold?**
Regular k-fold would let the model train on 2022 data and validate on 2018 data. That's cheating. TimeSeriesSplit ensures the validation fold is always chronologically after all training data.

**Accuracy:** ~57% on held-out matches. Naive baseline (always predict home win) = ~48.5%.

---

## Data source

Match results from [martj42/international_results](https://github.com/martj42/international_results) — ~49,000 international matches from 1872 to present, updated regularly. Not included in this repo.