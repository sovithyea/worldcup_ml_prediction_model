from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

FEATURES = [
    "elo_diff", "home_elo", "away_elo",
    "home_form", "away_form", "form_diff",
    "home_scored", "home_conceded",
    "away_scored", "away_conceded",
    "home_attack_edge", "away_attack_edge",
    "is_neutral",
]


def train_model(feat_df):
    X = feat_df[FEATURES].values
    le = LabelEncoder()
    y  = le.fit_transform(feat_df["result"])

    print("  Label encoding:", dict(zip(le.classes_, le.transform(le.classes_))))

    model = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.75,
        min_child_weight=5,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=42,
    )

    print(" Cross-validating (TimeSeriesSplit, 5 folds)...")
    scores = cross_val_score(model, X, y, cv=TimeSeriesSplit(n_splits=5), scoring="accuracy")
    print(f" CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")
    print(f" Per fold: {[round(s, 3) for s in scores]}")
    print(f" Baseline: 0.485  (always predict home win)")

    model.fit(X, y)
    return model, le