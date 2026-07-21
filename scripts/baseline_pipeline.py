#!/usr/bin/env python3
"""Chronological Elo and regularized logistic-regression baselines.

The input schedule must be supplied by the user from a source they are authorized
 to use. No schedule data are bundled with this repository.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def season_str(dt: pd.Timestamp) -> str:
    start = dt.year if dt.month >= 10 else dt.year - 1
    return f"{start}-{start + 1}"


def elo_probs(df: pd.DataFrame, k: float = 30, home_adv: float = 120, regress: float = 0.75) -> pd.DataFrame:
    ratings: dict[str, float] = {}
    probs: list[tuple[int, float]] = []
    current = None
    for _, row in df.sort_values(["date", "id"]).iterrows():
        if row["season_str"] != current:
            if current is not None:
                for team in list(ratings):
                    ratings[team] = 1500 + regress * (ratings[team] - 1500)
            current = row["season_str"]
        ht, vt = row["home_team"], row["visitor_team"]
        rh, rv = ratings.get(ht, 1500.0), ratings.get(vt, 1500.0)
        p = 1 / (1 + 10 ** ((rv - (rh + home_adv)) / 400))
        probs.append((int(row["id"]), float(p)))
        y = int(row["home_pts"] > row["visitor_pts"])
        ratings[ht] = rh + k * (y - p)
        ratings[vt] = rv + k * ((1 - y) - (1 - p))
    return pd.DataFrame(probs, columns=["id", "elo_prob"])


def streak_prior(values: pd.Series) -> pd.Series:
    out, streak = [], 0
    for value in values:
        out.append(streak)
        if value == 1:
            streak = streak + 1 if streak >= 0 else 1
        else:
            streak = streak - 1 if streak <= 0 else -1
    return pd.Series(out, index=values.index)


def build_rolling_features(schedule: pd.DataFrame):
    home = schedule[["id", "date", "season_str", "home_team", "visitor_team", "home_pts", "visitor_pts"]].copy()
    home.columns = ["game_id", "date", "season_str", "team", "opp", "pts_for", "pts_against"]
    away = schedule[["id", "date", "season_str", "visitor_team", "home_team", "visitor_pts", "home_pts"]].copy()
    away.columns = ["game_id", "date", "season_str", "team", "opp", "pts_for", "pts_against"]
    home["is_home"], away["is_home"] = 1, 0
    team_games = pd.concat([home, away], ignore_index=True).sort_values(["team", "date", "game_id"])
    team_games["win"] = (team_games["pts_for"] > team_games["pts_against"]).astype(int)
    team_games["pt_diff"] = team_games["pts_for"] - team_games["pts_against"]

    for window in [3, 5, 10, 20]:
        for col in ["win", "pt_diff", "pts_for", "pts_against"]:
            team_games[f"{col}_last{window}"] = team_games.groupby("team")[col].transform(
                lambda series: series.shift().rolling(window, min_periods=1).mean()
            )

    team_games["games_played"] = team_games.groupby("team").cumcount()
    team_games["win_exp"] = team_games.groupby("team")["win"].transform(lambda s: s.shift().expanding(min_periods=1).mean())
    team_games["pt_diff_exp"] = team_games.groupby("team")["pt_diff"].transform(lambda s: s.shift().expanding(min_periods=1).mean())
    team_games["prev_date"] = team_games.groupby("team")["date"].shift()
    team_games["rest_days"] = (team_games["date"] - team_games["prev_date"]).dt.days.fillna(7).clip(0, 14)
    team_games["streak"] = team_games.groupby("team")["win"].apply(streak_prior).reset_index(level=0, drop=True)

    feature_cols = [
        c for c in team_games.columns
        if c.endswith(("last3", "last5", "last10", "last20"))
        or c in ["games_played", "win_exp", "pt_diff_exp", "rest_days", "streak"]
    ]
    game = schedule.merge(team_games[["game_id", "team"] + feature_cols], left_on=["id", "home_team"], right_on=["game_id", "team"], how="left")
    game = game.merge(team_games[["game_id", "team"] + feature_cols], left_on=["id", "visitor_team"], right_on=["game_id", "team"], how="left", suffixes=("_home", "_away"))
    for col in feature_cols:
        game[f"{col}_diff"] = game[f"{col}_home"] - game[f"{col}_away"]
    return game, [f"{col}_diff" for col in feature_cols]


def summarize(name: str, y: np.ndarray, probs: np.ndarray) -> dict:
    probs = np.clip(np.asarray(probs, dtype=float), 1e-9, 1 - 1e-9)
    return {
        "Model": name,
        "Accuracy": accuracy_score(y, probs >= 0.5),
        "Brier": brier_score_loss(y, probs),
        "LogLoss": log_loss(y, probs, labels=[0, 1]),
        "AUC": roc_auc_score(y, probs),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule", required=True, help="Authorized schedule CSV matching templates/schedule_template.csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-season", default="1990-1991")
    parser.add_argument("--test-season", default="1991-1992")
    parser.add_argument("--elo-k", type=float, default=30)
    parser.add_argument("--home-adv", type=float, default=120)
    parser.add_argument("--offseason-regress", type=float, default=0.75)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schedule = pd.read_csv(args.schedule)
    required = {"id", "date", "home_team", "visitor_team", "home_pts", "visitor_pts", "game_type"}
    missing = required - set(schedule.columns)
    if missing:
        raise ValueError(f"Schedule is missing columns: {sorted(missing)}")
    schedule["date"] = pd.to_datetime(schedule["date"])
    types = schedule["game_type"].astype(str).str.strip().str.lower().str.replace("_", " ", regex=False)
    schedule = schedule[types.isin({"regular", "regular season"})].copy()
    schedule["season_str"] = schedule["date"].apply(season_str)
    schedule = schedule[schedule["season_str"].isin({args.train_season, args.test_season})].sort_values(["date", "id"]).reset_index(drop=True)

    train = schedule[schedule["season_str"] == args.train_season].copy()
    test = schedule[schedule["season_str"] == args.test_season].copy()
    if train.empty or test.empty:
        raise ValueError("Both training and test seasons must contain regular-season games.")
    y_test = (test["home_pts"] > test["visitor_pts"]).astype(int).to_numpy()

    p_home = float((train["home_pts"] > train["visitor_pts"]).mean())
    const_prob = np.repeat(p_home, len(test))
    schedule = schedule.merge(elo_probs(schedule, args.elo_k, args.home_adv, args.offseason_regress), on="id", how="left")
    test_elo = schedule.loc[schedule["season_str"] == args.test_season, "elo_prob"].to_numpy()
    schedule["elo_logit"] = np.log(np.clip(schedule["elo_prob"], 1e-9, 1 - 1e-9) / np.clip(1 - schedule["elo_prob"], 1e-9, 1))

    game, diff_cols = build_rolling_features(schedule)
    train_game = game[game["season_str"] == args.train_season].copy()
    test_game = game[game["season_str"] == args.test_season].copy()
    y_train = (train_game["home_pts"] > train_game["visitor_pts"]).astype(int)

    rolling = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=4000, C=1.0))
    rolling.fit(train_game[diff_cols], y_train)
    roll_prob = rolling.predict_proba(test_game[diff_cols])[:, 1]

    hybrid = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=4000, C=0.05))
    hybrid.fit(train_game[diff_cols + ["elo_logit"]], y_train)
    hybrid_prob = hybrid.predict_proba(test_game[diff_cols + ["elo_logit"]])[:, 1]

    metrics = pd.DataFrame([
        summarize("Constant home prior", y_test, const_prob),
        summarize("Training-tuned Elo", y_test, test_elo),
        summarize("Rolling logistic regression", y_test, roll_prob),
        summarize("Elo-augmented rolling logistic", y_test, hybrid_prob),
    ])
    predictions = test_game[["id", "date", "home_team", "visitor_team", "home_pts", "visitor_pts"]].copy()
    predictions["date"] = pd.to_datetime(predictions["date"]).dt.strftime("%Y-%m-%d")
    predictions["actual_home_win"] = y_test
    predictions["const_home_prior"] = const_prob
    predictions["elo_prob"] = test_elo
    predictions["rolling_logreg_prob"] = roll_prob
    predictions["elo_augmented_logreg_prob"] = hybrid_prob
    predictions.to_csv(out_dir / "baseline_predictions.csv", index=False)
    metrics.to_csv(out_dir / "baseline_metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
