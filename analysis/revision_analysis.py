from __future__ import annotations

import csv
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import revision_config as cfg

EPS = 1e-9


# -----------------------------------------------------------------------------
# General utilities
# -----------------------------------------------------------------------------

def ensure_output_dir() -> Path:
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return cfg.OUTPUT_DIR


def clip_prob(p: np.ndarray | Sequence[float]) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)


def expit(x: np.ndarray | float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def logit(p: np.ndarray | Sequence[float]) -> np.ndarray:
    p = clip_prob(p)
    return np.log(p / (1.0 - p))


def season_str(dt: pd.Timestamp) -> str:
    start = dt.year if dt.month >= 10 else dt.year - 1
    return f"{start}-{start + 1}"


def metric_summary(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = clip_prob(p)
    pred = (p >= 0.5).astype(int)
    return {
        "N": int(len(y)),
        "Accuracy": float(accuracy_score(y, pred)),
        "Brier": float(brier_score_loss(y, p)),
        "LogLoss": float(log_loss(y, p, labels=[0, 1])),
        "AUC": float(roc_auc_score(y, p)),
        "MeanProbability": float(np.mean(p)),
    }


def safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def log_likelihood(y: np.ndarray, p: np.ndarray) -> float:
    p = clip_prob(p)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


# -----------------------------------------------------------------------------
# Schedule loading: DB -> CSV -> SQL dump fallback
# -----------------------------------------------------------------------------

def _connect_mysql(uri: str):
    import mysql.connector

    parsed = urlparse(uri)
    return mysql.connector.connect(
        host=parsed.hostname,
        user=parsed.username,
        password=parsed.password,
        port=parsed.port,
        database=parsed.path.lstrip("/"),
    )


def load_schedule_from_db(uri: str) -> pd.DataFrame:
    conn = _connect_mysql(uri)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, date, visitor_team, visitor_pts, home_team, home_pts,
               ot, attendance, arena, game_type
        FROM schedule
        WHERE date >= '1990-11-01' AND date < '1992-07-01'
        ORDER BY date, id
        """
    )
    rows = cur.fetchall()
    cols = [d[0] for d in cur.description]
    cur.close()
    conn.close()
    return pd.DataFrame(rows, columns=cols)


def _extract_sql_value_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    marker = "INSERT INTO `schedule`"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx < 0:
            break
        values_idx = text.find("VALUES", idx)
        if values_idx < 0:
            break
        end = text.find(";", values_idx)
        if end < 0:
            break
        blocks.append(text[values_idx + len("VALUES"):end])
        start = end + 1
    return blocks


def _split_sql_tuples(block: str) -> list[str]:
    tuples: list[str] = []
    depth = 0
    in_quote = False
    escaped = False
    start = None
    for i, ch in enumerate(block):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote:
            escaped = True
            continue
        if ch == "'":
            in_quote = not in_quote
            continue
        if in_quote:
            continue
        if ch == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                tuples.append(block[start:i])
                start = None
    return tuples


def load_schedule_from_sql(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8", errors="replace")
    records: list[list[object]] = []
    for block in _extract_sql_value_blocks(text):
        for tuple_text in _split_sql_tuples(block):
            row = next(
                csv.reader(
                    [tuple_text],
                    delimiter=",",
                    quotechar="'",
                    escapechar="\\",
                    skipinitialspace=True,
                )
            )
            if len(row) != 10:
                continue
            try:
                records.append(
                    [
                        int(row[0]),
                        row[1],
                        row[2],
                        int(row[3]),
                        row[4],
                        int(row[5]),
                        row[6],
                        int(row[7]),
                        row[8],
                        row[9],
                    ]
                )
            except (TypeError, ValueError):
                continue
    cols = [
        "id",
        "date",
        "visitor_team",
        "visitor_pts",
        "home_team",
        "home_pts",
        "ot",
        "attendance",
        "arena",
        "game_type",
    ]
    return pd.DataFrame(records, columns=cols)


def _normalize_game_type(value: object) -> str:
    text = str(value).strip().lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"\s+", " ", text)
    if "regular" in text:
        return "regular season"
    if "playoff" in text:
        return "playoffs"
    return text


def _prepare_schedule_candidate(df: pd.DataFrame, source: str) -> tuple[pd.DataFrame | None, str | None]:
    required = {
        "id", "date", "visitor_team", "visitor_pts", "home_team", "home_pts", "game_type"
    }
    missing = required - set(df.columns)
    if missing:
        return None, f"{source}: missing columns {sorted(missing)}"

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out = out[out["date"].notna()].copy()
    out["game_type"] = out["game_type"].map(_normalize_game_type)
    out = out[out["game_type"] == "regular season"].copy()
    out = out[
        (out["date"] >= pd.Timestamp("1990-11-01"))
        & (out["date"] < pd.Timestamp("1992-07-01"))
    ].copy()
    out["season_str"] = out["date"].apply(season_str)
    out = out.sort_values(["date", "id"]).reset_index(drop=True)

    train_n = int((out["season_str"] == "1990-1991").sum())
    test_n = int((out["season_str"] == "1991-1992").sum())
    if train_n == 0 or test_n == 0:
        raw_types = sorted(df["game_type"].dropna().astype(str).str.strip().unique().tolist())[:12]
        return None, (
            f"{source}: insufficient regular-season coverage after normalization "
            f"(1990-1991={train_n}, 1991-1992={test_n}); raw game_type values={raw_types}"
        )
    return out, None


def load_schedule() -> tuple[pd.DataFrame, str]:
    errors: list[str] = []

    try:
        if not cfg.DB_URI:
            raise ValueError("NBA_DB_URI is not set")
        db_df = load_schedule_from_db(cfg.DB_URI)
        prepared, error = _prepare_schedule_candidate(db_df, "MySQL/MariaDB schedule table")
        if prepared is not None:
            return prepared, "MySQL/MariaDB schedule table"
        if error:
            errors.append(error)
    except Exception as exc:  # pragma: no cover - environment dependent
        errors.append(f"DB: {exc}")

    if cfg.SCHEDULE_CSV.exists():
        try:
            csv_df = pd.read_csv(cfg.SCHEDULE_CSV)
            prepared, error = _prepare_schedule_candidate(csv_df, str(cfg.SCHEDULE_CSV))
            if prepared is not None:
                return prepared, str(cfg.SCHEDULE_CSV)
            if error:
                errors.append(error)
        except Exception as exc:
            errors.append(f"CSV {cfg.SCHEDULE_CSV}: {exc}")

    for path in cfg.SCHEDULE_SQL_CANDIDATES:
        if not path.exists():
            continue
        try:
            sql_df = load_schedule_from_sql(path)
            prepared, error = _prepare_schedule_candidate(sql_df, str(path))
            if prepared is not None:
                return prepared, str(path)
            if error:
                errors.append(error)
        except Exception as exc:
            errors.append(f"SQL {path}: {exc}")

    raise RuntimeError(
        "Could not load a schedule source containing both the 1990-1991 training "
        "and 1991-1992 test regular seasons. " + " | ".join(errors)
    )


# -----------------------------------------------------------------------------
# Baseline reconstruction
# -----------------------------------------------------------------------------

def elo_probs(df: pd.DataFrame, K: float = 30, home_adv: float = 120, regress: float = 0.75) -> pd.DataFrame:
    ratings: dict[str, float] = {}
    probs: list[tuple[int, float]] = []
    current: str | None = None
    for _, row in df.sort_values(["date", "id"]).iterrows():
        if row["season_str"] != current:
            if current is not None:
                for team in list(ratings):
                    ratings[team] = 1500 + regress * (ratings[team] - 1500)
            current = row["season_str"]
        ht, vt = row["home_team"], row["visitor_team"]
        rh = ratings.get(ht, 1500.0)
        rv = ratings.get(vt, 1500.0)
        p = 1.0 / (1.0 + 10.0 ** ((rv - (rh + home_adv)) / 400.0))
        probs.append((int(row["id"]), float(p)))
        y = int(row["home_pts"] > row["visitor_pts"])
        ratings[ht] = rh + K * (y - p)
        ratings[vt] = rv + K * ((1 - y) - (1 - p))
    return pd.DataFrame(probs, columns=["id", "elo_prob_rebuilt"])


def streak_prior(values: pd.Series) -> pd.Series:
    out: list[int] = []
    streak = 0
    for v in values.tolist():
        out.append(streak)
        if int(v) == 1:
            streak = streak + 1 if streak >= 0 else 1
        else:
            streak = streak - 1 if streak <= 0 else -1
    return pd.Series(out, index=values.index, dtype=float)


def build_rolling_features(schedule: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    home = schedule[["id", "date", "season_str", "home_team", "visitor_team", "home_pts", "visitor_pts"]].copy()
    home.columns = ["game_id", "date", "season_str", "team", "opp", "pts_for", "pts_against"]
    away = schedule[["id", "date", "season_str", "visitor_team", "home_team", "visitor_pts", "home_pts"]].copy()
    away.columns = ["game_id", "date", "season_str", "team", "opp", "pts_for", "pts_against"]
    home["is_home"] = 1
    away["is_home"] = 0

    team_games = pd.concat([home, away], ignore_index=True).sort_values(["team", "date", "game_id"])
    team_games["win"] = (team_games["pts_for"] > team_games["pts_against"]).astype(int)
    team_games["pt_diff"] = team_games["pts_for"] - team_games["pts_against"]

    for w in [3, 5, 10, 20]:
        for col in ["win", "pt_diff", "pts_for", "pts_against"]:
            team_games[f"{col}_last{w}"] = team_games.groupby("team")[col].transform(
                lambda s: s.shift().rolling(w, min_periods=1).mean()
            )

    team_games["games_played"] = team_games.groupby("team").cumcount()
    team_games["win_exp"] = team_games.groupby("team")["win"].transform(
        lambda s: s.shift().expanding(min_periods=1).mean()
    )
    team_games["pt_diff_exp"] = team_games.groupby("team")["pt_diff"].transform(
        lambda s: s.shift().expanding(min_periods=1).mean()
    )
    team_games["prev_date"] = team_games.groupby("team")["date"].shift()
    team_games["rest_days"] = (
        (team_games["date"] - team_games["prev_date"]).dt.days.fillna(7).clip(0, 14)
    )
    team_games["streak"] = team_games.groupby("team", group_keys=False)["win"].apply(streak_prior)

    feature_cols = [
        c
        for c in team_games.columns
        if c.endswith(("last3", "last5", "last10", "last20"))
        or c in ["games_played", "win_exp", "pt_diff_exp", "rest_days", "streak"]
    ]

    game = schedule.merge(
        team_games[["game_id", "team"] + feature_cols],
        left_on=["id", "home_team"],
        right_on=["game_id", "team"],
        how="left",
    )
    game = game.merge(
        team_games[["game_id", "team"] + feature_cols],
        left_on=["id", "visitor_team"],
        right_on=["game_id", "team"],
        how="left",
        suffixes=("_home", "_away"),
    )
    for col in feature_cols:
        game[f"{col}_diff"] = game[f"{col}_home"] - game[f"{col}_away"]

    game = game.sort_values(["date", "id"]).reset_index(drop=True)
    return game, [f"{c}_diff" for c in feature_cols]


@dataclass
class RebuiltModels:
    schedule: pd.DataFrame
    train_game: pd.DataFrame
    test_game: pd.DataFrame
    diff_cols: list[str]
    train_home_prior: float
    rolling_train_prob: np.ndarray
    rolling_test_prob: np.ndarray
    hybrid_train_prob: np.ndarray
    hybrid_test_prob: np.ndarray
    elo_test_prob: np.ndarray
    source: str


def rebuild_models() -> RebuiltModels:
    schedule, source = load_schedule()
    schedule = schedule.copy()

    train = schedule[schedule["season_str"] == "1990-1991"].copy()
    train_home_prior = float((train["home_pts"] > train["visitor_pts"]).mean())

    schedule = schedule.merge(elo_probs(schedule), on="id", how="left")
    schedule["elo_logit"] = logit(schedule["elo_prob_rebuilt"].to_numpy())

    game, diff_cols = build_rolling_features(schedule)
    train_game = game[game["season_str"] == "1990-1991"].copy()
    test_game = game[game["season_str"] == "1991-1992"].copy()

    if train_game.empty or test_game.empty:
        raise RuntimeError(
            f"Schedule preparation produced an empty split: training={len(train_game)}, "
            f"test={len(test_game)}, source={source}."
        )

    y_train = (train_game["home_pts"] > train_game["visitor_pts"]).astype(int)

    print(
        f"Schedule source selected: {source} | "
        f"training games={len(train_game)} | test games={len(test_game)}"
    )

    rolling = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=4000),
    )
    rolling.fit(train_game[diff_cols], y_train)

    hybrid = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=4000, C=0.05),
    )
    hybrid_cols = diff_cols + ["elo_logit"]
    hybrid.fit(train_game[hybrid_cols], y_train)

    return RebuiltModels(
        schedule=schedule,
        train_game=train_game,
        test_game=test_game,
        diff_cols=diff_cols,
        train_home_prior=train_home_prior,
        rolling_train_prob=rolling.predict_proba(train_game[diff_cols])[:, 1],
        rolling_test_prob=rolling.predict_proba(test_game[diff_cols])[:, 1],
        hybrid_train_prob=hybrid.predict_proba(train_game[hybrid_cols])[:, 1],
        hybrid_test_prob=hybrid.predict_proba(test_game[hybrid_cols])[:, 1],
        elo_test_prob=test_game["elo_prob_rebuilt"].to_numpy(dtype=float),
        source=source,
    )


# -----------------------------------------------------------------------------
# Calibration and goodness-of-fit diagnostics
# -----------------------------------------------------------------------------

def calibration_joint(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Fit y ~ intercept + slope * logit(p) using IRLS, without external stats packages."""
    y = np.asarray(y, dtype=float)
    x = logit(p)
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.array([0.0, 1.0], dtype=float)
    for _ in range(100):
        eta = X @ beta
        mu = clip_prob(expit(eta))
        w = np.maximum(mu * (1.0 - mu), 1e-8)
        z = eta + (y - mu) / w
        xtwx = X.T @ (w[:, None] * X)
        xtwz = X.T @ (w * z)
        try:
            beta_new = np.linalg.solve(xtwx, xtwz)
        except np.linalg.LinAlgError:
            beta_new = np.linalg.pinv(xtwx) @ xtwz
        if np.max(np.abs(beta_new - beta)) < 1e-10:
            beta = beta_new
            break
        beta = beta_new
    return float(beta[0]), float(beta[1])


def calibration_intercept_fixed_slope(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    offset = logit(p)
    a = 0.0
    for _ in range(100):
        mu = clip_prob(expit(offset + a))
        grad = float(np.sum(y - mu))
        hess = -float(np.sum(mu * (1.0 - mu)))
        if abs(hess) < 1e-12:
            break
        new_a = a - grad / hess
        if abs(new_a - a) < 1e-12:
            a = new_a
            break
        a = new_a
    return float(a)


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"y": y, "p": clip_prob(p)})
    try:
        frame["bin"] = pd.qcut(frame["p"], q=n_bins, duplicates="drop")
    except ValueError:
        frame["bin"] = pd.cut(frame["p"], bins=n_bins, duplicates="drop")
    agg = frame.groupby("bin", observed=True).agg(
        N=("y", "size"),
        MeanPredicted=("p", "mean"),
        ObservedRate=("y", "mean"),
    )
    return agg.reset_index(drop=True)


def expected_calibration_error(bins: pd.DataFrame) -> float:
    n = bins["N"].sum()
    if n == 0:
        return float("nan")
    return float(np.sum((bins["N"] / n) * np.abs(bins["ObservedRate"] - bins["MeanPredicted"])))


def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> tuple[float, int, float]:
    bins = calibration_bins(y, p, n_bins=n_bins)
    obs = bins["ObservedRate"].to_numpy() * bins["N"].to_numpy()
    exp = bins["MeanPredicted"].to_numpy() * bins["N"].to_numpy()
    n = bins["N"].to_numpy(dtype=float)
    denom = np.maximum(exp * (1.0 - exp / np.maximum(n, 1.0)), 1e-12)
    stat = float(np.sum((obs - exp) ** 2 / denom))
    df = max(int(len(bins) - 2), 1)
    p_value = float("nan")
    try:
        from scipy.stats import chi2

        p_value = float(chi2.sf(stat, df))
    except Exception:
        pass
    return stat, df, p_value


def mcfadden_style_r2(y: np.ndarray, p: np.ndarray) -> float:
    ll_model = log_likelihood(y, p)
    null_p = np.repeat(np.mean(y), len(y))
    ll_null = log_likelihood(y, null_p)
    return float(1.0 - ll_model / ll_null)


def tjur_r2(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    p = np.asarray(p)
    return float(np.mean(p[y == 1]) - np.mean(p[y == 0]))


# -----------------------------------------------------------------------------
# Input files and merged prediction frame
# -----------------------------------------------------------------------------

def load_baseline_predictions() -> pd.DataFrame:
    if not cfg.BASELINE_FILE.exists():
        raise FileNotFoundError(f"Missing baseline file: {cfg.BASELINE_FILE}")
    df = pd.read_csv(cfg.BASELINE_FILE)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    return df


def find_mc_averaged_file() -> Path:
    candidates = [
        cfg.MC_AVERAGED_FILE,
        cfg.ROOT / "mc_predictions_1991_1992_ensemble(1).csv",
        cfg.ROOT / "mc_predictions_1991_1992_cached_original.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("No averaged/current Monte Carlo prediction file was found.")


def load_mc_averaged() -> tuple[pd.DataFrame, Path]:
    path = find_mc_averaged_file()
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() == "ok"].copy()
    return df, path


def merged_predictions(train_home_prior: float) -> tuple[pd.DataFrame, Path]:
    base = load_baseline_predictions()
    mc, mc_path = load_mc_averaged()
    keys = ["date", "home_team", "visitor_team"]
    keep = keys + [
        "mc_home_win_prob",
        "mc_away_win_prob",
        "mc_tie_rate",
        "mc_home_score_mean",
        "mc_visitor_score_mean",
    ]
    keep = [c for c in keep if c in mc.columns]
    merged = base.merge(mc[keep], on=keys, how="inner", validate="one_to_one")
    denom = merged["mc_home_win_prob"] + merged["mc_away_win_prob"]
    merged["mc_tie_norm_prob"] = np.where(
        denom > 0,
        merged["mc_home_win_prob"] / denom,
        0.5,
    )
    merged["mc_home_prior_prob"] = expit(
        logit(merged["mc_tie_norm_prob"].to_numpy()) + logit(np.array([train_home_prior]))[0]
    )
    merged["actual_margin"] = (merged["home_pts"] - merged["visitor_pts"]).abs()
    return merged, mc_path


# -----------------------------------------------------------------------------
# Mandatory analyses
# -----------------------------------------------------------------------------

def run_test_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    y = merged["actual_home_win"].to_numpy(dtype=int)
    model_cols = {
        "Constant home prior": "const_home_prior",
        "Training-tuned Elo": "elo_prob",
        "Rolling logistic regression": "rolling_logreg_prob",
        "Elo-augmented rolling logistic": "elo_augmented_logreg_prob",
        "MC raw, run-averaged": "mc_home_win_prob",
        "MC tie-normalized, run-averaged": "mc_tie_norm_prob",
        "MC + home prior, run-averaged": "mc_home_prior_prob",
    }
    rows = []
    for name, col in model_cols.items():
        row = {"Model": name}
        row.update(metric_summary(y, merged[col].to_numpy(dtype=float)))
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(cfg.OUTPUT_DIR / "test_predictive_metrics.csv", index=False)
    return out


def run_calibration(merged: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    y = merged["actual_home_win"].to_numpy(dtype=int)
    model_cols = {
        "Constant home prior": "const_home_prior",
        "Training-tuned Elo": "elo_prob",
        "Rolling logistic regression": "rolling_logreg_prob",
        "Elo-augmented rolling logistic": "elo_augmented_logreg_prob",
        "MC + home prior, run-averaged": "mc_home_prior_prob",
    }
    rows = []
    all_bins: dict[str, pd.DataFrame] = {}
    for name, col in model_cols.items():
        p = merged[col].to_numpy(dtype=float)
        bins = calibration_bins(y, p, 10)
        all_bins[name] = bins
        intercept_fixed = calibration_intercept_fixed_slope(y, p)
        if np.std(logit(p)) < 1e-12:
            joint_intercept, slope = float("nan"), float("nan")
        else:
            joint_intercept, slope = calibration_joint(y, p)
        hl_stat, hl_df, hl_p = hosmer_lemeshow(y, p, 10)
        rows.append(
            {
                "Model": name,
                "CalibrationInterceptFixedSlope1": intercept_fixed,
                "JointCalibrationIntercept": joint_intercept,
                "CalibrationSlope": slope,
                "ECE_10QuantileBins": expected_calibration_error(bins),
                "HosmerLemeshowStatistic": hl_stat,
                "HosmerLemeshowDF": hl_df,
                "HosmerLemeshowPValue": hl_p,
                "ObservedRate": float(np.mean(y)),
                "MeanPredicted": float(np.mean(p)),
            }
        )
        b = bins.copy()
        b.insert(0, "Model", name)
        b.to_csv(cfg.OUTPUT_DIR / f"calibration_bins_{slug(name)}.csv", index=False)

    out = pd.DataFrame(rows)
    out.to_csv(cfg.OUTPUT_DIR / "calibration_metrics.csv", index=False)
    make_reliability_plot(all_bins)
    return out, all_bins


def run_training_fit(rebuilt: RebuiltModels) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = rebuilt.train_game
    y_train = (train["home_pts"] > train["visitor_pts"]).astype(int).to_numpy()
    rows = []
    for name, p, n_features, c in [
        ("Rolling logistic regression", rebuilt.rolling_train_prob, len(rebuilt.diff_cols), 1.0),
        (
            "Elo-augmented rolling logistic",
            rebuilt.hybrid_train_prob,
            len(rebuilt.diff_cols) + 1,
            0.05,
        ),
    ]:
        row = {"Model": name, "TrainingN": len(y_train), "FeatureCount": n_features, "RegularizationC": c}
        row.update(metric_summary(y_train, p))
        row["McFaddenStylePseudoR2"] = mcfadden_style_r2(y_train, p)
        row["TjurR2"] = tjur_r2(y_train, p)
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(cfg.OUTPUT_DIR / "training_fit_metrics.csv", index=False)

    feature_df = pd.DataFrame(
        {
            "RollingFeature": rebuilt.diff_cols,
            "Description": [feature_description(c) for c in rebuilt.diff_cols],
        }
    )
    feature_df.to_csv(cfg.OUTPUT_DIR / "rolling_logistic_feature_dictionary.csv", index=False)
    return out, feature_df


def run_data_audit(rebuilt: RebuiltModels) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    input_dict = pd.DataFrame(
        [
            {
                "SourceTable": "individual_games_regular",
                "RepresentativeFields": "date, player, team, MIN, PTS, FGM, FGA, 3PM, 3PA, FTM, FTA, ORB, DRB, REB, AST, STL, BLK, TOV, PF",
                "Use": "Rolling 365-day player histories and recency-weighted event-rate estimates",
            },
            {
                "SourceTable": "player_regular_home / player_regular_away",
                "RepresentativeFields": "player, season, team, MPG, position, depth, FG%, 3P%, FT%, seasonal box-score averages",
                "Use": "Roster construction, position and depth metadata, average minutes, fallback player information",
            },
            {
                "SourceTable": "team_regular",
                "RepresentativeFields": "team, season, ORB, Poss, Pace and team-level rate descriptors",
                "Use": "Possession count and team-level rebounding/context descriptors",
            },
            {
                "SourceTable": "schedule",
                "RepresentativeFields": "date, home team, visitor team, final points, game type",
                "Use": "Chronological train/test definition, outcome labels, and evaluation joins",
            },
        ]
    )
    input_dict.to_csv(cfg.OUTPUT_DIR / "input_table_dictionary.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    schedule = rebuilt.schedule
    for season in ["1990-1991", "1991-1992"]:
        s = schedule[schedule["season_str"] == season]
        summary_rows.append(
            {
                "Item": f"schedule regular-season games, {season}",
                "Rows": len(s),
                "DistinctEntities": len(set(s["home_team"]) | set(s["visitor_team"])),
                "MinDate": s["date"].min().date().isoformat() if len(s) else "",
                "MaxDate": s["date"].max().date().isoformat() if len(s) else "",
                "Notes": "Training/initalization season" if season == "1990-1991" else "Test season",
            }
        )

    db_note = "Database audit skipped; schedule source only."
    try:
        if not cfg.DB_URI:
            raise ValueError("NBA_DB_URI is not set")
        conn = _connect_mysql(cfg.DB_URI)
        cur = conn.cursor()
        queries = [
            (
                "individual_games_regular, relevant window",
                "SELECT COUNT(*), COUNT(DISTINCT player), MIN(date), MAX(date) FROM individual_games_regular WHERE date >= '1990-11-01' AND date < '1992-07-01'",
                "Player-game rows supporting the rolling lookback windows",
            ),
            (
                "player_regular_home, seasons 1990-1992",
                "SELECT COUNT(*), COUNT(DISTINCT player), NULL, NULL FROM player_regular_home WHERE season IN ('1990-1991','1991-1992')",
                "Home player-season roster/metadata rows",
            ),
            (
                "player_regular_away, seasons 1990-1992",
                "SELECT COUNT(*), COUNT(DISTINCT player), NULL, NULL FROM player_regular_away WHERE season IN ('1990-1991','1991-1992')",
                "Away player-season roster/metadata rows",
            ),
            (
                "team_regular, seasons 1990-1992",
                "SELECT COUNT(*), COUNT(DISTINCT team), NULL, NULL FROM team_regular WHERE season IN ('1990-1991','1991-1992')",
                "Team-season pace/rebounding/context rows",
            ),
        ]
        for item, query, notes in queries:
            cur.execute(query)
            row = cur.fetchone()
            summary_rows.append(
                {
                    "Item": item,
                    "Rows": int(row[0]) if row[0] is not None else 0,
                    "DistinctEntities": int(row[1]) if row[1] is not None else 0,
                    "MinDate": str(row[2]) if row[2] is not None else "",
                    "MaxDate": str(row[3]) if row[3] is not None else "",
                    "Notes": notes,
                }
            )

        # Critical missingness: explicit, concise, and paper-relevant.
        missing_queries = [
            (
                "individual_games_regular critical NULL cells",
                """
                SELECT
                    SUM(date IS NULL OR player IS NULL OR team IS NULL OR FGA IS NULL OR `3PA` IS NULL OR TOV IS NULL)
                FROM individual_games_regular
                WHERE date >= '1990-11-01' AND date < '1992-07-01'
                """,
            ),
            (
                "player_regular_home critical NULL cells",
                """
                SELECT SUM(player IS NULL OR team IS NULL OR MPG IS NULL OR position IS NULL OR depth IS NULL)
                FROM player_regular_home
                WHERE season IN ('1990-1991','1991-1992')
                """,
            ),
            (
                "player_regular_away critical NULL cells",
                """
                SELECT SUM(player IS NULL OR team IS NULL OR MPG IS NULL OR position IS NULL OR depth IS NULL)
                FROM player_regular_away
                WHERE season IN ('1990-1991','1991-1992')
                """,
            ),
        ]
        for item, query in missing_queries:
            cur.execute(query)
            value = cur.fetchone()[0]
            summary_rows.append(
                {
                    "Item": item,
                    "Rows": int(value or 0),
                    "DistinctEntities": "",
                    "MinDate": "",
                    "MaxDate": "",
                    "Notes": "Count of rows with at least one missing critical input",
                }
            )

        cur.close()
        conn.close()
        db_note = "Database audit completed successfully."
    except Exception as exc:  # pragma: no cover - environment dependent
        db_note = f"Database audit could not be completed: {exc}"

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(cfg.OUTPUT_DIR / "data_audit_summary.csv", index=False)
    return summary, input_dict, db_note


# -----------------------------------------------------------------------------
# Recommended analyses
# -----------------------------------------------------------------------------

def run_close_game_analysis(merged: pd.DataFrame) -> pd.DataFrame:
    frame = merged.copy()
    frame["MarginGroup"] = pd.cut(
        frame["actual_margin"],
        bins=[0, 5, 10, np.inf],
        labels=["1-5 points", "6-10 points", ">10 points"],
        include_lowest=True,
    )
    model_cols = {
        "Training-tuned Elo": "elo_prob",
        "Rolling logistic regression": "rolling_logreg_prob",
        "Elo-augmented rolling logistic": "elo_augmented_logreg_prob",
        "MC + home prior, run-averaged": "mc_home_prior_prob",
    }
    rows: list[dict[str, object]] = []
    for group, gdf in frame.groupby("MarginGroup", observed=True):
        y = gdf["actual_home_win"].to_numpy(dtype=int)
        for model, col in model_cols.items():
            p = gdf[col].to_numpy(dtype=float)
            rows.append(
                {
                    "ActualMarginGroup": str(group),
                    "Model": model,
                    "N": len(gdf),
                    "Accuracy": accuracy_score(y, p >= 0.5),
                    "Brier": brier_score_loss(y, p),
                    "LogLoss": log_loss(y, clip_prob(p), labels=[0, 1]),
                    "AUC": safe_auc(y, p),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(cfg.OUTPUT_DIR / "close_game_metrics.csv", index=False)
    make_close_game_plot(out)
    return out


def bootstrap_metric_differences(
    y: np.ndarray,
    p_mc: np.ndarray,
    p_ref: np.ndarray,
    repetitions: int,
    rng: np.random.Generator,
) -> dict[str, tuple[float, float, float]]:
    n = len(y)
    values = {"Accuracy": [], "Brier": [], "LogLoss": [], "AUC": []}
    for _ in range(repetitions):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        pm = p_mc[idx]
        pr = p_ref[idx]
        values["Accuracy"].append(float(accuracy_score(yy, pm >= 0.5) - accuracy_score(yy, pr >= 0.5)))
        values["Brier"].append(float(brier_score_loss(yy, pm) - brier_score_loss(yy, pr)))
        values["LogLoss"].append(float(log_loss(yy, clip_prob(pm), labels=[0, 1]) - log_loss(yy, clip_prob(pr), labels=[0, 1])))
        if len(np.unique(yy)) >= 2:
            values["AUC"].append(float(roc_auc_score(yy, pm) - roc_auc_score(yy, pr)))

    result: dict[str, tuple[float, float, float]] = {}
    for metric, vals in values.items():
        arr = np.asarray(vals, dtype=float)
        result[metric] = (
            float(np.mean(arr)),
            float(np.quantile(arr, 0.025)),
            float(np.quantile(arr, 0.975)),
        )
    return result


def run_pairwise_bootstrap(merged: pd.DataFrame) -> pd.DataFrame:
    y = merged["actual_home_win"].to_numpy(dtype=int)
    p_mc = merged["mc_home_prior_prob"].to_numpy(dtype=float)
    comparisons = {
        "Training-tuned Elo": merged["elo_prob"].to_numpy(dtype=float),
        "Rolling logistic regression": merged["rolling_logreg_prob"].to_numpy(dtype=float),
        "Elo-augmented rolling logistic": merged["elo_augmented_logreg_prob"].to_numpy(dtype=float),
    }
    rng = np.random.default_rng(cfg.RANDOM_SEED)
    rows = []
    for ref_name, p_ref in comparisons.items():
        diffs = bootstrap_metric_differences(y, p_mc, p_ref, cfg.BOOTSTRAP_REPETITIONS, rng)
        for metric, (mean, low, high) in diffs.items():
            rows.append(
                {
                    "Comparison": f"MC + home prior minus {ref_name}",
                    "Metric": metric,
                    "MeanDifference": mean,
                    "CI95Lower": low,
                    "CI95Upper": high,
                    "Interpretation": difference_interpretation(metric, mean, low, high),
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(cfg.OUTPUT_DIR / "pairwise_bootstrap_differences.csv", index=False)
    return out


def load_single_mc_run(path: Path, baseline: pd.DataFrame, home_prior: float) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if "status" in df.columns:
        df = df[df["status"].astype(str).str.lower() == "ok"].copy()
    keys = ["date", "home_team", "visitor_team"]
    merged = baseline.merge(
        df[keys + ["mc_home_win_prob", "mc_away_win_prob", "mc_tie_rate"]],
        on=keys,
        how="inner",
    )
    denom = merged["mc_home_win_prob"] + merged["mc_away_win_prob"]
    merged["p_tie_norm"] = np.where(denom > 0, merged["mc_home_win_prob"] / denom, 0.5)
    merged["p_home_prior"] = expit(logit(merged["p_tie_norm"].to_numpy()) + logit(np.array([home_prior]))[0])
    return merged


def run_mc_stability(home_prior: float) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    baseline = load_baseline_predictions()
    available = [path for path in cfg.MC_RUN_FILES if path.exists()]
    if len(available) < 2:
        note = "MC stability analysis skipped: fewer than two raw run files were found."
        empty = pd.DataFrame()
        empty.to_csv(cfg.OUTPUT_DIR / "mc_run_stability.csv", index=False)
        empty.to_csv(cfg.OUTPUT_DIR / "mc_pairwise_correlations.csv", index=False)
        return empty, empty, note

    run_frames: list[tuple[str, pd.DataFrame]] = []
    metric_rows = []
    probability_frame = baseline[["date", "home_team", "visitor_team", "actual_home_win"]].copy()
    keys = ["date", "home_team", "visitor_team"]
    for idx, path in enumerate(available, start=1):
        df = load_single_mc_run(path, baseline, home_prior)
        name = f"Run {idx}: {path.name}"
        run_frames.append((name, df))
        y = df["actual_home_win"].to_numpy(dtype=int)
        row = {"Run": name, "File": str(path), "N": len(df)}
        row.update(metric_summary(y, df["p_home_prior"].to_numpy(dtype=float)))
        metric_rows.append(row)
        probability_frame = probability_frame.merge(
            df[keys + ["p_home_prior"]].rename(columns={"p_home_prior": f"run_{idx}_prob"}),
            on=keys,
            how="inner",
        )

    prob_cols = [c for c in probability_frame.columns if c.startswith("run_")]
    probability_frame["PerGameMeanProbability"] = probability_frame[prob_cols].mean(axis=1)
    probability_frame["PerGameSDProbability"] = probability_frame[prob_cols].std(axis=1, ddof=1)
    probability_frame.to_csv(cfg.OUTPUT_DIR / "mc_run_probability_stability_by_game.csv", index=False)

    metric_rows.append(
        {
            "Run": "Across-run per-game probability dispersion",
            "File": "",
            "N": len(probability_frame),
            "Accuracy": float("nan"),
            "Brier": float("nan"),
            "LogLoss": float("nan"),
            "AUC": float("nan"),
            "MeanProbability": float(probability_frame["PerGameMeanProbability"].mean()),
            "MeanPerGameSD": float(probability_frame["PerGameSDProbability"].mean()),
            "MedianPerGameSD": float(probability_frame["PerGameSDProbability"].median()),
            "P95PerGameSD": float(probability_frame["PerGameSDProbability"].quantile(0.95)),
            "MaxPerGameSD": float(probability_frame["PerGameSDProbability"].max()),
        }
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(cfg.OUTPUT_DIR / "mc_run_stability.csv", index=False)

    corr = probability_frame[prob_cols].corr()
    corr.to_csv(cfg.OUTPUT_DIR / "mc_pairwise_correlations.csv")
    note = f"MC stability analysis used {len(available)} independent run files."
    return metrics, corr, note


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------

def make_reliability_plot(all_bins: dict[str, pd.DataFrame]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for name, bins in all_bins.items():
        if name == "Constant home prior":
            continue
        ax.plot(
            bins["MeanPredicted"],
            bins["ObservedRate"],
            marker="o",
            label=name,
        )
    ax.set_xlabel("Mean predicted home-win probability")
    ax.set_ylabel("Observed home-win rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(cfg.OUTPUT_DIR / "reliability_diagram.png", dpi=300, bbox_inches="tight")
    fig.savefig(cfg.OUTPUT_DIR / "reliability_diagram.pdf", bbox_inches="tight")
    plt.close(fig)


def make_close_game_plot(close_metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    pivot = close_metrics.pivot(index="ActualMarginGroup", columns="Model", values="Accuracy")
    order = [x for x in ["1-5 points", "6-10 points", ">10 points"] if x in pivot.index]
    pivot = pivot.reindex(order)
    x = np.arange(len(pivot.index))
    n_models = len(pivot.columns)
    width = 0.8 / max(n_models, 1)
    for i, col in enumerate(pivot.columns):
        ax.bar(x + (i - (n_models - 1) / 2) * width, pivot[col], width=width, label=col)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_ylabel("Winner-prediction accuracy")
    ax.set_xlabel("Observed final-score margin")
    ax.set_ylim(0, 1)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(cfg.OUTPUT_DIR / "close_game_accuracy.png", dpi=300, bbox_inches="tight")
    fig.savefig(cfg.OUTPUT_DIR / "close_game_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Reporting helpers
# -----------------------------------------------------------------------------

def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def feature_description(name: str) -> str:
    base = name.removesuffix("_diff")
    if "last" in base:
        metric, window = base.rsplit("_last", 1)
        labels = {
            "win": "mean win indicator",
            "pt_diff": "mean point differential",
            "pts_for": "mean points scored",
            "pts_against": "mean points allowed",
        }
        return f"Home-minus-away difference in {labels.get(metric, metric)} over the previous {window} games"
    labels = {
        "games_played": "Home-minus-away difference in games played before the target game",
        "win_exp": "Home-minus-away difference in expanding pregame win rate",
        "pt_diff_exp": "Home-minus-away difference in expanding pregame point differential",
        "rest_days": "Home-minus-away difference in rest days",
        "streak": "Home-minus-away difference in signed winning/losing streak",
    }
    return labels.get(base, base)


def difference_interpretation(metric: str, mean: float, low: float, high: float) -> str:
    if metric in {"Accuracy", "AUC"}:
        better = "MC better" if mean > 0 else "MC worse"
    else:
        better = "MC better" if mean < 0 else "MC worse"
    significance = "CI excludes zero" if low > 0 or high < 0 else "CI includes zero"
    return f"{better}; {significance}"


def compare_rebuilt_to_export(rebuilt: RebuiltModels, baseline: pd.DataFrame) -> pd.DataFrame:
    keys = ["id", "date", "home_team", "visitor_team"]
    test = rebuilt.test_game.copy()
    test["date"] = pd.to_datetime(test["date"]).dt.strftime("%Y-%m-%d")
    test["rolling_rebuilt"] = rebuilt.rolling_test_prob
    test["hybrid_rebuilt"] = rebuilt.hybrid_test_prob
    test["elo_rebuilt"] = rebuilt.elo_test_prob
    merged = baseline.merge(test[keys + ["rolling_rebuilt", "hybrid_rebuilt", "elo_rebuilt"]], on=keys, how="inner")
    rows = []
    for exported, rebuilt_col, name in [
        ("rolling_logreg_prob", "rolling_rebuilt", "Rolling logistic regression"),
        ("elo_augmented_logreg_prob", "hybrid_rebuilt", "Elo-augmented rolling logistic"),
        ("elo_prob", "elo_rebuilt", "Training-tuned Elo"),
    ]:
        diff = np.abs(merged[exported] - merged[rebuilt_col])
        rows.append(
            {
                "Model": name,
                "MatchedRows": len(merged),
                "MeanAbsolutePredictionDifference": float(diff.mean()),
                "MaxAbsolutePredictionDifference": float(diff.max()),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(cfg.OUTPUT_DIR / "rebuilt_vs_exported_prediction_check.csv", index=False)
    return out


def write_paper_ready_snippets(
    test_metrics: pd.DataFrame,
    calibration: pd.DataFrame,
    training_fit: pd.DataFrame,
    close_games: pd.DataFrame,
    bootstrap: pd.DataFrame,
    stability: pd.DataFrame,
    data_summary: pd.DataFrame,
    db_note: str,
    mc_path: Path,
    schedule_source: str,
) -> None:
    p = cfg.OUTPUT_DIR / "paper_ready_snippets.txt"
    with p.open("w", encoding="utf-8") as f:
        f.write("CITDS MAJOR REVISION – PAPER-READY FACTS\n")
        f.write("=" * 72 + "\n\n")
        f.write(f"Schedule source: {schedule_source}\n")
        f.write(f"Monte Carlo averaged file: {mc_path}\n")
        f.write(f"Database audit: {db_note}\n\n")

        f.write("1. TEST-SET PREDICTIVE METRICS\n")
        f.write(test_metrics.round(4).to_string(index=False))
        f.write("\n\n")

        f.write("2. CALIBRATION / GOODNESS-OF-FIT DIAGNOSTICS\n")
        f.write(calibration.round(4).to_string(index=False))
        f.write("\n\n")

        f.write("3. TRAINING FIT OF REGULARIZED LOGISTIC MODELS\n")
        f.write(training_fit.round(4).to_string(index=False))
        f.write("\n\n")

        f.write("4. CLOSE-GAME PERFORMANCE\n")
        f.write(close_games.round(4).to_string(index=False))
        f.write("\n\n")

        f.write("5. PAIRED BOOTSTRAP: MC MINUS REFERENCE MODEL\n")
        f.write(bootstrap.round(4).to_string(index=False))
        f.write("\n\n")

        f.write("6. MONTE CARLO RUN STABILITY\n")
        if len(stability):
            f.write(stability.round(5).to_string(index=False))
        else:
            f.write("Not available: fewer than two raw MC run files were found.")
        f.write("\n\n")

        f.write("7. DATA AUDIT SUMMARY\n")
        f.write(data_summary.to_string(index=False))
        f.write("\n\n")

        f.write("INTERPRETATION RULES\n")
        f.write("- Calibration intercept near 0 and slope near 1 are desirable.\n")
        f.write("- Calibration slope below 1 often indicates predictions that are too extreme; above 1 indicates insufficient spread.\n")
        f.write("- Lower ECE, Brier score, and log loss are better. Higher accuracy and AUC are better.\n")
        f.write("- McFadden-style pseudo-R2 is reported descriptively because the logistic models are L2-regularized predictive models.\n")
        f.write("- In bootstrap tables, the difference is MC minus the named reference.\n")


def write_console_report(
    test_metrics: pd.DataFrame,
    calibration: pd.DataFrame,
    training_fit: pd.DataFrame,
    close_games: pd.DataFrame,
    bootstrap: pd.DataFrame,
    stability: pd.DataFrame,
    rebuild_check: pd.DataFrame,
    db_note: str,
    mc_stability_note: str,
    schedule_source: str,
    mc_path: Path,
) -> str:
    lines: list[str] = []
    lines.append("CITDS MAJOR REVISION ANALYSES COMPLETED")
    lines.append("=" * 72)
    lines.append(f"Schedule source: {schedule_source}")
    lines.append(f"MC averaged source: {mc_path}")
    lines.append(db_note)
    lines.append(mc_stability_note)
    lines.append("")
    lines.append("MANDATORY 1 – TEST METRICS")
    lines.append(test_metrics.round(4).to_string(index=False))
    lines.append("")
    lines.append("MANDATORY 2 – CALIBRATION / GOODNESS OF FIT")
    lines.append(calibration.round(4).to_string(index=False))
    lines.append("")
    lines.append("MANDATORY 3 – LOGISTIC TRAINING FIT")
    lines.append(training_fit.round(4).to_string(index=False))
    lines.append("")
    lines.append("REBUILD CONSISTENCY CHECK")
    lines.append(rebuild_check.round(8).to_string(index=False))
    lines.append("")
    lines.append("RECOMMENDED 1 – CLOSE GAMES")
    lines.append(close_games.round(4).to_string(index=False))
    lines.append("")
    lines.append("RECOMMENDED 2 – PAIRED BOOTSTRAP")
    lines.append(bootstrap.round(4).to_string(index=False))
    lines.append("")
    lines.append("RECOMMENDED 3 – MONTE CARLO RUN STABILITY")
    lines.append(stability.round(5).to_string(index=False) if len(stability) else mc_stability_note)
    report = "\n".join(lines)
    (cfg.OUTPUT_DIR / "revision_diagnostics_report.txt").write_text(report, encoding="utf-8")
    return report


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main() -> None:
    ensure_output_dir()
    print("Loading and rebuilding the chronological baselines...")
    rebuilt = rebuild_models()
    baseline = load_baseline_predictions()
    merged, mc_path = merged_predictions(rebuilt.train_home_prior)

    print(f"Matched evaluation games: {len(merged)}")
    print("Running mandatory predictive and calibration diagnostics...")
    test_metrics = run_test_metrics(merged)
    calibration, _ = run_calibration(merged)
    training_fit, _ = run_training_fit(rebuilt)
    data_summary, _, db_note = run_data_audit(rebuilt)
    rebuild_check = compare_rebuilt_to_export(rebuilt, baseline)

    print("Running recommended close-game, bootstrap, and MC stability analyses...")
    close_games = run_close_game_analysis(merged)
    bootstrap = run_pairwise_bootstrap(merged)
    stability, _, stability_note = run_mc_stability(rebuilt.train_home_prior)

    write_paper_ready_snippets(
        test_metrics,
        calibration,
        training_fit,
        close_games,
        bootstrap,
        stability,
        data_summary,
        db_note,
        mc_path,
        rebuilt.source,
    )
    report = write_console_report(
        test_metrics,
        calibration,
        training_fit,
        close_games,
        bootstrap,
        stability,
        rebuild_check,
        db_note,
        stability_note,
        rebuilt.source,
        mc_path,
    )

    print("\n" + report)
    print("\nSaved all outputs to:")
    print(cfg.OUTPUT_DIR)
    print("\nPlease send back the entire revision_outputs folder as a ZIP.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nFATAL ERROR")
        print(type(exc).__name__ + ": " + str(exc))
        raise
