from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

KEYS = ["date", "home_team", "visitor_team"]
PROB_COLS = ["mc_home_win_prob", "mc_away_win_prob", "mc_tie_rate"]
SCORE_COLS = ["mc_home_score_mean", "mc_visitor_score_mean"]


def _logit(p: np.ndarray | float) -> np.ndarray | float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1 / (1 + np.exp(-x))


def _summarize(name: str, y: np.ndarray, p: np.ndarray) -> dict:
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    return {
        "Method": name,
        "N": int(len(y)),
        "Acc.": accuracy_score(y, pred),
        "Brier": brier_score_loss(y, p),
        "Log loss": log_loss(y, p, labels=[0, 1]),
        "AUC": roc_auc_score(y, p),
        "Mean probability": float(np.mean(p)),
    }


def _valid_mc_rows(df: pd.DataFrame) -> pd.Series:
    status_ok = pd.Series(True, index=df.index)
    if "status" in df.columns:
        status_ok = df["status"].fillna("ok").astype(str).str.lower().eq("ok")
    required = ["mc_home_win_prob", "mc_away_win_prob"]
    return status_ok & df[required].notna().all(axis=1)


def _load_one_mc(path: str | Path, suffix: str) -> pd.DataFrame:
    path = Path(path)
    mc = pd.read_csv(path)
    missing = set(KEYS + ["mc_home_win_prob", "mc_away_win_prob"]) - set(mc.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    mc = mc[_valid_mc_rows(mc)].copy()
    keep = KEYS + [c for c in PROB_COLS + SCORE_COLS + ["runtime_sec", "epochs"] if c in mc.columns]
    mc = mc[keep].copy()
    rename = {c: f"{c}_{suffix}" for c in mc.columns if c not in KEYS}
    return mc.rename(columns=rename)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--mc-files", required=True,
                        help="Comma-separated list of MC prediction CSV files.")
    parser.add_argument("--out-metrics", default="evaluation_mc_run_average_with_home_prior.csv")
    parser.add_argument("--out-diagnostics", default="diagnostics_mc_run_average.csv")
    parser.add_argument("--out-average", default="mc_predictions_run_average.csv")
    args = parser.parse_args()

    baseline = pd.read_csv(args.baseline)
    if "actual_home_win" not in baseline.columns:
        baseline["actual_home_win"] = (baseline["home_pts"] > baseline["visitor_pts"]).astype(int)
    mc_files = [p.strip() for p in args.mc_files.split(",") if p.strip()]
    if len(mc_files) < 1:
        raise ValueError("Provide at least one MC file via --mc-files")

    merged = baseline.copy()
    suffixes = []
    for idx, mc_file in enumerate(mc_files, start=1):
        suffix = f"r{idx}"
        suffixes.append(suffix)
        merged = merged.merge(_load_one_mc(mc_file, suffix), on=KEYS, how="inner")

    if merged.empty:
        raise ValueError("No common valid games after merging MC files with the baseline table.")

    y = merged["actual_home_win"].astype(int).to_numpy()
    # Training home prior is stored in the baseline table as a constant predicted probability.
    if "const_home_prior" in merged.columns:
        train_home_prior = float(merged["const_home_prior"].dropna().iloc[0])
    else:
        train_home_prior = float(np.mean(y))
    home_logit_shift = float(_logit(train_home_prior))

    metric_rows = []
    # Baselines, if present.
    baseline_cols = [
        ("Constant home prior", "const_home_prior"),
        ("Training-tuned Elo", "elo_prob"),
        ("Rolling logistic regression", "rolling_logreg_prob"),
        ("Elo-augmented rolling logistic", "elo_augmented_logreg_prob"),
    ]
    for label, col in baseline_cols:
        if col in merged.columns:
            metric_rows.append(_summarize(label, y, merged[col].to_numpy(dtype=float)))

    # Individual MC files and run_average average.
    raw_cols, away_cols, tie_cols, hs_cols, vs_cols, rt_cols = [], [], [], [], [], []
    for idx, suffix in enumerate(suffixes, start=1):
        hcol = f"mc_home_win_prob_{suffix}"
        acol = f"mc_away_win_prob_{suffix}"
        tcol = f"mc_tie_rate_{suffix}"
        raw_cols.append(hcol)
        away_cols.append(acol)
        if tcol in merged.columns:
            tie_cols.append(tcol)
        if f"mc_home_score_mean_{suffix}" in merged.columns:
            hs_cols.append(f"mc_home_score_mean_{suffix}")
        if f"mc_visitor_score_mean_{suffix}" in merged.columns:
            vs_cols.append(f"mc_visitor_score_mean_{suffix}")
        if f"runtime_sec_{suffix}" in merged.columns:
            rt_cols.append(f"runtime_sec_{suffix}")

        raw = merged[hcol].to_numpy(dtype=float)
        away = merged[acol].to_numpy(dtype=float)
        norm = raw / np.clip(raw + away, 1e-12, None)
        hp = _sigmoid(_logit(norm) + home_logit_shift)
        label = Path(mc_files[idx - 1]).stem
        metric_rows.append(_summarize(f"{label}: MC raw", y, raw))
        metric_rows.append(_summarize(f"{label}: MC tie-normalized", y, norm))
        metric_rows.append(_summarize(f"{label}: MC + home prior", y, hp))

    run_average = merged[KEYS + ["home_pts", "visitor_pts", "actual_home_win"]].copy()
    run_average["mc_home_win_prob"] = merged[raw_cols].mean(axis=1)
    run_average["mc_away_win_prob"] = merged[away_cols].mean(axis=1)
    if tie_cols:
        run_average["mc_tie_rate"] = merged[tie_cols].mean(axis=1)
    if hs_cols:
        run_average["mc_home_score_mean"] = merged[hs_cols].mean(axis=1)
    if vs_cols:
        run_average["mc_visitor_score_mean"] = merged[vs_cols].mean(axis=1)
    if rt_cols:
        run_average["runtime_sec_mean_across_runs"] = merged[rt_cols].mean(axis=1)
        run_average["runtime_sec_sum_across_runs"] = merged[rt_cols].sum(axis=1)
    run_average["epochs_effective"] = 1000 * len(suffixes)
    run_average["status"] = "ok"
    run_average.to_csv(args.out_average, index=False)

    eraw = run_average["mc_home_win_prob"].to_numpy(dtype=float)
    eaway = run_average["mc_away_win_prob"].to_numpy(dtype=float)
    enorm = eraw / np.clip(eraw + eaway, 1e-12, None)
    ehp = _sigmoid(_logit(enorm) + home_logit_shift)
    metric_rows.append(_summarize(f"MC run average ({len(suffixes)} runs), raw", y, eraw))
    metric_rows.append(_summarize(f"MC run average ({len(suffixes)} runs), tie-normalized", y, enorm))
    metric_rows.append(_summarize(f"MC run average ({len(suffixes)} runs), + home prior", y, ehp))

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(args.out_metrics, index=False)

    diagnostics = {
        "valid_games_common_to_all_runs": int(len(merged)),
        "num_mc_runs": int(len(suffixes)),
        "training_home_prior": train_home_prior,
        "home_prior_logit_shift": home_logit_shift,
        "observed_home_win_rate": float(np.mean(y)),
        "run_average_mean_raw_mc_home_prob": float(np.mean(eraw)),
        "run_average_mean_tie_normalized_prob": float(np.mean(enorm)),
        "run_average_mean_home_prior_prob": float(np.mean(ehp)),
    }
    if "mc_tie_rate" in run_average.columns:
        diagnostics["run_average_mean_tie_rate"] = float(run_average["mc_tie_rate"].mean())
    if {"mc_home_score_mean", "mc_visitor_score_mean"}.issubset(run_average.columns):
        sim_margin = run_average["mc_home_score_mean"] - run_average["mc_visitor_score_mean"]
        obs_margin = run_average["home_pts"] - run_average["visitor_pts"]
        sim_total = run_average["mc_home_score_mean"] + run_average["mc_visitor_score_mean"]
        obs_total = run_average["home_pts"] + run_average["visitor_pts"]
        diagnostics["run_average_mean_score_margin_mae"] = float(np.mean(np.abs(sim_margin - obs_margin)))
        diagnostics["run_average_mean_signed_total_score_error"] = float(np.mean(sim_total - obs_total))
    if "runtime_sec_mean_across_runs" in run_average.columns:
        diagnostics["run_average_mean_runtime_sec_per_run"] = float(run_average["runtime_sec_mean_across_runs"].mean())
        diagnostics["run_average_median_runtime_sec_per_run"] = float(run_average["runtime_sec_mean_across_runs"].median())

    pd.DataFrame([diagnostics]).to_csv(args.out_diagnostics, index=False)

    print(f"Common valid games: {len(merged)}")
    print(f"Training home prior: {train_home_prior:.6f}; logit shift: {home_logit_shift:.6f}")
    print(metrics.round(4).to_string(index=False))
    print(f"\nSaved metrics: {args.out_metrics}")
    print(f"Saved diagnostics: {args.out_diagnostics}")
    print(f"Saved run_average predictions: {args.out_average}")


if __name__ == "__main__":
    main()
