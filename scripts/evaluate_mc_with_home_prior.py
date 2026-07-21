from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


def logit(p: np.ndarray | float) -> np.ndarray | float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1 / (1 + np.exp(-z))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MC outputs against baselines and add home-prior MC calibration.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--mc", required=True)
    parser.add_argument("--out", default=None, help="Optional CSV for the evaluation summary")
    args = parser.parse_args()

    base = pd.read_csv(args.baseline)
    mc = pd.read_csv(args.mc)
    for frame in (base, mc):
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
        frame.columns = [str(c).strip() for c in frame.columns]

    merged = base.merge(mc, on=["date", "home_team", "visitor_team"], how="left")
    if "status" in merged.columns:
        valid = merged[merged["status"].eq("ok")].copy()
    else:
        valid = merged.dropna(subset=["mc_home_win_prob", "mc_away_win_prob"]).copy()

    valid["mc_tie_normalized"] = valid["mc_home_win_prob"] / (valid["mc_home_win_prob"] + valid["mc_away_win_prob"])
    home_prior_train = float(valid["const_home_prior"].dropna().iloc[0])
    alpha_home = float(logit(home_prior_train))
    valid["mc_home_prior_calibrated"] = sigmoid(logit(valid["mc_tie_normalized"].to_numpy()) + alpha_home)

    y = valid["actual_home_win"].astype(int).to_numpy()

    def summarize(name: str, values: np.ndarray) -> dict[str, float | str]:
        p = np.clip(np.asarray(values, dtype=float), 1e-6, 1 - 1e-6)
        return {
            "Method": name,
            "Acc.": accuracy_score(y, p >= 0.5),
            "Brier": brier_score_loss(y, p),
            "Log loss": log_loss(y, p, labels=[0, 1]),
            "AUC": roc_auc_score(y, p),
        }

    rows = [
        summarize("Constant home prior", valid["const_home_prior"].to_numpy()),
        summarize("Training-tuned Elo", valid["elo_prob"].to_numpy()),
        summarize("Rolling logistic regression", valid["rolling_logreg_prob"].to_numpy()),
        summarize("Elo-augmented rolling logistic", valid["elo_augmented_logreg_prob"].to_numpy()),
        summarize("MC, raw home probability", valid["mc_home_win_prob"].to_numpy()),
        summarize("MC, tie-normalized probability", valid["mc_tie_normalized"].to_numpy()),
        summarize("MC + home prior", valid["mc_home_prior_calibrated"].to_numpy()),
    ]
    summary = pd.DataFrame(rows)
    print("Valid games:", len(valid), "of", len(merged))
    print("Training home prior:", f"{home_prior_train:.6f}", "logit shift:", f"{alpha_home:.6f}")
    print(summary.to_string(index=False, formatters={c: (lambda x: f"{x:.3f}") for c in ["Acc.", "Brier", "Log loss", "AUC"]}))
    print()
    print("Diagnostics")
    print("Observed home-win rate:", f"{valid['actual_home_win'].mean():.3f}")
    print("Mean raw MC home-win probability:", f"{valid['mc_home_win_prob'].mean():.3f}")
    print("Mean tie-normalized MC home-win probability:", f"{valid['mc_tie_normalized'].mean():.3f}")
    print("Mean home-prior-calibrated MC probability:", f"{valid['mc_home_prior_calibrated'].mean():.3f}")
    print("Mean simulated tie rate:", f"{valid['mc_tie_rate'].mean():.3f}")
    margin_error = (valid["mc_home_score_mean"] - valid["mc_visitor_score_mean"]) - (valid["home_pts"] - valid["visitor_pts"])
    total_bias = (valid["mc_home_score_mean"] + valid["mc_visitor_score_mean"]) - (valid["home_pts"] + valid["visitor_pts"])
    print("Mean-score margin MAE:", f"{np.abs(margin_error).mean():.2f} points")
    print("Mean signed total-score error:", f"{total_bias.mean():+.2f} points")
    if "runtime_sec" in valid.columns:
        print("Median runtime:", f"{valid['runtime_sec'].median():.1f} s")
        print("95th percentile runtime:", f"{valid['runtime_sec'].quantile(0.95):.1f} s")
        print("Mean runtime, incl. outliers:", f"{valid['runtime_sec'].mean():.1f} s")

    if args.out:
        summary.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
