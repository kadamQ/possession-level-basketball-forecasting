from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

"""
Cached Monte Carlo export helper for the research simulator.

Purpose
-------
The original batch_mc_export.py constructs a new Simulation object in every epoch.
That is faithful, but expensive because Simulation -> GameBuilder -> TeamBuilder
rebuilds rosters and reloads database tables repeatedly. This helper caches the
GameBuilder once per target game and reuses the prepared team/roster state across
epochs. It keeps the same possession logic by default.

Use this script only with a database you are authorized to process. The public
release does not include source tables. The ``original`` rebound mode reproduces the
study implementation; ``offense-team`` is an explicitly different model variant.
"""

import argparse
import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import multimode
from typing import Dict, Literal

import numpy as np
import pandas as pd

from simulator.game_service import GameBuilder
from simulator.tools import GameTools


@dataclass(frozen=True)
class TeamRef:
    full_name: str
    short_name: str
    city_name: str


TEAM_MAP: Dict[str, TeamRef] = {
    "Atlanta Hawks": TeamRef("Atlanta Hawks", "ATL", "Atlanta"),
    "Boston Celtics": TeamRef("Boston Celtics", "BOS", "Boston"),
    "Charlotte Hornets": TeamRef("Charlotte Hornets", "CHA", "Charlotte"),
    "Chicago Bulls": TeamRef("Chicago Bulls", "CHI", "Chicago"),
    "Cleveland Cavaliers": TeamRef("Cleveland Cavaliers", "CLE", "Cleveland"),
    "Dallas Mavericks": TeamRef("Dallas Mavericks", "DAL", "Dallas"),
    "Denver Nuggets": TeamRef("Denver Nuggets", "DEN", "Denver"),
    "Detroit Pistons": TeamRef("Detroit Pistons", "DET", "Detroit"),
    "Golden State Warriors": TeamRef("Golden State Warriors", "GSW", "Golden State"),
    "Houston Rockets": TeamRef("Houston Rockets", "HOU", "Houston"),
    "Indiana Pacers": TeamRef("Indiana Pacers", "IND", "Indiana"),
    "Los Angeles Clippers": TeamRef("Los Angeles Clippers", "LAC", "L.A. Clippers"),
    "Los Angeles Lakers": TeamRef("Los Angeles Lakers", "LAL", "L.A. Lakers"),
    "Miami Heat": TeamRef("Miami Heat", "MIA", "Miami"),
    "Milwaukee Bucks": TeamRef("Milwaukee Bucks", "MIL", "Milwaukee"),
    "Minnesota Timberwolves": TeamRef("Minnesota Timberwolves", "MIN", "Minnesota"),
    "New York Knicks": TeamRef("New York Knicks", "NYK", "New York"),
    "Orlando Magic": TeamRef("Orlando Magic", "ORL", "Orlando"),
    "Phoenix Suns": TeamRef("Phoenix Suns", "PHX", "Phoenix"),
    "Portland Trail Blazers": TeamRef("Portland Trail Blazers", "POR", "Portland"),
    "Sacramento Kings": TeamRef("Sacramento Kings", "SAC", "Sacramento"),
    "San Antonio Spurs": TeamRef("San Antonio Spurs", "SAS", "San Antonio"),
    "Utah Jazz": TeamRef("Utah Jazz", "UTA", "Utah"),
    "Philadelphia 76ers": TeamRef("Philadelphia 76ers", "PHI", "Philadelphia"),
    "Philadelphia Sixers": TeamRef("Philadelphia Sixers", "PHI", "Philadelphia"),
    # Historical franchise alias; adjust to match the local database.
    "New Jersey Nets": TeamRef("New Jersey Nets", "BRK", "New Jersey"),
    "Brooklyn Nets": TeamRef("Brooklyn Nets", "BRK", "Brooklyn"),
    # Historical franchise alias; adjust to match the local database.
    "Seattle SuperSonics": TeamRef("Seattle SuperSonics", "OKC", "Seattle"),
    "Oklahoma City Thunder": TeamRef("Oklahoma City Thunder", "OKC", "Oklahoma City"),
    "Washington Bullets": TeamRef("Washington Bullets", "WAS", "Washington"),
    "Washington Wizards": TeamRef("Washington Wizards", "WAS", "Washington"),
}


def season_from_date(date_str: str) -> str:
    dt = pd.to_datetime(date_str)
    start_year = dt.year if dt.month >= 10 else dt.year - 1
    return f"{start_year}-{start_year + 1}"


def normalize_game_type(value: str) -> str:
    v = str(value).strip().lower()
    if v in {"regular", "regular season", "regular_season"}:
        return "regular"
    if v in {"playoff", "playoffs"}:
        return "playoff"
    raise ValueError(f"Unsupported game_type: {value!r}")


def resolve_team(full_name: str) -> TeamRef:
    key = str(full_name).strip()
    if key not in TEAM_MAP:
        raise KeyError(f"Team {key!r} is not in TEAM_MAP.")
    return TEAM_MAP[key]


def safe_mode(values: list[int]) -> int:
    modes = multimode(values)
    return int(modes[0] if modes else values[0])


def game_pace(game: GameBuilder) -> int:
    return int(game.home.team_df["Pace"].iloc[0] + game.away.team_df["Pace"].iloc[0])


def play_cached_epoch(
    game: GameBuilder,
    rebound_mode: Literal["original", "offense-team"] = "original",
    max_recursive_possessions: int = 1000,
) -> tuple[int, int]:
    """Play one simulated game using a cached GameBuilder."""
    game.has_ball = game.tip_off()
    home_pts = 0
    away_pts = 0
    recursive_guard = 0

    def possession() -> None:
        nonlocal home_pts, away_pts, recursive_guard
        recursive_guard += 1
        if recursive_guard > max_recursive_possessions * max(1, game_pace(game)):
            raise RuntimeError("Recursive possession guard triggered; check ORB logic.")

        has_ball = game.has_ball
        oncourt = game.on_court(has_ball.roster)
        touches_ball = game.in_current_play(oncourt, has_ball.roster)

        if game.simulate_stat(touches_ball, "TOV"):
            game.switch_possession()
            return

        attempt = game.shot_attempt(touches_ball)
        if attempt > 0:
            if has_ball.h_or_a == "home":
                home_pts += int(attempt)
            else:
                away_pts += int(attempt)
            game.switch_possession()
            return

        if rebound_mode == "original":
            # Reproduces the study implementation.
            orb = float(game.home.team_df["ORB"].iloc[0]) / 100
        else:
            # Corrected version for a separate experiment: use the current offensive team.
            orb = float(has_ball.team_df["ORB"].iloc[0]) / 100

        if GameTools.step(orb):
            possession()
        else:
            game.switch_possession()

    for _ in range(game_pace(game)):
        possession()
    return home_pts, away_pts


def run_single_game_cached(
    db_uri: str | None,
    date_str: str,
    home_team_name: str,
    visitor_team_name: str,
    epochs: int,
    game_type: str,
    rebound_mode: Literal["original", "offense-team"] = "original",
    seed: int | None = None,
) -> dict:
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    home = resolve_team(home_team_name)
    away = resolve_team(visitor_team_name)
    season = season_from_date(date_str)

    t0 = time.perf_counter()
    game = GameBuilder(
        db_host=db_uri,
        season=season,
        home_team=home,
        away_team=away,
        game_date=date_str,
        game_type=game_type,
    )

    home_scores: list[int] = []
    visitor_scores: list[int] = []
    for _ in range(epochs):
        h, a = play_cached_epoch(game, rebound_mode=rebound_mode)
        home_scores.append(h)
        visitor_scores.append(a)
    runtime_sec = time.perf_counter() - t0

    home_arr = np.asarray(home_scores)
    visitor_arr = np.asarray(visitor_scores)
    home_wins = int(np.sum(home_arr > visitor_arr))
    away_wins = int(np.sum(visitor_arr > home_arr))
    ties = int(np.sum(home_arr == visitor_arr))

    return {
        "date": date_str,
        "home_team": home_team_name,
        "visitor_team": visitor_team_name,
        "season": season,
        "game_type": game_type,
        "epochs": epochs,
        "rebound_mode": rebound_mode,
        "mc_home_win_prob": home_wins / epochs,
        "mc_away_win_prob": away_wins / epochs,
        "mc_tie_rate": ties / epochs,
        "mc_home_score_mean": float(home_arr.mean()),
        "mc_visitor_score_mean": float(visitor_arr.mean()),
        "mc_home_score_mode": safe_mode(home_scores),
        "mc_visitor_score_mode": safe_mode(visitor_scores),
        "runtime_sec": runtime_sec,
        "status": "ok",
        "error": "",
    }


def already_done(output_path: Path) -> set[tuple[str, str, str, int, str]]:
    if not output_path.exists():
        return set()
    old = pd.read_csv(output_path, on_bad_lines="skip")
    required = {"date", "home_team", "visitor_team", "epochs", "rebound_mode"}
    if not required.issubset(old.columns):
        return set()
    done = set()
    for _, row in old.iterrows():
        try:
            done.add((str(row["date"]), str(row["home_team"]), str(row["visitor_team"]), int(row["epochs"]), str(row["rebound_mode"])))
        except Exception:
            continue
    return done


def write_row(output_path: Path, row_dict: dict) -> None:
    out_df = pd.DataFrame([row_dict])
    out_df.to_csv(output_path, mode="a" if output_path.exists() else "w", header=not output_path.exists(), index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV with date, home_team, visitor_team")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--db-uri", default=None)
    parser.add_argument("--game-type", default="regular")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-empty-individual-history", action="store_true",
                        help="Accepted for compatibility; edge-case failures are written as status=error.")
    parser.add_argument("--rebound-mode", choices=["original", "offense-team", "offense"], default="original")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    game_type = normalize_game_type(args.game_type)
    input_path = Path(args.input)
    output_path = Path(args.output)
    df = pd.read_csv(input_path)
    missing = {"date", "home_team", "visitor_team"} - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
    if args.limit is not None:
        df = df.head(args.limit).copy()

    done = already_done(output_path) if args.resume else set()
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        mode_key = "offense-team" if args.rebound_mode == "offense" else args.rebound_mode
        key = (str(row.date), str(row.home_team), str(row.visitor_team), int(args.epochs), mode_key)
        if key in done:
            print(f"[{idx}/{len(df)}] SKIP {row.date} {row.home_team} vs {row.visitor_team}")
            continue
        print(f"[{idx}/{len(df)}] RUN  {row.date} {row.home_team} vs {row.visitor_team}")
        try:
            result = run_single_game_cached(
                db_uri=args.db_uri,
                date_str=str(row.date),
                home_team_name=str(row.home_team),
                visitor_team_name=str(row.visitor_team),
                epochs=int(args.epochs),
                game_type=game_type,
                rebound_mode=("offense-team" if args.rebound_mode == "offense" else args.rebound_mode),
                seed=args.seed,
            )
        except Exception as exc:
            result = {
                "date": str(row.date),
                "home_team": str(row.home_team),
                "visitor_team": str(row.visitor_team),
                "season": season_from_date(str(row.date)),
                "game_type": game_type,
                "epochs": int(args.epochs),
                "rebound_mode": ("offense-team" if args.rebound_mode == "offense" else args.rebound_mode),
                "mc_home_win_prob": np.nan,
                "mc_away_win_prob": np.nan,
                "mc_tie_rate": np.nan,
                "mc_home_score_mean": np.nan,
                "mc_visitor_score_mean": np.nan,
                "mc_home_score_mode": np.nan,
                "mc_visitor_score_mode": np.nan,
                "runtime_sec": np.nan,
                "status": "error",
                "error": str(exc).replace(",", " ").replace("\n", " ").replace("\r", " "),
            }
            print(f"[{idx}/{len(df)}] ERROR -> {exc}")
        write_row(output_path, result)
        done.add(key)
    print(f"Done. Output written to: {output_path}")


if __name__ == "__main__":
    main()

# Backward-compatible aliases for runtime_benchmark_cached.py in the last-day pack.
# The fallback flag is accepted by the CLI below via monkey-patching argparse in a later version;
# for the current project, failed edge-case games are written as status='error' and skipped in evaluation.
def install_empty_individual_history_fallback() -> None:
    return None

run_single_game = run_single_game_cached
