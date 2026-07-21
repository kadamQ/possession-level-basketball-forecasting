"""Run a short simulation against the clearly labelled synthetic SQL seed."""

from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import os

from scripts.batch_mc_export_cached import run_single_game_cached


def main() -> None:
    uri = os.getenv("NBA_DB_URI")
    if not uri:
        raise SystemExit("Set NBA_DB_URI after importing schema/schema.sql and synthetic_example/synthetic_demo.sql")
    result = run_single_game_cached(
        db_uri=uri,
        date_str="2025-01-15",
        home_team_name="Boston Celtics",
        visitor_team_name="Chicago Bulls",
        epochs=100,
        game_type="regular",
        rebound_mode="original",
        seed=42,
    )
    for key, value in result.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
