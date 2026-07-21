from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import platform
import statistics
import sys
from pathlib import Path

import pandas as pd

from scripts.batch_mc_export_cached import run_single_game_cached, normalize_game_type


def cpu_name() -> str:
    try:
        text = Path('/proc/cpuinfo').read_text(errors='ignore')
        for line in text.splitlines():
            if 'model name' in line:
                return line.split(':', 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or 'unknown CPU'


def main() -> None:
    parser = argparse.ArgumentParser(description='Cached runtime benchmark for one representative game.')
    parser.add_argument('--input', required=True, help='CSV with at least one row: date,home_team,visitor_team')
    parser.add_argument('--db-uri', required=True)
    parser.add_argument('--game-type', default='regular')
    parser.add_argument('--epochs', default='100,500,1000,5000')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', default='runtime_benchmark_cached.csv')
    parser.add_argument('--rebound-mode', choices=['original', 'offense-team', 'offense'], default='original')
    parser.add_argument('--allow-empty-individual-history', action='store_true', help='Accepted for command compatibility.')
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df.columns = [str(c).strip() for c in df.columns]
    row = df.iloc[0]
    budgets = [int(x.strip()) for x in args.epochs.split(',') if x.strip()]
    game_type = normalize_game_type(args.game_type)
    rebound_mode = 'offense-team' if args.rebound_mode == 'offense' else args.rebound_mode

    rows = []
    print('Hardware / software:')
    print('CPU:', cpu_name())
    print('Python:', sys.version.split()[0])
    print('Platform:', platform.platform())
    print('Game:', row['date'], row['home_team'], 'vs', row['visitor_team'])
    print('Rebound mode:', rebound_mode)

    for epochs in budgets:
        runtimes = []
        ok_count = 0
        for rep in range(1, args.repeats + 1):
            result = run_single_game_cached(
                db_uri=args.db_uri,
                date_str=str(row['date']),
                home_team_name=str(row['home_team']),
                visitor_team_name=str(row['visitor_team']),
                epochs=epochs,
                game_type=game_type,
                rebound_mode=rebound_mode,
            )
            runtime = float(result.get('runtime_sec', 0.0))
            runtimes.append(runtime)
            ok_count += int(result.get('status') == 'ok')
            print(f'epochs={epochs} rep={rep} runtime={runtime:.3f}s status={result.get("status")}')
        rows.append({
            'epochs': epochs,
            'repeats': args.repeats,
            'successful_repeats': ok_count,
            'mean_runtime_sec': statistics.mean(runtimes),
            'std_runtime_sec': statistics.stdev(runtimes) if len(runtimes) > 1 else 0.0,
            'mean_ms_per_epoch': statistics.mean(runtimes) * 1000.0 / epochs,
            'cpu': cpu_name(),
            'python': sys.version.split()[0],
            'platform': platform.platform(),
            'rebound_mode': rebound_mode,
        })

    out = pd.DataFrame(rows)
    out.to_csv(args.output, index=False)
    print('\nSaved:', args.output)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
