"""Weekly Astros pitching health snapshot.

Captures a longitudinal record so we can study how staff health evolves week to week.
Designed to run from a scheduled agent on Monday morning.

Outputs:
- data/processed/team_pitching_health/<YYYY-MM-DD>.parquet — per-team IL burden snapshot
- data/processed/team_pitching_health/<YYYY-MM-DD>_open_il.parquet — currently-open Astros IL stints
- data/processed/team_pitching_health/log.md — append-only narrative trail (one line per run)

Run:
    python -m src.weekly_snapshot
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd

# Ensure the project root is on sys.path so `python -m src.weekly_snapshot` works
# both from the repo root and from a worktree.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pitching_data import (  # noqa: E402
    ASTROS_TEAM_ID, MLB_TEAMS,
    build_pitcher_il_stints, current_il_status, team_il_burden,
)

CURRENT_SEASON = date.today().year
LOOKBACK = list(range(2023, CURRENT_SEASON + 1))
SNAPSHOT_DIR = PROJECT_ROOT / 'data' / 'processed' / 'team_pitching_health'
LOG_PATH = SNAPSHOT_DIR / 'log.md'


def main() -> int:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    today_str = today.isoformat()

    # Force-refresh the *current* season only. Past seasons don't change, so we let cache stand.
    # We do this by deleting the current-season cache before building.
    current_cache_glob = (PROJECT_ROOT / 'data' / 'raw' / 'transactions').glob(
        f'{CURRENT_SEASON}_*.parquet'
    )
    deleted = 0
    for p in current_cache_glob:
        p.unlink()
        deleted += 1
    print(f'Cleared {deleted} current-season transaction cache files.')

    # Also drop the combined processed cache so it rebuilds with the fresh data.
    combined_cache = (PROJECT_ROOT / 'data' / 'processed'
                      / f'pitcher_il_stints_{LOOKBACK[0]}_{LOOKBACK[-1]}.parquet')
    if combined_cache.exists():
        combined_cache.unlink()
        print(f'Cleared combined processed cache: {combined_cache.name}')

    print(f'Fetching IL stints for seasons {LOOKBACK}...')
    stints = build_pitcher_il_stints(LOOKBACK)
    print(f'Loaded {len(stints)} stints across {len(LOOKBACK)} seasons.')

    # League-wide team burden snapshot for the current season
    burden = team_il_burden(stints[stints['season'] == CURRENT_SEASON], asof=today)
    abbr_map = {tid: ab for tid, ab, _ in MLB_TEAMS}
    name_map = {tid: nm for tid, _, nm in MLB_TEAMS}
    burden['team_abbr'] = burden['team_id'].map(abbr_map)
    burden['team_name'] = burden['team_id'].map(name_map)
    burden['snapshot_date'] = pd.Timestamp(today)

    burden_path = SNAPSHOT_DIR / f'{today_str}.parquet'
    burden.to_parquet(burden_path, index=False)
    print(f'Wrote {burden_path.name} ({len(burden)} teams).')

    # Currently-injured Astros pitchers
    open_now = current_il_status(stints[stints['season'] == CURRENT_SEASON], ASTROS_TEAM_ID)
    open_now['snapshot_date'] = pd.Timestamp(today)
    open_path = SNAPSHOT_DIR / f'{today_str}_astros_open_il.parquet'
    open_now.to_parquet(open_path, index=False)
    print(f'Wrote {open_path.name} ({len(open_now)} open stints).')

    # Append a one-line narrative log entry
    astros_row = burden[burden['team_id'] == ASTROS_TEAM_ID]
    if not astros_row.empty:
        astros_days = int(astros_row['il_days'].iloc[0])
        astros_rank = int((burden['il_days'] >= astros_days).sum())
    else:
        astros_days = 0
        astros_rank = -1
    league_avg = float(burden['il_days'].mean()) if not burden.empty else 0.0

    log_line = (
        f'- **{today_str}**: Astros {astros_days} pitcher IL-days '
        f'(rank #{astros_rank}/30, league avg {league_avg:.1f}), '
        f'{len(open_now)} pitchers currently on IL.\n'
    )
    if not LOG_PATH.exists():
        LOG_PATH.write_text(
            '# Astros pitching health — weekly log\n\n'
            'One line per snapshot run. See dated `.parquet` files for the full data.\n\n',
            encoding='utf-8',
        )
    with LOG_PATH.open('a', encoding='utf-8') as f:
        f.write(log_line)
    print(f'Appended log entry: {log_line.strip()}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
