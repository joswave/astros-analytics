"""Shared data layer for Astros pitching analyses.

Three responsibilities:
1. Pull and parse MLB Stats API IL transactions into pitcher-stint records.
2. Pull Statcast pitch-by-pitch data and aggregate per-pitcher / per-team.
3. Cache derived tables under data/processed/ as parquet so notebooks are fast.

Used by:
- notebooks/astros_pitching_health.ipynb (weekly dashboard)
- notebooks/astros_pitching_philosophy.ipynb (deep dive)
- src/weekly_snapshot.py (scheduled run)
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
import statsapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / 'data' / 'raw'
PROCESSED_DIR = PROJECT_ROOT / 'data' / 'processed'

# All 30 MLB clubs with the abbreviations Statcast uses in `home_team` / `away_team`.
MLB_TEAMS: list[tuple[int, str, str]] = [
    (108, 'LAA', 'Los Angeles Angels'),
    (109, 'AZ',  'Arizona Diamondbacks'),
    (110, 'BAL', 'Baltimore Orioles'),
    (111, 'BOS', 'Boston Red Sox'),
    (112, 'CHC', 'Chicago Cubs'),
    (113, 'CIN', 'Cincinnati Reds'),
    (114, 'CLE', 'Cleveland Guardians'),
    (115, 'COL', 'Colorado Rockies'),
    (116, 'DET', 'Detroit Tigers'),
    (117, 'HOU', 'Houston Astros'),
    (118, 'KC',  'Kansas City Royals'),
    (119, 'LAD', 'Los Angeles Dodgers'),
    (120, 'WSH', 'Washington Nationals'),
    (121, 'NYM', 'New York Mets'),
    (133, 'OAK', 'Athletics'),  # Statcast still uses OAK historically; ATH is the new abbrev
    (134, 'PIT', 'Pittsburgh Pirates'),
    (135, 'SD',  'San Diego Padres'),
    (136, 'SEA', 'Seattle Mariners'),
    (137, 'SF',  'San Francisco Giants'),
    (138, 'STL', 'St. Louis Cardinals'),
    (139, 'TB',  'Tampa Bay Rays'),
    (140, 'TEX', 'Texas Rangers'),
    (141, 'TOR', 'Toronto Blue Jays'),
    (142, 'MIN', 'Minnesota Twins'),
    (143, 'PHI', 'Philadelphia Phillies'),
    (144, 'ATL', 'Atlanta Braves'),
    (145, 'CWS', 'Chicago White Sox'),
    (146, 'MIA', 'Miami Marlins'),
    (147, 'NYY', 'New York Yankees'),
    (158, 'MIL', 'Milwaukee Brewers'),
]
ASTROS_TEAM_ID = 117

# IL transactions are typeCode='SC' (Status Change). The category lives in the
# free-text description string. These regexes pull pitcher (RHP/LHP) IL events.
_IL_PLACE = re.compile(
    r'placed\s+(RHP|LHP)\s+(.+?)\s+on the (10|15|60)-day injured list',
    re.IGNORECASE,
)
_IL_TRANSFER = re.compile(
    r'transferred\s+(RHP|LHP)\s+(.+?)\s+from the (10|15|60)-day injured list '
    r'to the (10|15|60)-day injured list',
    re.IGNORECASE,
)
_IL_ACTIVATE = re.compile(
    r'(?:activated|reinstated)\s+(RHP|LHP)\s+(.+?)\s+from the (10|15|60)-day injured list',
    re.IGNORECASE,
)


def safe_fetch(label: str, fn, *args, **kwargs):
    """Wrap an API call so failures give a useful message instead of a raw traceback."""
    try:
        return fn(*args, **kwargs)
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(
            f"[{label}] HTTP error from upstream: {e}.\n"
            f"Possible causes: bad id, rate limit, season hasn't started, or endpoint changed."
        ) from e
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(f"[{label}] connection error: {e}. Check network.") from e
    except (KeyError, IndexError) as e:
        raise RuntimeError(
            f"[{label}] unexpected response shape ({type(e).__name__}: {e}). "
            f"The API may have changed or returned an empty payload."
        ) from e


# ---------------------------------------------------------------------------
# IL transactions
# ---------------------------------------------------------------------------

def fetch_team_transactions(team_id: int, season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Pull all transactions for one team-season. Cached to data/raw/transactions/."""
    cache_dir = RAW_DIR / 'transactions'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f'{season}_{team_id}.parquet'
    if cache.exists() and not force_refresh:
        return pd.read_parquet(cache)

    payload = safe_fetch(
        f'transactions team={team_id} season={season}',
        statsapi.get,
        'transactions',
        {'teamId': team_id, 'startDate': f'{season}-01-01', 'endDate': f'{season}-12-31'},
    )
    rows = []
    for t in payload.get('transactions', []):
        rows.append({
            'date': t.get('date'),
            'effective_date': t.get('effectiveDate'),
            'type_code': t.get('typeCode'),
            'type_desc': t.get('typeDesc'),
            'description': t.get('description', ''),
            'player_id': (t.get('person') or {}).get('id'),
            'player_name': (t.get('person') or {}).get('fullName'),
            'to_team_id': (t.get('toTeam') or {}).get('id'),
            'season': season,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df['date'] = pd.to_datetime(df['date'])
        df['effective_date'] = pd.to_datetime(df['effective_date'])
    df.to_parquet(cache, index=False)
    return df


def fetch_all_transactions(seasons: list[int], force_refresh: bool = False) -> pd.DataFrame:
    """Pull transactions for all 30 teams across the given seasons. ~30*N API calls, cached."""
    parts = []
    for season in seasons:
        for team_id, _abbr, _name in MLB_TEAMS:
            df = fetch_team_transactions(team_id, season, force_refresh=force_refresh)
            parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def extract_pitcher_il_stints(transactions: pd.DataFrame, season: int) -> pd.DataFrame:
    """Walk a transactions DataFrame to pair IL placements with activations per pitcher.

    Returns one row per stint with: player_id, player_name, team_id, season,
    placed_date, activated_date, days_on_il, il_type, reason, is_open (bool).

    Notes / limitations:
    - Only rows where the description starts with "placed RHP|LHP ..." are counted —
      transactions that omit the position prefix will be missed (rare).
    - 15→60 day transfers continue the stint, not a new one.
    - If a stint has no activation by season end, days_on_il is computed to the
      asof date passed below, and is_open=True.
    - Multiple separate stints per player in one season produce multiple rows.
    """
    if transactions.empty:
        return pd.DataFrame()

    df = transactions[transactions['type_code'] == 'SC'].copy()
    df = df[df['season'] == season].sort_values(['player_id', 'date'])

    # Cap open-stint duration at regular-season end (Oct 31). For the current
    # season we cap at today instead. Without this, past-season "open" stints
    # (where the activation transaction never appeared in the feed — usually
    # season-ending injuries) would extend through Dec 31 and inflate IL-days.
    season_end = date(season, 10, 31)
    asof = pd.Timestamp(min(date.today(), season_end))

    stints: list[dict] = []
    # Track open stints keyed by player_id so transfers extend them and activations close them.
    open_stints: dict[int, dict] = {}

    for _, row in df.iterrows():
        desc = row['description'] or ''
        pid = row['player_id']
        if pd.isna(pid):
            continue

        m_place = _IL_PLACE.search(desc)
        m_transfer = _IL_TRANSFER.search(desc)
        m_activate = _IL_ACTIVATE.search(desc)

        if m_place and pid not in open_stints:
            # Reason text is anything after the IL phrase, trimmed.
            reason = ''
            after = desc.split('injured list', 1)
            if len(after) > 1:
                reason = after[1].lstrip(' .').strip().rstrip('.')
            open_stints[pid] = {
                'player_id': int(pid),
                'player_name': row['player_name'],
                'team_id': row['to_team_id'],
                'season': season,
                'placed_date': row['date'],
                'activated_date': pd.NaT,
                'il_type': f"{m_place.group(3)}-day",
                'reason': reason,
                'position': m_place.group(1).upper(),
            }
        elif m_transfer and pid in open_stints:
            # Mark the transfer; new IL window replaces the old type but stint continues.
            open_stints[pid]['il_type'] = f"{m_transfer.group(4)}-day"
        elif m_activate and pid in open_stints:
            stint = open_stints.pop(pid)
            stint['activated_date'] = row['date']
            stints.append(stint)

    # Any stint still open at end-of-loop is genuinely open.
    for stint in open_stints.values():
        stints.append(stint)

    if not stints:
        return pd.DataFrame(columns=[
            'player_id', 'player_name', 'team_id', 'season', 'placed_date',
            'activated_date', 'days_on_il', 'il_type', 'reason', 'position', 'is_open',
        ])

    out = pd.DataFrame(stints)
    out['placed_date'] = pd.to_datetime(out['placed_date'])
    out['activated_date'] = pd.to_datetime(out['activated_date'])
    out['is_open'] = out['activated_date'].isna()
    end_date = out['activated_date'].fillna(asof)
    out['days_on_il'] = (end_date - out['placed_date']).dt.days.clip(lower=0)
    return out.reset_index(drop=True)


def build_pitcher_il_stints(seasons: list[int], force_refresh: bool = False) -> pd.DataFrame:
    """End-to-end: fetch transactions for all teams + parse stints. Cached to processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED_DIR / f'pitcher_il_stints_{min(seasons)}_{max(seasons)}.parquet'
    if cache.exists() and not force_refresh:
        return pd.read_parquet(cache)

    txns = fetch_all_transactions(seasons, force_refresh=force_refresh)
    parts = [extract_pitcher_il_stints(txns, s) for s in seasons]
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(cache, index=False)
    return out


def team_il_burden(stints: pd.DataFrame, asof: date | None = None) -> pd.DataFrame:
    """Total pitcher IL-days per team-season. asof clips open stints to that date.

    Returns columns: team_id, season, stints, players, il_days.
    """
    if stints.empty:
        return pd.DataFrame(columns=['team_id', 'season', 'stints', 'players', 'il_days'])

    df = stints.copy()
    if asof is not None:
        end = pd.Timestamp(asof)
        end_dates = df['activated_date'].fillna(end).clip(upper=end)
        df['days_on_il'] = (end_dates - df['placed_date']).dt.days.clip(lower=0)

    return (
        df.groupby(['team_id', 'season'], as_index=False)
          .agg(stints=('player_id', 'size'),
               players=('player_id', pd.Series.nunique),
               il_days=('days_on_il', 'sum'))
    )


# ---------------------------------------------------------------------------
# Statcast
# ---------------------------------------------------------------------------

def fetch_pitcher_statcast(season: int, force_refresh: bool = False) -> pd.DataFrame:
    """Pull Statcast pitch-by-pitch for one regular-season window. Cached.

    Heavy: ~700K rows per season, multi-minute first pull.
    """
    from pybaseball import statcast  # local import — pybaseball is a heavy dep

    cache_dir = RAW_DIR / 'statcast'
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f'{season}.parquet'
    if cache.exists() and not force_refresh:
        return pd.read_parquet(cache)

    # Regular season window — generous bounds; statcast() returns only days with games.
    start = f'{season}-03-15'
    end = f'{season}-10-15' if season < date.today().year else date.today().isoformat()
    df = safe_fetch(f'statcast {season}', statcast, start_dt=start, end_dt=end)
    df.to_parquet(cache, index=False)
    return df


def per_pitcher_arsenal(statcast_df: pd.DataFrame, min_pitches: int = 50) -> pd.DataFrame:
    """Aggregate per-pitcher per-season: 4-seam velo/spin, breaking-ball %, total pitches.

    Returns one row per pitcher with columns:
      pitcher_id, pitcher_name, team_abbr, total_pitches,
      ff_count, ff_velo_avg, ff_spin_avg,
      breaking_pct (SL+CB+KC+ST / total), fastball_pct (FF+SI+FC / total),
      ip_proxy (pitches / 15, rough innings estimate).
    """
    df = statcast_df.copy()
    if df.empty:
        return pd.DataFrame()

    df['team_abbr'] = df.apply(
        lambda r: r['home_team'] if r['inning_topbot'] == 'Top' else r['away_team'], axis=1
    )

    grouped = df.groupby(['pitcher', 'player_name', 'team_abbr'], as_index=False)
    agg = grouped.agg(
        total_pitches=('pitch_type', 'size'),
    )

    ff = df[df['pitch_type'] == 'FF'].groupby('pitcher').agg(
        ff_count=('pitch_type', 'size'),
        ff_velo_avg=('release_speed', 'mean'),
        ff_spin_avg=('release_spin_rate', 'mean'),
    ).reset_index()

    breaking_types = ('SL', 'CU', 'KC', 'ST', 'SV')
    fastball_types = ('FF', 'SI', 'FC')
    breaking_ct = df[df['pitch_type'].isin(breaking_types)].groupby('pitcher').size()
    fastball_ct = df[df['pitch_type'].isin(fastball_types)].groupby('pitcher').size()

    agg = agg.merge(ff, on='pitcher', how='left')
    agg['breaking_pct'] = agg['pitcher'].map(breaking_ct).fillna(0) / agg['total_pitches']
    agg['fastball_pct'] = agg['pitcher'].map(fastball_ct).fillna(0) / agg['total_pitches']
    agg['ip_proxy'] = agg['total_pitches'] / 15.0  # rough; ~15 pitches per inning

    agg = agg[agg['total_pitches'] >= min_pitches].copy()
    agg = agg.rename(columns={'pitcher': 'pitcher_id', 'player_name': 'pitcher_name'})
    return agg.reset_index(drop=True)


def org_philosophy_fingerprint(arsenal: pd.DataFrame, min_ip: int = 20) -> pd.DataFrame:
    """Equal-weight team-level pitching fingerprint, per the user's choice
    to focus on org philosophy rather than heavy-user impact.

    Filters to pitchers with ip_proxy >= min_ip, then averages each metric
    across that team's qualifying pitchers (each pitcher counted once).
    """
    qualifying = arsenal[arsenal['ip_proxy'] >= min_ip]
    return (
        qualifying.groupby('team_abbr', as_index=False)
                  .agg(qualifying_pitchers=('pitcher_id', 'nunique'),
                       ff_velo_avg=('ff_velo_avg', 'mean'),
                       ff_spin_avg=('ff_spin_avg', 'mean'),
                       breaking_pct=('breaking_pct', 'mean'),
                       fastball_pct=('fastball_pct', 'mean'))
    )


# ---------------------------------------------------------------------------
# Workload (current season, dashboard-focused)
# ---------------------------------------------------------------------------

def starter_workload(statcast_df: pd.DataFrame, team_abbr: str = 'HOU') -> pd.DataFrame:
    """Per-start workload for one team's starters in the loaded Statcast window.

    Returns one row per (pitcher, game_date): pitches, days_rest, opponent.
    days_rest comes from `pitcher_days_since_prev_game` which Statcast ships natively.
    """
    if statcast_df.empty:
        return pd.DataFrame()

    df = statcast_df.copy()
    df['team_abbr'] = df.apply(
        lambda r: r['home_team'] if r['inning_topbot'] == 'Top' else r['away_team'], axis=1
    )
    df = df[df['team_abbr'] == team_abbr]
    # A "start" = pitcher's first inning is inning 1 in that game. Easier: use sp_indicator
    # if available; else require inning min == 1 for the pitcher in that game.
    starts = (
        df.groupby(['pitcher', 'player_name', 'game_date'])
          .agg(min_inning=('inning', 'min'),
               pitches=('pitch_type', 'size'),
               days_rest=('pitcher_days_since_prev_game', 'first'),
               opponent=('away_team', 'first'))
          .reset_index()
    )
    starts = starts[starts['min_inning'] == 1].copy()
    starts = starts.rename(columns={'pitcher': 'pitcher_id', 'player_name': 'pitcher_name'})
    starts['pitches_per_inning'] = None  # filled by caller if desired
    return starts.sort_values('game_date').reset_index(drop=True)


def current_il_status(stints: pd.DataFrame, team_id: int = ASTROS_TEAM_ID) -> pd.DataFrame:
    """Currently-injured pitchers for one team: rows where is_open=True."""
    if stints.empty:
        return pd.DataFrame()
    open_now = stints[(stints['team_id'] == team_id) & (stints['is_open'])].copy()
    return open_now.sort_values('placed_date', ascending=False).reset_index(drop=True)
