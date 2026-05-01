"""Generate notebooks/astros_pitching_philosophy.ipynb.

Run from the project root:
    python scripts/gen_philosophy_notebook.py
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / 'notebooks' / 'astros_pitching_philosophy.ipynb'

def md(source: str, cell_id: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": source,
    }

def code(source: str, cell_id: str, execution_count: int | None = None) -> dict:
    return {
        "cell_type": "code",
        "execution_count": execution_count,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": source,
    }

# ---------------------------------------------------------------------------
# Cell sources
# ---------------------------------------------------------------------------

INTRO = """\
# Astros pitching philosophy — injury risk deep dive

**The question:** Does the Astros' pitching philosophy — high-spin, breaking-ball-heavy repertoires — contribute to their elevated pitcher injury rate since 2023?

**Approach:**
1. Build the Astros' *philosophy fingerprint* year-by-year since 2018 (4-seam velo, spin rate, breaking-ball %, fastball %) and track their league rank each season.
2. Characterize injury burden league-wide in the pitch-clock era (2023–2026). Use the **previous season's** stats as each team's pre-injury exposure baseline (Option C), which avoids survivorship bias — injured pitchers are already off the mound when we measure the current season.
3. Scatter each team-season as a dot (x = prior-year FF spin, y = current-year IL-days). Astros highlighted. Visual inspection before any modeling.

**Modeling deferred:** We agreed not to fit a regression until we've eyeballed the scatter together. Section 3 is that eyeball.

**Data:** Statcast pitch-by-pitch (MLB IL transactions) via `src/pitching_data.py`.
**Caveats at the bottom** — read them before drawing conclusions.
"""

SETUP = """\
import sys
import warnings
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display

warnings.filterwarnings('ignore', category=FutureWarning)

# Make src/ importable whether we open the notebook from notebooks/ or project root.
PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(PROJECT_ROOT))

from src.pitching_data import (
    ASTROS_TEAM_ID, MLB_TEAMS,
    build_pitcher_il_stints, team_il_burden,
    fetch_pitcher_statcast, per_pitcher_arsenal, org_philosophy_fingerprint,
)

sns.set_theme(style='whitegrid')
pd.set_option('display.max_columns', 30)
pd.set_option('display.float_format', '{:.2f}'.format)

TODAY = date.today()
CURRENT_SEASON = TODAY.year

# Section 1: full Astros time series (pre-clock for context)
PHILOSOPHY_SEASONS = list(range(2018, CURRENT_SEASON + 1))

# Sections 2/3: pitch-clock era only (2023 = first full clock season)
IL_SEASONS = [2023, 2024, 2025, 2026]

# A regular season runs ~Mar 28 → Sep 30 ≈ 186 days (used for pace-adjustment)
FULL_SEASON_DAYS = 186

TEAM_ID_TO_ABBR = {tid: abbr for tid, abbr, _ in MLB_TEAMS}
ABBR_TO_TEAM_ID = {abbr: tid for tid, abbr, _ in MLB_TEAMS}
TEAM_ID_TO_NAME = {tid: name for tid, _, name in MLB_TEAMS}

print(f'Today              : {TODAY}')
print(f'Philosophy seasons : {PHILOSOPHY_SEASONS}')
print(f'IL seasons         : {IL_SEASONS}')
"""

S1_PULL_MD = """\
## 1. Astros philosophy fingerprint, 2018–2026

Four metrics capture the Astros' (and every team's) pitching style each season:

| Metric | What it measures |
|---|---|
| **FF velo** | Average 4-seam fastball velocity (mph) — raw arm strength / staff composition |
| **FF spin rate** | Average 4-seam spin rate (rpm) — movement/carry; historically tied to sticky-stuff debates |
| **Breaking-ball %** | Fraction of pitches that are SL/CU/KC/ST/SV — philosophy toward breaking the bat vs. blowing it by |
| **Fastball %** | Fraction that are FF/SI/FC — power-first vs. pitch-to-contact philosophy |

All metrics are **equal-weight per qualifying pitcher** (IP-proxy ≥ 20) — this measures *org philosophy*, not just what heavy workhorses throw (that was your call in the design session).

**⚠ Data pull note:** First run fetches Statcast pitch-by-pitch for each season (~700K rows/season, multi-minute per season). Subsequent runs read from `data/raw/statcast/<year>.parquet` cache and are instant. Expect 20–40 min total on a cold cache; subsequent restarts are <30 s.
"""

S1_PULL = """\
def build_league_fingerprints(seasons: list) -> pd.DataFrame:
    \"\"\"Pull + aggregate Statcast fingerprint for all 30 teams in each season.

    Returns one row per (season, team_abbr) with philosophy metrics.
    Reads from cache after first pull; no repeated network calls.
    \"\"\"
    parts = []
    for season in seasons:
        print(f'  Loading {season} Statcast...', end=' ', flush=True)
        sc = fetch_pitcher_statcast(season)
        print(f'{len(sc):,} pitches  →', end=' ', flush=True)
        arsenal = per_pitcher_arsenal(sc, min_pitches=50)
        fp = org_philosophy_fingerprint(arsenal, min_ip=20)
        fp['season'] = season
        parts.append(fp)
        print(f'{len(fp)} teams ({len(arsenal)} qualifying pitchers)')
    return pd.concat(parts, ignore_index=True)


print('Building league-wide philosophy fingerprints...')
print('(reads from cache on repeat runs — only slow the first time)\\n')
fingerprints_all = build_league_fingerprints(PHILOSOPHY_SEASONS)
print(f'\\nTotal: {len(fingerprints_all)} team-season rows.')
"""

S1_RANK = """\
# Rank each team 1 (highest) to 30 on each metric, within each season.
# Rank 1 = highest value. We'll annotate Astros ranks on the chart.
rank_metrics = ['ff_velo_avg', 'ff_spin_avg', 'breaking_pct', 'fastball_pct']
for m in rank_metrics:
    fingerprints_all[f'{m}_rank'] = (
        fingerprints_all.groupby('season')[m]
                        .rank(ascending=False, method='min')
                        .astype(int)
    )

# Extract Astros rows
astros_fp = fingerprints_all[fingerprints_all['team_abbr'] == 'HOU'].copy()

# League distribution bands (mean + 25th/75th percentile) for chart shading
league_stats = (
    fingerprints_all.groupby('season')
    .agg(
        ff_velo_mean=('ff_velo_avg', 'mean'),
        ff_velo_q25=('ff_velo_avg', lambda x: x.quantile(0.25)),
        ff_velo_q75=('ff_velo_avg', lambda x: x.quantile(0.75)),
        ff_spin_mean=('ff_spin_avg', 'mean'),
        ff_spin_q25=('ff_spin_avg', lambda x: x.quantile(0.25)),
        ff_spin_q75=('ff_spin_avg', lambda x: x.quantile(0.75)),
        breaking_pct_mean=('breaking_pct', 'mean'),
        breaking_pct_q25=('breaking_pct', lambda x: x.quantile(0.25)),
        breaking_pct_q75=('breaking_pct', lambda x: x.quantile(0.75)),
        fastball_pct_mean=('fastball_pct', 'mean'),
        fastball_pct_q25=('fastball_pct', lambda x: x.quantile(0.25)),
        fastball_pct_q75=('fastball_pct', lambda x: x.quantile(0.75)),
    )
    .reset_index()
)

display(Markdown('**Astros fingerprint + league rank by season:**'))
show_cols = (['season', 'qualifying_pitchers']
             + rank_metrics
             + [f'{m}_rank' for m in rank_metrics])
# Only show seasons where Astros data exists
display(astros_fp[show_cols].round(2))
"""

S1_CHART = """\
fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
axes = axes.flatten()

panel_cfg = [
    ('ff_velo', 'Four-seam velocity', 'Avg velo (mph)'),
    ('ff_spin', 'Four-seam spin rate', 'Avg spin rate (rpm)'),
    ('breaking_pct', 'Breaking-ball %', 'SL + CU + KC + ST + SV / total pitches'),
    ('fastball_pct', 'Fastball %', 'FF + SI + FC / total pitches'),
]

# Map panel config to actual column names
col_map = {
    'ff_velo': 'ff_velo_avg',
    'ff_spin': 'ff_spin_avg',
    'breaking_pct': 'breaking_pct',
    'fastball_pct': 'fastball_pct',
}

seasons_int = sorted(fingerprints_all['season'].unique())
lg = league_stats.set_index('season')
hou = astros_fp.set_index('season')

for ax, (key, title, ylabel) in zip(axes, panel_cfg):
    col = col_map[key]

    # Shaded league 25-75th percentile band
    q25 = [lg.loc[s, f'{key}_q25'] for s in seasons_int]
    q75 = [lg.loc[s, f'{key}_q75'] for s in seasons_int]
    ax.fill_between(seasons_int, q25, q75, alpha=0.18, color='tab:blue',
                    label='League 25–75th pct')

    # League mean line
    lg_mean = [lg.loc[s, f'{key}_mean'] for s in seasons_int]
    ax.plot(seasons_int, lg_mean, color='tab:gray', linestyle='--',
            linewidth=1.5, label='League avg')

    # Astros line (NaN where data is missing)
    hou_vals = [hou.loc[s, col] if s in hou.index else np.nan for s in seasons_int]
    ax.plot(seasons_int, hou_vals, color='tab:orange', linewidth=2.5,
            marker='o', markersize=6, label='Astros', zorder=5)

    # Vertical event lines
    ax.axvline(2021, color='purple', linestyle=':', alpha=0.55, linewidth=1.2)
    ax.axvline(2023, color='teal',   linestyle=':', alpha=0.55, linewidth=1.2)

    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xticks(seasons_int)
    ax.set_xticklabels([str(s) for s in seasons_int], rotation=45)

    # Annotate Astros rank above each dot
    for s, v in zip(seasons_int, hou_vals):
        if not np.isnan(v) and s in hou.index:
            rank = int(hou.loc[s, f'{col}_rank'])
            ax.annotate(f'#{rank}', (s, v),
                        textcoords='offset points', xytext=(0, 7),
                        ha='center', fontsize=7, color='tab:orange', fontweight='bold')

axes[0].legend(loc='best', fontsize=8, framealpha=0.9)

# Add text labels for the vertical event lines on the first panel only
ylim0 = axes[0].get_ylim()
y_label = ylim0[0] + (ylim0[1] - ylim0[0]) * 0.04
axes[0].text(2021 + 0.05, y_label, 'Spin\\nenforcement', fontsize=7,
             color='purple', ha='left', va='bottom')
axes[0].text(2023 + 0.05, y_label, 'Pitch\\nclock', fontsize=7,
             color='teal', ha='left', va='bottom')

fig.suptitle(
    'Astros pitching philosophy fingerprint, 2018–2026\\n'
    '(equal-weight per qualifying pitcher, IP-proxy ≥ 20 | orange rank = Astros rank in league)',
    fontsize=12, y=1.01,
)
plt.tight_layout()
plt.show()
"""

S2_MD = """\
## 2. Injury characterization — pitch-clock era (2023–2026)

**Why use the previous season as the baseline?** (Option C survivorship caveat)

If we measure a team's philosophy *during* a season where several of their pitchers get hurt, we're only watching the *healthy* pitchers still throwing. That systematically understates the spin/velo of high-spin staffs that get decimated early. Instead we use:

> **Pre-injury exposure = previous full season's Statcast metrics**

This way we're asking: "What kind of staff did this team *walk into* the season with, before injuries struck?" A cleaner causal window.

**Pace-adjustment for 2026:** The current season is partial. We scale IL-days by `186 / days_elapsed` to project a full-season pace — so a 2026 team with 150 IL-days after 93 days looks like `150 × (186/93) = 300` pace-adjusted days. This lets it sit on the same axis as completed seasons.

The scatter in Section 3 uses these pace-adjusted values; the table below shows both actual and pace-adjusted so you can sanity-check the scaling.
"""

S2_PREP = """\
# ── IL burden per season ────────────────────────────────────────────────────
print('Loading IL stints for pitch-clock era...')
stints_all = build_pitcher_il_stints(IL_SEASONS)
print(f'  {len(stints_all)} total pitcher-stints across {IL_SEASONS}\\n')

burden_rows = []
for season in IL_SEASONS:
    season_stints = stints_all[stints_all['season'] == season]
    if season_stints.empty:
        continue
    # For completed seasons cap at Oct 31; for current season cap at today.
    asof_date = min(TODAY, date(season, 10, 31))
    b = team_il_burden(season_stints, asof=asof_date)
    b['team_abbr'] = b['team_id'].map(TEAM_ID_TO_ABBR)
    b['season'] = season

    days_elapsed = (asof_date - date(season, 3, 28)).days
    is_partial = (season == CURRENT_SEASON) and (asof_date == TODAY)
    if is_partial and days_elapsed > 0:
        b['il_days_pace_adj'] = (b['il_days'] * FULL_SEASON_DAYS / days_elapsed).round(0)
    else:
        b['il_days_pace_adj'] = b['il_days']
    b['is_partial'] = is_partial
    b['days_elapsed'] = days_elapsed
    burden_rows.append(b)

burden_all = pd.concat(burden_rows, ignore_index=True)
print(f'IL burden: {len(burden_all)} team-season rows')

# ── Merge with previous-season fingerprint (pre-injury baseline) ─────────────
# For a team's IL burden in season S, join their fingerprint from season S-1.
prev_fp = fingerprints_all.copy()
prev_fp = prev_fp.rename(columns={
    'ff_velo_avg':         'prev_ff_velo',
    'ff_spin_avg':         'prev_ff_spin',
    'breaking_pct':        'prev_breaking_pct',
    'fastball_pct':        'prev_fastball_pct',
    'qualifying_pitchers': 'prev_qual_pitchers',
    'season':              'prev_season',
})

# We want: team_abbr, current_season = prev_season + 1
prev_fp['season'] = prev_fp['prev_season'] + 1  # the IL season this fingerprint predicts

keep = ['team_abbr', 'season', 'prev_season',
        'prev_ff_velo', 'prev_ff_spin', 'prev_breaking_pct',
        'prev_fastball_pct', 'prev_qual_pitchers']
prev_fp = prev_fp[keep]

burden_vs_philosophy = burden_all.merge(prev_fp, on=['team_abbr', 'season'], how='left')

n_with_spin = burden_vs_philosophy['prev_ff_spin'].notna().sum()
print(f'Merged: {len(burden_vs_philosophy)} rows | '
      f'{n_with_spin} with prev-season spin data '
      f'({len(burden_vs_philosophy) - n_with_spin} missing — new franchises or first year in range)')

# ── Astros summary table ─────────────────────────────────────────────────────
astros_burden = burden_vs_philosophy[burden_vs_philosophy['team_id'] == ASTROS_TEAM_ID].copy()

display(Markdown('**Astros: pre-injury fingerprint → IL burden (pitch-clock era)**'))
show = ['season', 'prev_season', 'prev_ff_velo', 'prev_ff_spin', 'prev_breaking_pct',
        'il_days', 'il_days_pace_adj', 'stints', 'players', 'is_partial']
display(astros_burden[show].round(1))
"""

S2_CHART = """\
# League-wide IL burden per season — 4-panel bar chart
fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=False)
axes = axes.flatten()

for ax, season in zip(axes, IL_SEASONS):
    data = (burden_vs_philosophy[burden_vs_philosophy['season'] == season]
            .sort_values('il_days_pace_adj', ascending=False)
            .reset_index(drop=True))

    if data.empty:
        ax.set_title(f'{season} — no data')
        continue

    bar_colors = ['tab:orange' if t == ASTROS_TEAM_ID else 'tab:gray'
                  for t in data['team_id']]
    ax.bar(data['team_abbr'], data['il_days_pace_adj'],
           color=bar_colors, edgecolor='black', linewidth=0.4)

    league_avg = data['il_days_pace_adj'].mean()
    ax.axhline(league_avg, color='red', linestyle='--', linewidth=1.2,
               label=f'League avg: {league_avg:.0f}')

    hou_row = data[data['team_id'] == ASTROS_TEAM_ID]
    if not hou_row.empty:
        hou_days = hou_row['il_days_pace_adj'].iloc[0]
        hou_rank = int((data['il_days_pace_adj'] >= hou_days).sum())
        partial_note = ' (pace-adj)' if hou_row['is_partial'].iloc[0] else ''
        ax.set_title(f'{season} — HOU: {hou_days:.0f} IL-days, rank #{hou_rank}/30{partial_note}',
                     fontsize=10)
    else:
        ax.set_title(str(season))

    ax.set_ylabel('Pitcher IL-days')
    ax.tick_params(axis='x', rotation=90, labelsize=7)
    ax.legend(fontsize=8)

plt.suptitle(
    'Pitcher IL-days by team — pitch-clock era (2023–2026)\\n'
    'Astros in orange | 2026 pace-adjusted to full season (186 days)',
    fontsize=12,
)
plt.tight_layout()
plt.show()
"""

S3_MD = """\
## 3. Scatter — last year's spin rate vs this year's injury burden

Each dot is a **team-season**. The x-axis is that team's *previous* season average four-seam spin rate (the pre-injury baseline from Section 2). The y-axis is their pitcher IL-days in the *current* season (pace-adjusted for 2026).

**Quadrants (dashed crosshairs = league averages):**
- **Top-right:** High spin *and* high IL-days — the signal we're hunting
- **Top-left:** High IL-days despite low spin — injury load from other causes
- **Bottom-right:** High spin, low IL-days — high-spin staffs that stayed healthy
- **Bottom-left:** Low spin, low IL-days — the baseline

**Astros are labeled in orange on every panel.** After looking at these, we decide together whether a regression line makes sense (Section 4, not yet written).
"""

S3_SCATTER = """\
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
axes = axes.flatten()

for ax, season in zip(axes, IL_SEASONS):
    data = burden_vs_philosophy[
        (burden_vs_philosophy['season'] == season) &
        burden_vs_philosophy['prev_ff_spin'].notna()
    ].copy()

    if data.empty:
        ax.set_title(f'{season} — insufficient data (need {season-1} Statcast)')
        continue

    # Scatter
    colors = ['tab:orange' if t == ASTROS_TEAM_ID else 'steelblue' for t in data['team_id']]
    ax.scatter(data['prev_ff_spin'], data['il_days_pace_adj'],
               c=colors, s=80, edgecolors='black', linewidths=0.5, zorder=3)

    # Label every team abbreviation (small), Astros larger + bold
    for _, row in data.iterrows():
        is_hou = (row['team_id'] == ASTROS_TEAM_ID)
        ax.annotate(
            row['team_abbr'],
            (row['prev_ff_spin'], row['il_days_pace_adj']),
            textcoords='offset points', xytext=(5, 2),
            fontsize=7.5 if is_hou else 6.5,
            fontweight='bold' if is_hou else 'normal',
            color='tab:orange' if is_hou else 'dimgray',
        )

    # Crosshair lines at league averages
    avg_spin = data['prev_ff_spin'].mean()
    avg_il   = data['il_days_pace_adj'].mean()
    ax.axvline(avg_spin, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.axhline(avg_il,   color='gray', linestyle='--', linewidth=0.8, alpha=0.6)

    # Light quadrant shading (top-right = danger zone)
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.fill_betweenx([avg_il, ylim[1]], avg_spin, xlim[1],
                     alpha=0.05, color='red')

    is_partial = (season == CURRENT_SEASON)
    prev_s = season - 1
    ax.set_title(
        f'{season} IL burden vs {prev_s} FF spin' + (' (pace-adj)' if is_partial else ''),
        fontsize=10, fontweight='bold',
    )
    ax.set_xlabel(f'{prev_s} avg 4-seam spin rate (rpm)', fontsize=9)
    ax.set_ylabel(f'{season} pitcher IL-days' + (' (pace-adj)' if is_partial else ''), fontsize=9)

# Legend
orange_patch = mpatches.Patch(color='tab:orange', label='Houston Astros')
blue_patch   = mpatches.Patch(color='steelblue',  label='Other teams')
axes[0].legend(handles=[orange_patch, blue_patch], fontsize=9, loc='upper left')

fig.suptitle(
    "Does last season's 4-seam spin rate predict this season's pitcher IL burden?\\n"
    "Each dot = one team | dashed crosshairs = league averages | shaded = above-avg on both axes",
    fontsize=11,
)
plt.tight_layout()
plt.show()

display(Markdown(
    '**Reading the chart:** Dots in the shaded (top-right) zone have above-average spin '
    '*and* above-average injury burden — consistent with the hypothesis. '
    'Dots in top-left had high injuries from other causes. Bottom-right = high spin, healthy.\\n\\n'
    '> **Next step:** We\\'ll add a regression line (OLS + confidence band) in Section 4 once '
    'we\\'ve looked at this together and decided whether the signal is worth modeling.'
))
"""

CAVEATS = """\
## Caveats and known limitations

1. **2021 spin-rate enforcement (mid-season):** MLB cracked down on foreign substances mid-2021, causing a step-change drop in league-wide spin rates. Comparisons spanning 2020 → 2022 are not clean; treat the 2021 data point in Section 1 as transitional.

2. **2020 COVID season (60 games):** Much smaller pitch samples → noisier per-pitcher averages → noisier team fingerprints. 2020 is in the Section 1 chart for continuity but don't read too much into the 2020 data point.

3. **IL detection regex:** We rely on `RHP|LHP` in the MLB Stats API transaction description. Players whose transactions are logged without the position prefix will be missed. Cross-check with ESPN/MLB.com if a total looks wildly off.

4. **Option C pre-injury window is coarse:** Using an entire previous season conflates early-season form with late-season adaptation. A tighter window (e.g., the 30 days before the injury) would be better but requires matching transaction dates to Statcast game dates at the pitcher level — a next-step enhancement.

5. **Pace-adjustment assumes constant rate:** Extrapolating 2026 IL-days linearly assumes the injury rate stays flat for the rest of the season. In reality there are non-linear patterns (April ramp-up, September fatigue surges). The pace number is a comparator, not a projection.

6. **Correlation ≠ causation:** Even if high-spin teams have more IL-days, spin rate may be a proxy for other variables (high-effort delivery, pitch mix leading to arm stress, organizational selection bias toward power arms). The regression in Section 4 will explore this but won't establish causation.

7. **Franchise relocation:** Oakland/Sacramento Athletics may appear under 'OAK' in some seasons and 'ATH' in others in Statcast data. If a team-season dot is missing from the scatter, this is a likely cause.
"""

# ---------------------------------------------------------------------------
# Assemble notebook
# ---------------------------------------------------------------------------
cells = [
    md(INTRO, 'intro'),
    code(SETUP, 'setup'),
    md(S1_PULL_MD, 's1-md'),
    code(S1_PULL, 's1-pull'),
    code(S1_RANK, 's1-rank'),
    code(S1_CHART, 's1-chart'),
    md(S2_MD, 's2-md'),
    code(S2_PREP, 's2-prep'),
    code(S2_CHART, 's2-chart'),
    md(S3_MD, 's3-md'),
    code(S3_SCATTER, 's3-scatter'),
    md(CAVEATS, 'caveats'),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {"name": "ipython", "version": 3},
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.14.4",
        },
    },
    "cells": cells,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f'Wrote {OUT}')
print(f'Cells: {len(cells)}')
